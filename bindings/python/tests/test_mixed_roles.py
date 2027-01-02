"""Public labelled estimators, checked against closed forms and dense GLS."""

import os
from pathlib import Path

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import GBLUP, RKHS, MixedModel, Ridge, manifest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import clone

G = np.array(list("AAABBBCCCDDD"))
Y = np.array([1.0, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14])


def test_common_case_and_derivatives(tmp_path):
    model = MixedModel(fixed="y ~ 1", random="~ g")
    fit = clone(model).fit(data={"y": Y, "g": G.tolist()})
    assert fit.fit_result_["variance_names"] == ["g", "units!R"]
    assert_allclose(fit.fit_result_["variance"].ravel(), [271 / 12, 1])
    out = fit.query("predict", classify="g")
    assert out["levels"] == list("ABCD")
    assert_allclose(out["mean"][0, 0], 2.07636363636364)
    assert_allclose(out["sed"][0, 1], 0.81053667219299)
    h = fit.query("vpredict", formula="h2 ~ g / (g + units!R)")
    assert_allclose(h["estimate"], 271 / 283)
    assert_allclose(h["gradient"].ravel(), np.array([1, -271 / 12]) / (283 / 12) ** 2)
    assert_allclose(h["se"], 0.03944998009209644)
    assert_allclose(
        fit.query("vpredict", formula="h ~ exp(log(sqrt(V1^2)))")["estimate"], 271 / 12
    )
    path = tmp_path / "model.n4me"
    path.write_bytes(fit.to_n4me())
    replay = MixedModel.from_n4me(path.read_bytes())
    for k, v in out.items():
        assert_array_equal(replay.query("predict", classify="g")[k], v)
    if os.getenv("N4M_MIXED_STATE"):
        assert Path(os.environ["N4M_MIXED_STATE"]).read_bytes() == path.read_bytes()
    novel = fit.query("predict", factors={"g": ["E"]})
    assert novel["unseen"][0] and abs(novel["mean"][0, 0] - 7.25) < 1e-10
    assert_allclose(novel["pev"], 271 / 12 + (275 / 12) / 4)
    assert_allclose(novel["reliability"], 0, atol=1e-12)
    scale = MixedModel(random="idv(g)", residual="idv(units)").fit(
        y=Y, factors={"g": G}
    )
    assert scale.fit_result_["variance_names"] == ["g!g", "units!units", "units!R"]
    assert_allclose(
        scale.query("vpredict", formula="h ~ V1/(V1+V2*V3)")["estimate"], h["estimate"]
    )


def test_dictionary_alignment_and_dense_inference():
    pd = pytest.importorskip("pandas")
    ids = list("ABCDE")
    K = 0.4 ** np.abs(np.subtract.outer(np.arange(5), np.arange(5)))
    frame = pd.DataFrame({"y": Y, "g": pd.Categorical(G, categories=list("DCBA"))})
    matrix = pd.DataFrame(K, index=ids, columns=ids)
    fit = MixedModel(fixed="y~1", random="~vm(g,K)").fit(
        data=frame.sample(frac=1, random_state=8),
        kernels={"K": matrix.iloc[::-1, [2, 4, 0, 3, 1]]},
    )
    with pytest.raises(N4MError):
        fit.to_n4me()
    loaded = MixedModel.from_n4me(fit.to_n4me(allow_training_rows=True))
    out = loaded.query("contrast", classify="g", levels={"g": ids})
    assert out["levels"] == ids
    a, e = fit.fit_result_["variance"].ravel()
    Z = np.eye(5)[np.arange(12) // 3]
    J = np.linalg.inv(a * Z @ K @ Z.T + e * np.eye(12))
    H = a * K @ Z.T
    beta = (J @ Y).sum() / J.sum()
    resid = 1 - (H @ J).sum(1)
    assert_allclose(out["mean"].ravel(), beta + H @ J @ (Y - beta), rtol=1e-10)
    assert_allclose(
        out["vcov"], a * K - H @ J @ H.T + np.outer(resid, resid) / J.sum(), atol=1e-10
    )
    inv = MixedModel(random="vm(g)").fit(
        y=Y, factors={"g": G}, inverse_kernels={"g": (ids, np.linalg.inv(K))}
    )
    assert_allclose(inv.query("predict", classify="g")["mean"], out["mean"], atol=1e-9)
    with pytest.raises(TypeError, match="numeric"):
        MixedModel().fit(y=Y, covariates={"g": frame.g})


def test_fixed_and_transformed_effects():
    trial = np.tile(["w", "c", "d"], 4)
    x = np.arange(12.0) / 10
    fit = MixedModel(fixed="trial*pow(x,2)").fit(
        y=Y, factors={"trial": trial}, covariates={"x": x}
    )
    xq = np.array([0.2, 0.9])
    pred = fit.query("predict", factors={"trial": ["d", "d"]}, covariates={"x": xq})
    assert_allclose(
        pred["mean"].ravel(), np.polyval(np.polyfit(x[2::3] ** 2, Y[2::3], 1), xq**2)
    )
    with pytest.raises(N4MError, match="unseen fixed"):
        fit.query("predict", classify="trial", levels={"trial": ["new"]})
    for term in ["pol(x,-2)", "leg(x,-2)", "x + pow(x,2)"]:
        fit = MixedModel(fixed=term).fit(y=Y, covariates={"x": x})
        out = fit.from_n4me(fit.to_n4me()).query("predict", covariates={"x": xq})
        assert_allclose(out["mean"].ravel(), np.polyval(np.polyfit(x, Y, 2), xq))
    y = Y.copy()
    y[0] = np.nan
    m = MixedModel().fit(y=y, sample_weight=np.arange(1.0, 13))
    assert m.fit_result_["n_dropped"] == 1
    assert_allclose(
        m.query("predict")["mean"], np.average(Y[1:], weights=np.arange(2.0, 13))
    )


@pytest.mark.parametrize(
    ("term", "reason"),
    [
        ("ar1(g)", "recognised, not available yet"),
        ("(1 | g)", "random"),
        ("g +", "column"),
        ("unknown(g)", "unknown function"),
        ("miss", "unknown variable"),
        ("idv(g, bogus = 1)", "wrong"),
        ("idv(g):idv(h)", "not identifiable"),
        ("g+h", "not identifiable"),
        ("(" * 90 + "g" + ")" * 90, "too deep"),
        ("g" * 17000, "longer"),
    ],
)
def test_formula_refusal(term, reason):
    with pytest.raises(N4MError, match=reason):
        MixedModel(random=term).fit(y=Y, data={"g": G, "h": G})


def test_refuse_inputs():
    for ids, K, why in [
        ("AAAB", np.eye(4), "duplicate"),
        ("ABC", np.eye(3), "missing kernel"),
        ("ABCD", -np.eye(4), "negative"),
        ("ABCD", np.tri(4), "asymmetric"),
    ]:
        with pytest.raises(N4MError, match=why):
            MixedModel(random="vm(g,K)").fit(
                y=Y, factors={"g": G}, kernels={"K": (list(ids), K)}
            )
    for model, x in [(MixedModel(), None), (Ridge(), Y[:, None])]:
        with pytest.raises(N4MError, match="junk"):
            model.fit(x, Y, factors={"junk": G})
    with pytest.raises(N4MError, match="missing covariate"):
        MixedModel(fixed="x").fit(y=Y, covariates={"x": [np.nan, *Y[1:]]})


def test_genomic_errors():
    rng = np.random.default_rng(42)
    for p in (4, 30):
        X = rng.binomial(2, 0.45, (22, p)).astype(float)
        y = X[:, 0] + rng.normal(size=22)
        for cls in (GBLUP, RKHS):
            model = cls().fit(X, y)
            q = model.query("predict", X[:3])
            assert_allclose(q["mean"].ravel(), model.predict(X[:3]).ravel(), atol=1e-10)
            assert np.all(q["pev"] >= 0)
        with pytest.raises(N4MError, match="approximate"):
            GBLUP(method="approximate").fit(X, y).query("predict", X[:2])
    for m in manifest()["methods"]:
        if m["method_id"] in (
            "models.genomic.gblup",
            "models.genomic.rkhs",
            "models.mixed.mixed_model",
        ):
            assert "predict" in m["queries"]


def test_design_functions_and_grid_points():
    x = np.arange(12.0) / 10
    t = np.tile(list("abc"), 4)
    table = np.eye(3)[:, :2]
    for term, design in [
        ("lin(t)", np.tile([1, 2, 3], 4)),
        ("C(t, c(-1,0,1))", np.tile([-1, 0, 1], 4)),
        ("con(t)", np.tile([[1, 0], [0, 1], [-1, -1]], (4, 1))),
        ('at(t, c("a","c"))', np.column_stack([t == "a", t == "c"])),
        ("grp(x)", x),
        ("x + and(z, 2)", x + 2 * x * x),
        ("mbf(t)", np.tile(table, (4, 1))),
    ]:
        model = MixedModel(fixed=term).fit(
            y=Y,
            data={"t": t, "x": x, "z": x**2},
            tables={"t": (list("abc"), table)} if term == "mbf(t)" else None,
        )
        expected = np.linalg.lstsq(
            np.column_stack([np.ones(12), design]), Y, rcond=None
        )[0]
        assert_allclose(model.fit_result_["blue"].ravel(), expected, atol=1e-10)
    poly = MixedModel(fixed="pol(x,-2)").fit(y=Y, covariates={"x": x})
    replay = MixedModel.from_n4me(poly.to_n4me())
    assert_allclose(
        replay.query("predict", classify="x")["mean"].ravel(),
        np.polyval(np.polyfit(x, Y, 2), x),
    )


def test_grouped_variances_and_repeated_relationship():
    g = np.repeat(list("ABCDEFGH"), 12)
    t = np.tile(np.repeat(list("abc"), 4), 8)
    i = np.arange(96)
    y = 10 + np.sin(i // 12) + 0.3 * np.cos(i // 4) + 0.2 * np.sin(i * 1.6)
    K = 0.4 ** np.abs(np.subtract.outer(np.arange(8), np.arange(8)))

    def fit(random, **kwargs):
        return MixedModel(fixed="t", random=random).fit(
            y=y, factors={"t": t, "g": g}, **kwargs
        )

    ref = fit("id(g) + diag(t):g").fit_result_["variance"]
    for random in ("g + idh(t):g", "g + at(t):g", "vm(g,K) + diag(t):vm(g,K)"):
        kwargs = (
            {"kernels": {"K": (list("ABCDEFGH"), np.eye(8))}} if "vm" in random else {}
        )
        m = fit(random, **kwargs)
        assert_allclose(m.fit_result_["variance"], ref, atol=1e-7)
        out = m.query("predict", classify="g")
        replay = MixedModel.from_n4me(m.to_n4me(allow_training_rows=True))
        assert_array_equal(replay.query("predict", classify="g")["vcov"], out["vcov"])
    m = fit("vm(g,K) + ide(g)", kernels={"K": (list("ABCDEFGH"), K)})
    assert m.fit_result_["variance_names"][:2] == ["vm(g, K)", "ide(g)"]
    m = fit("idv(g, init=c(F=1))")
    assert_allclose(m.fit_result_["variance"][0], 1)
    condensed = fit("mbf(g)", tables={"g": (list("ABCDEFGH"), np.linalg.cholesky(K))})
    direct = fit("vm(g,K)", kernels={"K": (list("ABCDEFGH"), K)})
    assert_allclose(
        condensed.fit_result_["variance"], direct.fit_result_["variance"], atol=1e-8
    )
    constrained = MixedModel(
        random="g + g:t", equations=(1.0, -1.0, 0.0), rhs=(0.0,)
    ).fit(y=y, factors={"t": t, "g": g})
    assert_allclose(*constrained.fit_result_["variance"][:2])
    with pytest.raises(N4MError, match="one free scale"):
        fit("vm(g,K):t", kernels={"K": (list("ABCDEFGH"), K)})


def test_deferred_function_coverage():
    signatures = (
        Path(__file__).resolve().parents[3] / "cpp/src/core/mixed/functions.inc"
    )
    for line in signatures.read_text().splitlines():
        if line.startswith("LATER("):
            name = line[6:].split(",")[0]
            term = name if name in {"trait", "mv"} else f"{name}(g)"
            with pytest.raises(
                N4MError, match="column .*recognised, not available yet.*coverage"
            ):
                MixedModel(random=f"~ {term}").fit(y=Y, factors={"g": G})
    with pytest.raises(N4MError, match="trait.*recognised, not available yet"):
        MixedModel(random="idv(trait)").fit(y=Y, factors={"trait": G})


def test_unobserved_fixed_combination_is_aliased():
    fit = MixedModel(fixed="a*b").fit(
        y=np.arange(12.0),
        data={"a": list("AAAAAAAABBBB"), "b": list("XXXXYYYYXXXX")},
    )
    for model in (fit, MixedModel.from_n4me(fit.to_n4me())):
        out = model.query("predict", classify="a:b")
        assert out["levels"] == ["A:X", "A:Y", "B:X", "B:Y"]
        assert out["status"] == ["Estimable"] * 3 + ["Aliased"]
        assert_allclose(out["mean"].ravel(), [1.5, 5.5, 9.5, np.nan])


def test_accented_names():
    fit = MixedModel(fixed="y ~ 1", random="~ variété").fit(data={"y": Y, "variété": G.tolist()})
    assert fit.fit_result_["variance_names"] == ["variété", "units!R"]
    # A long name is cut between characters in the message.
    for extra in ("", "a"):
        with pytest.raises(N4MError, match="unknown variable"):
            MixedModel(fixed="y ~ 1", random="~" + extra + "é" * 100).fit(data={"y": Y})
