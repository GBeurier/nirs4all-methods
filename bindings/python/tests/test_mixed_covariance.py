"""Direct plot covariance witnesses for structured mixed models."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import MixedModel
from numpy.testing import assert_allclose, assert_array_equal


def lower(v: np.ndarray, n: int) -> np.ndarray:
    a = np.zeros((n, n))
    a[np.tril_indices(n)] = v
    return a + np.tril(a, -1).T


def covariance(kind: str, v: np.ndarray, n: int) -> np.ndarray:
    if kind == "us":
        return lower(v, n)
    if kind == "diag":
        return np.diag(v)
    if kind in {"fa", "rr"}:
        l = v[-n:].reshape(-1, 1)
        return l @ l.T + (np.diag(v[:n]) if kind == "fa" else 0)
    count = n if kind.endswith("h") else 1
    sd = np.broadcast_to(np.sqrt(v[-count:]), (n,))
    corr = np.eye(n)
    corr[np.tril_indices(n, -1)] = v[:-count]
    return (corr + np.tril(corr, -1).T) * np.outer(sd, sd)


def compare_dense(
    fit: MixedModel,
    y: np.ndarray,
    x: np.ndarray,
    theta: np.ndarray,
    matrices: Callable,
    query: dict,
    fixed: np.ndarray,
    reml: bool,
) -> None:
    result = fit.fit_result_
    obs = np.isfinite(y)
    y, x = y[obs], x[obs]
    n, p = x.shape

    def dense(v: np.ndarray) -> tuple:
        cov, cross, prior = matrices(v)
        cov = cov[np.ix_(obs, obs)]
        inv = np.linalg.inv(cov)
        c = np.linalg.inv(x.T @ inv @ x)
        beta = c @ x.T @ inv @ y
        z = inv @ (y - x @ beta)
        ll = (n - p * reml) * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1] + y @ z
        ll -= reml * np.linalg.slogdet(c)[1]
        return -0.5 * ll, z, beta, c, inv, cross[:, obs], prior, cov

    ll, z, beta, c, inv, cross, prior, _cov = dense(theta)
    assert_allclose(result["likelihood"], ll, atol=1e-10, rtol=0)
    score = []
    f = []
    for h in np.eye(len(theta)) * 1e-5:
        plus, minus = dense(theta + h), dense(theta - h)
        score.append((plus[0] - minus[0]) / 2e-5)
        f.append((plus[-1] - minus[-1]) @ z / 2e-5)
    assert_allclose(result["score"].ravel(), score, atol=1e-7, rtol=1e-7)
    projection = inv - inv @ x @ c @ x.T @ inv
    assert_allclose(
        result["ai"], np.array(f) @ projection @ np.array(f).T / 2, atol=1e-8, rtol=1e-8
    )
    q = fit.query("predict", **query)
    l = fixed - cross @ inv @ x
    assert_allclose(q["mean"].ravel(), fixed @ beta + cross @ z, atol=1e-9, rtol=0)
    assert_allclose(
        q["vcov"], prior - cross @ inv @ cross.T + l @ c @ l.T, atol=1e-9, rtol=0
    )
    state = fit.to_n4me(allow_training_rows=True)
    again = MixedModel.from_n4me(state)
    assert_array_equal(again.query("predict", **query)["vcov"], q["vcov"])
    assert again.to_n4me(allow_training_rows=True) == state


@pytest.mark.parametrize(
    ("kind", "v"),
    [
        ("us", [1.5, 0.4, 0.7, -0.3, 0.1, 1.3]),
        ("cor", [0.3, 1.2]),
        ("corv", [-0.2, 1.7]),
        ("corh", [0.42, 1.2, 0.4, 1.9]),
        ("corg", [0.1, -0.2, 0.3, 1.8]),
        ("corgv", [0.2, 0.1, 0.4, 1.2]),
        ("corgh", [0.1, -0.2, 0.3, 1.8, 1.2, 0.5]),
        ("fa", [0.1, 0.5, 0.9, 1.2, -0.4, 0.88]),
        ("rr", [0.7, -0.4, 1.2]),
    ],
)
@pytest.mark.parametrize("balanced", [True, False])
def test_network(kind: str, v: list[float], balanced: bool) -> None:
    rng = np.random.default_rng(536)
    g, t, _ = np.indices((7, 3, 3)).reshape(3, -1)
    g, t = np.array([g, t])[:, rng.permutation(len(g))]
    y = rng.normal(size=len(g)) + t
    w = np.ones(len(g))
    if not balanced:
        w = rng.uniform(0.25, 1.5, len(g))
        y[(g == 1) & (t == 2)] = np.nan
    k = 0.6 ** abs(np.subtract.outer(np.arange(8), np.arange(8)))
    theta = np.r_[v, 0.6]
    data = {"g": g.astype(str), "trial": t.astype(str)}
    ids = list("76543210")
    fit = MixedModel(
        fixed="trial",
        random=f"{kind}(trial):vm(g,K)",
        lower=theta,
        upper=theta,
        reml=balanced,
    ).fit(y=y, data=data, kernels={"K": (ids, k[::-1, ::-1])}, sample_weight=w)
    out = fit.fit_result_
    assert out["solver"] == ["Kronecker" if balanced else "Dense"]
    assert_allclose(out["covariance"], covariance(kind, theta[:-1], 3))
    grid = np.arange(24)
    test = 3 * g + t

    def matrices(u: np.ndarray) -> tuple:
        prior = np.kron(k, covariance(kind, u[:-1], 3))
        return prior[np.ix_(test, test)] + np.diag(u[-1] / w), prior[:, test], prior

    compare_dense(
        fit,
        y,
        np.eye(3)[t],
        theta,
        matrices,
        {"classify": "g:trial"},
        np.eye(3)[grid % 3],
        balanced,
    )
    joint = fit.query("predict", classify="g:trial")
    means = fit.query("predict", classify="g")
    average = np.kron(np.eye(8), np.ones((1, 3)) / 3)
    assert_allclose(means["mean"], average @ joint["mean"])
    assert_allclose(means["vcov"], average @ joint["vcov"] @ average.T, atol=1e-12)


@pytest.mark.parametrize("random", ["us", "diag"])
@pytest.mark.parametrize("residual", ["us", "diag"])
def test_traits(random: str, residual: str) -> None:
    rng = np.random.default_rng(910)
    g, t, _ = np.indices((6, 2, 4)).reshape(3, -1)
    w = rng.uniform(0.4, 1.7, len(g))
    y = rng.normal(size=(len(g), 2))
    y[::5, 0] = np.nan
    y[::7, 1] = np.nan
    data = {"g": g.astype(str), "trial": t.astype(str), "a": y[:, 0], "b": y[:, 1]}
    v = [1.6, 0.4, 1.2] if random == "us" else [1.6, 1.2]
    r = [0.7, -0.1, 0.4] if residual == "us" else [0.7, 0.4]
    theta = np.array(v + r)
    args = {
        "fixed": "cbind(a,b) ~ trait + trait:trial",
        "random": f"{random}(trait):id(g)",
        "lower": theta,
        "upper": theta,
    }
    fits = [
        MixedModel(**args, residual=f"{unit}:{residual}(trait)").fit(
            data=data, sample_weight=w
        )
        for unit in ["units", "id(units)"]
    ]
    fit = fits[0]
    result = fit.fit_result_
    assert_array_equal(result["variance"], fits[1].fit_result_["variance"])
    assert_allclose(result["variance"].ravel(), v + [1.0] + r)
    assert result["variance_names"][len(v)] == "units:trait!R"
    assert result["n_dropped"] == np.isnan(y).sum()
    assert fit.query("vpredict", formula=f"scale ~ V{len(v) + 1}")["estimate"] == 1
    assert_allclose(
        fit.query("vpredict", formula=f"res ~ V{len(v) + 2}")["estimate"], r[0]
    )
    design = np.kron(np.eye(2)[t], np.eye(2))

    def matrices(u: np.ndarray) -> tuple:
        prior = np.kron(np.eye(6), covariance(random, u[: len(v)], 2))
        z = np.kron(np.eye(6)[g], np.eye(2))
        noise = np.kron(np.diag(1 / w), covariance(residual, u[len(v) :], 2))
        return z @ prior @ z.T + noise, prior @ z.T, prior

    compare_dense(
        fit,
        y.ravel(),
        design,
        theta,
        matrices,
        {"classify": "g:trait"},
        np.tile(np.eye(2), (6, 2)) / 2,
        True,
    )


def test_singular_maximum() -> None:
    # Under balance the constrained REML solution pools the within-plot
    # residual with every inactive principal direction of the trial means.
    rng = np.random.default_rng(42)
    n, q, r = 23, 4, 3
    g, t, _ = np.indices((n, q, r))
    y = rng.normal(size=n)[g] + rng.normal(size=g.shape)
    y[:, 2, :] *= -1
    means = y.mean(2)
    d, u = np.linalg.eigh(np.cov(means.T))
    within = ((y - means[:, :, None]) ** 2).sum()
    df = n * q * (r - 1)
    assert d[0] < within / df / r
    for a in range(q + 1):
        e = (within + r * (n - 1) * d[:a].sum()) / (df + a * (n - 1))
        if (d < e / r).sum() == a:
            break
    expected = (u * np.maximum(0, d - e / r)) @ u.T
    opts = {
        "y": y.ravel(),
        "factors": {"g": g.ravel().astype(str), "t": t.ravel().astype(str)},
    }
    for model in ["us", "corgh"]:
        fit = MixedModel(fixed="t", random=f"{model}(t):g").fit(**opts)
        z = fit.fit_result_
        assert z["boundary"] == 1 and z["projected_score"] < 1e-8
        assert np.linalg.eigvalsh(z["covariance"]).min() >= -1e-10
        assert_allclose(z["covariance"], expected, atol=2e-6, rtol=0)
        assert_allclose(z["variance"][-1], e, atol=1e-7, rtol=0)
    with pytest.raises(N4MError, match="bytes, over memory_limit"):
        MixedModel(fixed="t", random="us(t):g", memory_limit=64).fit(**opts)
    with pytest.raises(N4MError, match="indefinite"):
        MixedModel(random="us(t):g", start=[1, 2, 1, 0, 0, 1, 0, 0, 0, 1, 1]).fit(
            **opts
        )
    with pytest.raises(N4MError, match="iteration budget"):
        MixedModel(random="us(t):g", max_iter=1).fit(**opts)


def test_factor_rotation_and_zero_specific() -> None:
    rng = np.random.default_rng(42)
    g, t, _ = np.indices((32, 6, 3)).reshape(3, -1)
    b = rng.normal(size=(32, 6))
    y = (
        b[g, 0] * (1 + t * 0.15)
        + b[g, 1] * (1 - t * 0.2)
        + b[g, t] * 0.4
        + t
        + rng.normal(size=len(g)) * 0.6
    )
    inputs = {"y": y, "factors": {"g": g.astype(str), "trial": t.astype(str)}}
    for model in ["fa", "rr"]:
        fit = MixedModel(fixed="trial", random=f"{model}(trial,k=2):id(g)").fit(
            **inputs
        )
        z = fit.fit_result_
        l = z["loadings"]
        v = z["variance"].ravel()
        assert z["starts"] == 4
        assert_allclose(
            np.nanmax(z["start_likelihoods"]), z["likelihood"], rtol=0, atol=1e-9
        )
        assert abs(l[:, 0] @ l[:, 1]) < 1e-10
        assert np.linalg.norm(l[:, 0]) >= np.linalg.norm(l[:, 1])
        common = l @ l.T
        assert_allclose(common, v[-13:-1].reshape(2, 6).T @ v[-13:-1].reshape(2, 6))
        assert_allclose(
            np.diag(common) / np.diag(z["covariance"]), z["explained"].ravel()
        )
        if model == "fa":
            assert z["boundary"] and min(v[:6]) < 1e-10
            assert_allclose(common + np.diag(v[:6]), z["covariance"])
        else:
            assert_allclose(common, z["covariance"])
        assert np.all(np.diff(z["history"].ravel()) >= -1e-9)
        assert np.isfinite(z["variance_se"][-1, 0])


def test_shifted_slopes() -> None:
    rng = np.random.default_rng(307)
    g = np.arange(360) % 30
    x = rng.normal(size=len(g))
    b = rng.normal(size=(2, 30))
    y = b[0, g] * (1 + 0.4 * x) + x * b[1, g] + rng.normal(size=len(g))
    results = []
    for term in ["str(~g + g:x, ~us(2):id(g))", "us(pol(x,1)):g"]:
        for shift in [0, 87.0, 1e6]:
            data = {"g": g.astype(str), "x": x + shift}
            fit = MixedModel(fixed="x", random=term).fit(y=y, data=data)
            q = fit.query("predict", data=data)
            results.append((fit.fit_result_["likelihood"], q["mean"], q["pev"]))
    for ll, mean, pev in results[1:]:
        assert_allclose(ll, results[0][0], atol=1e-7, rtol=0)
        assert_allclose(mean, results[0][1], atol=2e-6, rtol=0)
        assert_allclose(pev, results[0][2], atol=2e-6, rtol=0)


@pytest.mark.parametrize(
    "random",
    ["us(trait):g", "corgh(trait):g", "us(trait):g+us(trait):b", "us(trait):vm(g,K)"],
)
def test_trait_units_do_not_change_the_fit(random: str) -> None:
    rng = np.random.default_rng(7)
    g, t, r = np.indices((20, 3, 2)).reshape(3, -1)
    u = rng.normal(size=(20, 2)) @ [[1, 0.6], [0, 0.8]]
    y = u[g] + rng.normal(size=(6, 2))[t * 2 + r] * 0.5
    y += rng.normal(size=y.shape) + [3, 50] + t[:, None]
    y[rng.random(len(g)) < 0.1, 1] = np.nan
    data = {
        "g": np.array([f"g{i:02d}" for i in g]),
        "t": np.array([f"t{i}" for i in t]),
        "b": np.array([f"b{i}" for i in t * 2 + r]),
    }
    ids = [f"g{i:02d}" for i in range(20)]
    kernels = {
        "K": (ids, 0.5 ** np.abs(np.subtract.outer(np.arange(20), np.arange(20))))
    }
    args = {"fixed": "cbind(a,c)~trait+trait:t", "random": random}
    args["residual"] = "units:us(trait)"
    extra = {"kernels": kernels} if "K" in random else {}
    fits = {
        scale: MixedModel(**args).fit(
            data=data | {"a": y[:, 0], "c": y[:, 1] * scale}, **extra
        )
        for scale in (1.0, 1e-6, 1e3, 1e6)
    }
    base, df = fits[1.0], np.isfinite(y[:, 1]).sum() - 3
    mean = base.query("predict", classify="g:trait")
    for scale, fit in fits.items():
        unit = np.array([1.0, scale])
        out = fit.fit_result_
        assert_allclose(
            out["covariance"].reshape(-1, 2, 2) / np.outer(unit, unit),
            base.fit_result_["covariance"].reshape(-1, 2, 2),
            rtol=1e-6,
            atol=1e-9,
        )
        shifted = out["likelihood"] + df * np.log(scale)
        assert_allclose(shifted, base.fit_result_["likelihood"], rtol=0, atol=2e-5)
        new = fit.query("predict", classify="g:trait")
        for key in ("mean", "std_error"):
            assert_allclose(
                new[key].reshape(-1, 2) / unit, mean[key].reshape(-1, 2), rtol=1e-6
            )


def test_manual_trait_table() -> None:
    # Section 4.7, coop. Use the printed components to check the four
    # derived estimates. The original records are not distributed here.
    v = [1.45821148, 0.13027963, 0.03443794, 1.0, 23.20554057, 2.5040174, 1.66291555]
    rng = np.random.default_rng(143)
    data = {
        "sire": np.repeat(list("ABCDE"), 5),
        "ywt": rng.normal(size=25),
        "fat": rng.normal(size=25),
    }
    fit = MixedModel(
        fixed="cbind(ywt,fat)~trait",
        random="us(trait):id(sire)",
        residual="id(units):us(trait)",
        lower=v,
        upper=v,
    ).fit(data=data)
    assert fit.fit_result_["variance_names"][3] == "units:trait!R"
    for expr, expected in [
        ("4*V1/(V1+V5)", 0.2364947),
        ("4*V3/(V3+V7)", 0.08115678),
        ("V2/sqrt(V1*V3)", 0.5813634),
        ("(V2+V6)/sqrt((V1+V5)*(V3+V7))", 0.4071449),
    ]:
        assert_allclose(
            fit.query("vpredict", formula=f"effect ~ {expr}")["estimate"],
            expected,
            atol=1e-7,
            rtol=0,
        )


def test_trait_archive() -> None:
    data = {
        "g": list("AAAABBBBCCCCDDDD"),
        "a": [
            1.0,
            2.0,
            3.0,
            5.0,
            4.0,
            5.0,
            7.0,
            6.0,
            8.0,
            9.0,
            10.0,
            10.0,
            10.0,
            11.0,
            13.0,
            14.0,
        ],
        "b": [
            4.0,
            np.nan,
            6.0,
            7.0,
            5.0,
            6.0,
            7.0,
            6.0,
            7.0,
            9.0,
            10.0,
            9.0,
            11.0,
            12.0,
            13.0,
            12.0,
        ],
    }
    v = [2.0, 0.5, 1.3, 1.0, 0.3, 0.8]
    model = MixedModel(
        fixed="cbind(a,b)~trait",
        random="us(trait):g",
        residual="units:us(trait)",
        lower=v,
        upper=v,
    ).fit(data=data)
    pred = model.query("predict", classify="g:trait")
    assert_allclose(pred["mean"][0, 0], 3.2743191869999486, atol=1e-12, rtol=0)
    assert_allclose(pred["std_error"][0, 0], 0.4786443434262155, atol=1e-12, rtol=0)
    if path := os.getenv("N4M_TRAIT_STATE"):
        Path(path).write_bytes(model.to_n4me())


def test_rice_trait_table() -> None:
    # ASReml-R 4.2, Table 7.10. Reconstruct the three reported matrices
    # from the printed parameter list with the same model on mock records.
    v = [
        3.8370236,
        2.3317436,
        1.9598665,
        1.7090708,
        0.3207441,
        2.5450260,
        1,
        2.1435663,
        0.9870784,
        2.3471096,
    ]
    rng = np.random.default_rng(433)
    data = {
        "Variety": np.repeat(list("ABCD"), 6),
        "Run": np.tile(list("abcdef"), 4),
        "syc": rng.normal(size=24),
        "sye": rng.normal(size=24),
    }
    fit = MixedModel(
        fixed="cbind(syc,sye)~trait",
        random="us(trait):id(Variety)+us(trait):id(Run)",
        residual="id(units):us(trait)",
        lower=v,
        upper=v,
    ).fit(data=data)
    result = fit.fit_result_
    assert result["variance_names"][6] == "units:trait!R"
    for suffix, expected in [
        ("", [3.84, 1.96, 2.33]),
        ("_2", [1.71, 2.55, 0.32]),
        ("_residual", [2.14, 2.35, 0.99]),
    ]:
        matrix = result["covariance" + suffix]
        assert_allclose(matrix[[0, 1, 1], [0, 1, 0]], expected, atol=0.005, rtol=0)


def test_component_errors_and_vpredict() -> None:
    rng = np.random.default_rng(501)
    g, t, _ = np.indices((50, 2, 4)).reshape(3, -1)
    y = (
        rng.normal(size=50)[g]
        + rng.normal(size=(50, 2))[g, t]
        + rng.normal(size=len(g))
    )
    data = {"g": g.astype(str), "t": t.astype(str)}
    fit = MixedModel(fixed="t", random="us(t):g").fit(y=y, data=data)
    result = fit.fit_result_
    assert not result["boundary"]
    inverse = np.linalg.inv(result["ai"])
    assert_allclose(
        result["variance_se"].ravel(), np.sqrt(inverse.diagonal()), rtol=1e-10
    )
    a, b, c, _ = result["variance"].ravel()
    grad = np.array([-b / (2 * a), 1, -b / (2 * c), 0]) / np.sqrt(a * c)
    corr = fit.query("vpredict", formula="rg ~ V2 / sqrt(V1 * V3)")
    assert_allclose(corr["estimate"], result["correlation"][0, 1])
    assert_allclose(corr["se"], np.sqrt(grad @ inverse @ grad), rtol=1e-10)
    # Insufficiently replicated cells confound the genetic and plot variances.
    with pytest.raises(N4MError, match="confounded"):
        MixedModel(fixed="t", random="us(t):g").fit(
            y=y[::4], data={k: x[::4] for k, x in data.items()}
        )


def test_correlation_at_one() -> None:
    rng = np.random.default_rng(931)
    g, t, r = np.indices((40, 3, 3)).reshape(3, -1)
    y = rng.normal(size=40)[g] + t + 0.2 * (r - 1)
    opts = {"y": y, "factors": {"g": g.astype(str), "t": t.astype(str)}}
    for form in ["cor", "corv"]:
        out = MixedModel(fixed="t", random=form + "(t):g").fit(**opts).fit_result_
        assert_allclose(out["correlation"], 1.0, atol=1e-8, rtol=0)
        assert out["boundary"] and out["projected_score"] < 1e-8
    with pytest.raises(N4MError, match="indefinite"):
        v = [1.0, 2.0, 1.0, 0.0, 0.0, 1.0, 1.0]
        MixedModel(fixed="t", random="us(t):g", lower=v, upper=v).fit(**opts)


def test_manual_grass_reml() -> None:
    # ASReml-R 4.2, section 7.5. With five responses and two groups of
    # seven, the within-group scatter is sufficient for REML. Construct
    # centered contrasts with this scatter from the printed covariance.
    # No original plant records or individual predictions are inferred.
    v = np.array(
        [
            37.22619,
            23.39345,
            41.51952,
            51.65238,
            61.91690,
            259.12143,
            70.81131,
            57.61452,
            331.80679,
            551.50690,
            73.78571,
            62.56905,
            330.85060,
            533.75583,
            542.17548,
        ]
    )
    se = np.array(
        [
            15.19746,
            13.20622,
            16.95020,
            32.03385,
            34.87146,
            105.78573,
            46.13796,
            46.74179,
            145.20148,
            225.15083,
            46.21260,
            46.92685,
            144.32316,
            220.58712,
            221.34133,
        ]
    )
    a = lower(v, 5)
    q = np.linalg.qr(np.eye(7)[:, :5] - 1 / 7)[0]
    y = np.tile(q @ np.linalg.cholesky(6 * a).T, (2, 1))
    data = dict(zip(["y1", "y3", "y5", "y7", "y10"], y.T, strict=True))
    data["Tmt"] = np.repeat(["HC", "MAV"], 7)
    fit = MixedModel(
        fixed="cbind(y1,y3,y5,y7,y10) ~ trait + Tmt + trait:Tmt",
        residual="id(units):us(trait)",
    ).fit(data=data)
    z = fit.fit_result_
    assert_allclose(z["variance"].ravel()[1:], v, rtol=0, atol=5e-6)
    # The manual stops earlier and prints five decimals for the inputs.
    assert_allclose(z["variance_se"].ravel()[1:], se, rtol=5e-6, atol=5e-6)
    assert round(z["likelihood"] + 30 * np.log(2 * np.pi), 2) == -158.04


def test_separated_factor_optima() -> None:
    # The first start converges but a different loading pattern fits better.
    g, t, _ = np.indices((12, 4, 3)).reshape(3, -1)
    rng = np.random.default_rng(3)
    y = rng.normal(size=(12, 4))[g, t] + rng.normal(size=len(g))
    fit = MixedModel(fixed="t", random="fa(t,1):g").fit(
        y=y, data={"g": g.astype(str), "t": t.astype(str)}
    )
    z = fit.fit_result_
    ll = z["start_likelihoods"]
    assert np.nanmax(ll) - np.nanmin(ll) > 0.5
    assert_allclose(z["likelihood"], np.nanmax(ll), atol=1e-10, rtol=0)
    assert_allclose(z["likelihood"], -241.7862142632, atol=1e-7, rtol=0)


def test_standalone_structure_and_workspace_budget() -> None:
    rng = np.random.default_rng(550)
    t = np.tile(list("ABC"), 24)
    y = rng.normal(size=len(t))

    def fit(budget: int) -> MixedModel:
        return MixedModel(
            random="cor(t,init=c(F=.3)):id(dummy)",
            lower=[0.3, 1.2, 0.6],
            upper=[0.3, 1.2, 0.6],
            memory_limit=budget,
        ).fit(y=y, factors={"t": t, "dummy": ["all"] * len(t)})

    model = MixedModel(
        random="corv(t,init=c(F=.3,F=1.2))", residual="idv(units,init=c(F=.6))"
    ).fit(y=y, factors={"t": t})
    result = fit(0).fit_result_
    assert_allclose(result["covariance"], np.eye(3) * 0.84 + 0.36)
    assert_allclose(model.fit_result_["covariance"], result["covariance"])
    assert_allclose(model.fit_result_["likelihood"], result["likelihood"])
    budget = int(result["required_bytes"])
    assert_allclose(fit(budget).fit_result_["likelihood"], result["likelihood"])
    with pytest.raises(N4MError, match=f"{budget} bytes, over memory_limit"):
        fit(budget - 1)


def test_expand_kernel_for_new_genotype() -> None:
    g, t, _ = np.indices((8, 3, 3)).reshape(3, -1)
    rng = np.random.default_rng(47)
    y = rng.normal(size=len(g))
    ids = np.arange(9)
    k = 0.6 ** abs(ids[:, None] - ids)
    estimates = []
    for n in [8, 9]:
        theta = [0.3, 1.2, 0.6]
        fit = MixedModel(
            fixed="t", random="corv(t):vm(g,K)", lower=theta, upper=theta
        ).fit(
            y=y,
            factors={"g": g.astype(str), "t": t.astype(str)},
            kernels={"K": (ids[:n].astype(str).tolist(), k[:n, :n])},
        )
        query = fit.query(
            "predict",
            classify="g:t",
            levels={"g": ["8"]},
            kernels={"K": (ids.astype(str).tolist(), k)},
        )
        estimates.append(query)
    for field in ("mean", "vcov", "std_error"):
        assert_allclose(estimates[0][field], estimates[1][field], atol=1e-10, rtol=0)
