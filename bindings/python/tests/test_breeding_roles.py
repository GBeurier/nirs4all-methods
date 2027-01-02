"""Public mixed regressions and breeding designs against independent small calculations."""

import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import (
    CandidateRank,
    HybridGBLUP,
    InbredParents,
    MixedModel,
    PanelStability,
    TwoStage,
)
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import jaccard
from scipy.stats import rankdata


def close(actual, expected):
    assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


def dense(y, x, cov, cross, prior, fixed):
    inv = np.linalg.inv(cov)
    c = np.linalg.inv(x.T @ inv @ x)
    beta = c @ x.T @ inv @ y
    z = inv @ (y - x @ beta)
    h = fixed - cross @ inv @ x
    return fixed @ beta + cross @ z, prior - cross @ inv @ cross.T + h @ c @ h.T


@pytest.mark.parametrize("reml", [False, True])
def test_random_regression(reml: bool) -> None:
    rng = np.random.default_rng(375)
    n = 66
    g = np.arange(n) % 6
    trial = np.arange(n) // 6 % 2
    x = rng.normal(size=n)
    y = rng.normal(size=n) + x * g + 1e6
    w = rng.uniform(0.5, 2, n)
    X = np.c_[np.ones(n), x]
    Z = np.eye(6)[g]
    same = Z @ Z.T
    K = 0.6 ** abs(np.subtract.outer(np.arange(6), np.arange(6)))
    A = Z @ K @ Z.T
    W = np.outer(x, x)
    data = {"g": g.astype(str), "trial": trial.astype(str), "x": x}
    fixed = np.array([1.5, 2.0, 0.7, 0.6, 1.4])
    args = {
        "fixed": "x",
        "random": "vm(g,K):x+diag(trial):g:x",
        "reml": reml,
        "lower": fixed,
        "upper": fixed,
    }

    def fit(residual):
        return MixedModel(residual=residual, **args).fit(
            y=y,
            sample_weight=w,
            data=data,
            kernels={"K": (list("543210"), K[::-1, ::-1])},
        )

    fit1 = fit("dsum(~units | trial)")
    out = fit1.fit_result_
    fit2 = fit("at(trial):units")
    assert_array_equal(out["variance"], fit2.fit_result_["variance"])
    V = [
        A * W,
        *(same * W * np.outer(trial == j, trial == j) for j in range(2)),
        *(np.diag((trial == j) / w) for j in range(2)),
    ]
    cov = sum(v * t for v, t in zip(V, fixed, strict=True))
    G = cov - np.diag(fixed[3 + trial] / w)
    inv = np.linalg.inv(cov)
    C = np.linalg.inv(X.T @ inv @ X)
    P = inv - inv @ X @ C @ X.T @ inv
    z = P @ (y - 1e6)
    F = np.column_stack([v @ z for v in V])
    ll = (n - 2 * reml) * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1] + (y - 1e6) @ z
    if reml:
        ll -= np.linalg.slogdet(C)[1]
    close(out["likelihood"], -ll / 2)
    close(out["ai"], F.T @ P @ F / 2)
    close(
        out["score"].ravel(),
        [(z @ v @ z - np.trace((P if reml else inv) @ v)) / 2 for v in V],
    )
    ref, pev = dense(y - 1e6, X, cov, G, G, X)
    state = fit1.to_n4me(allow_training_rows=True)
    loaded = MixedModel.from_n4me(state)
    assert loaded.to_n4me(allow_training_rows=True) == state
    pred = loaded.query("contrast", data=data)
    close(pred["mean"].ravel() - 1e6, ref)
    close(pred["vcov"], pev)


def test_missing_first_plot_and_joint_kernel() -> None:
    g = np.array(list("zabcabcabc"))
    x = np.arange(10.0) - 4
    y = np.array([np.nan, 2, 1, 3, 4, 0, 1, 2, 0, 2])
    ids = list("abcz")
    K = 0.6 ** abs(np.subtract.outer(np.arange(5), np.arange(5)))
    params = {
        "random": "vm(g,K)+vm(g,K):x",
        "lower": [1.0, 2.0, 0.5],
        "upper": [1.0, 2.0, 0.5],
    }
    fit = MixedModel(**params).fit(
        y=y, data={"g": g, "x": x}, kernels={"K": (ids, K[:4, :4])}
    )
    clean = MixedModel(**params).fit(
        y=y[1:], data={"g": g[1:], "x": x[1:]}, kernels={"K": (ids + ["u"], K)}
    )
    rows = {"g": ["u", "a", "z"], "x": [1.0, 0.5, 2.0]}
    q = fit.query("contrast", data=rows, kernels={"K": (ids + ["u"], K)})
    assert fit.fit_result_["n_dropped"] == 1
    ref = clean.query("contrast", data=rows)
    for name in ("mean", "vcov"):
        close(q[name], ref[name])


def test_basis_variances() -> None:
    rng = np.random.default_rng(7)
    n = 48
    x = rng.normal(size=n)
    g = np.arange(n) % 6
    y = x * g + rng.normal(size=n)
    # Normalized Legendre columns. Those of pol have the same leading coefficients.
    u = 2 * (x - x.min()) / np.ptp(x) - 1
    L = np.polynomial.legendre.legvander(u, 2) * np.sqrt(np.arange(3) + 0.5)
    c = np.full(n, 0.5**0.5)
    z = 1.5**0.5 * (u - u.mean())
    w = u**2 - np.polynomial.Polynomial.fit(u, u**2, 1)(u)
    P = np.c_[c, z, 1.5 * 2.5**0.5 * w]
    Z = np.eye(6)[g]
    data = {
        "g": g.astype(str),
        "x": x,
        "h": (np.arange(n) // 6 % 2).astype(str),
        "z": np.c_[x, x**2],
    }
    table = np.array([[1.0, 2.0], [3.0, -1.0]])
    for term, basis, v in [
        ("g:x", x[:, None], [2.0]),
        ("x:g", x[:, None], [2.0]),
        ("g:leg(x,2)", L, [2.0]),
        ("g:pol(x,1)", P[:, :2], [2.0]),
        ("g:pol(x,2)", P, [2.0]),
        ("g:pol(x,-2)", P[:, 1:], [2.0]),
        ("diag(pol(x,1)):g", P[:, :2], [2.0, 0.7]),
        ("g:grp(z)", data["z"], [2.0]),
        ("g:mbf(h)", table[np.arange(n) // 6 % 2], [2.0]),
    ]:
        G = (Z @ Z.T) * ((basis * v) @ basis.T)
        X = np.ones((n, 1))
        expected, pev = dense(y, X, G + np.eye(n), G, G, X)
        fit = MixedModel(random=term, lower=v + [1.0], upper=v + [1.0]).fit(
            y=y, data=data, tables={"h": (["0", "1"], table)} if "mbf" in term else None
        )
        assert len(fit.fit_result_["variance"]) == len(v) + 1
        loaded = MixedModel.from_n4me(fit.to_n4me(allow_training_rows=True))
        if "pol" in term or "leg" in term:
            grid = loaded.query("predict", classify="g:x", levels={"g": ["0"]})
            assert grid["mean"].size == n
        pred = loaded.query("contrast", data=data)
        close(pred["mean"].ravel(), expected)
        close(pred["vcov"], pev)
    fit = MixedModel(random="g+x:g", lower=[2.0, 3.0, 1.0], upper=[2.0, 3.0, 1.0]).fit(
        y=y, data=data
    )
    q = fit.query("predict", data={"g": ["new"], "x": [2.0]})
    assert q["unseen"][0]
    close(q["pev"] - fit.query("predict", data={"g": ["new"], "x": [0.0]})["pev"], 12.0)
    residual = MixedModel(
        residual="dsum(~units|h)", lower=[1.0, 2.0], upper=[1.0, 2.0]
    ).fit(y=y, data=data)
    close(
        residual.query("predict")["mean"],
        np.average(y, weights=1 / (1 + np.arange(n) // 6 % 2)),
    )


def relationship(x):
    p = x.mean(axis=0) / 2
    z = x - 2 * p
    return z @ z.T / (2 * p @ (1 - p))


def test_hybrid_gblup() -> None:
    rng = np.random.default_rng(7)
    A = rng.integers(2, size=(6, 19)) * 2.0
    B = rng.integers(2, size=(5, 19)) * 2.0
    i, j = np.indices((6, 5)).reshape(2, -1)
    X = np.c_[A[i], B[j]]
    y = rng.normal(size=i.size)
    u = relationship(A)[np.ix_(i, i)]
    v = relationship(B)[np.ix_(j, j)]
    G = 1.5 * u + 0.7 * v + 0.3 * u * v
    F = np.ones((len(y), 1))
    mean, pev = dense(
        y[:-1],
        F[:-1],
        G[:-1, :-1] + np.eye(len(y) - 1),
        G[-1:, :-1],
        G[-1:, -1:],
        F[-1:],
    )
    f = {
        "mother": np.char.add("m", i[:-1].astype(str)),
        "father": np.char.add("f", j[:-1].astype(str)),
    }
    model = HybridGBLUP(variance=[1.5, 0.7, 0.3, 1.0]).fit(
        np.asfortranarray(X[:-1]), y[:-1], factors=f
    )
    q = model.query("predict", X[-1:], factors={"mother": ["m5"], "father": ["f4"]})
    assert q["unseen"][0] == 1
    assert not np.any(model.query("predict", X[:-1], factors=f)["unseen"])
    with pytest.raises(N4MError, match="conflicting"):
        model.query("predict", X[-1:], factors={"mother": ["m0"], "father": ["f4"]})
    close(q["mean"].ravel(), mean)
    close(q["pev"], pev)
    close(q["effects"].sum() + model.fit_result_["blue"][0, 0], mean)
    held_out = np.r_[X[:-1], np.full_like(X[-1:], 2.0)]
    extra = {key: np.append(values, "new_" + key) for key, values in f.items()}
    omitted = HybridGBLUP(variance=[1.5, 0.7, 0.3, 1.0]).fit(
        held_out, np.r_[y[:-1], np.nan], factors=extra
    )
    assert_array_equal(omitted.predict(X), model.predict(X))
    with pytest.raises(N4MError):
        model.to_n4me()
    with pytest.raises(N4MError, match="C1"):
        HybridGBLUP().fit(
            X[:-1], y[:-1], factors={"mother": f["mother"], "father": f["mother"]}
        )
    X[0, 0] = 1
    with pytest.raises(N4MError):
        HybridGBLUP().fit(X[:-1], y[:-1], factors=f)


def test_two_stage() -> None:
    rng = np.random.default_rng(375)
    M = rng.binomial(2, 0.5, (8, 20)).astype(float)
    i, t, b = np.indices((8, 3, 3)).reshape(3, -1)
    n = len(i)
    y = rng.normal(size=n) + t + M[i, 0]
    w = rng.uniform(0.25, 2, n)
    f = {"genotype": i.astype(str), "trial": t.astype(str), "block": b.astype(str)}
    X = M[i]
    model = TwoStage(fixed="~trial", stage_variance=[0.6, 1.0], variance=[1.4])
    model.fit(X, y, factors=f, sample_weight=w)
    G = 1.4 * relationship(M)[np.ix_(i, i)]
    D = np.eye(3)[t]
    R = np.diag(1 / w) + 0.6 * np.equal.outer(3 * t + b, 3 * t + b)
    expected, pev = dense(y, D, G + R, G, G, D)
    q = model.query("predict", X, factors={"trial": f["trial"]})
    close(q["mean"].ravel(), expected)
    close(q["pev"].ravel(), pev.diagonal())
    ids = model.query("predict", M[[6, 0, 1]], factors={"genotype": ["6", "0", "new"]})
    assert_array_equal(ids["unseen"], [0, 0, 1])
    with pytest.raises(N4MError, match="conflicting"):
        model.query("predict", M[[0, 1]], factors={"genotype": ["new", "new"]})
    V = model.fit_result_["stage_covariance"]
    assert V[0, 1] > 0.01 and V[0, 8] == 0
    f["marker"] = np.arange(20).astype(str)
    model.fit(X, y, factors=f, sample_weight=w)
    loaded = TwoStage.from_n4me(model.to_n4me(allow_training_rows=True))
    close(
        loaded.predict(
            X[:, ::-1], factors={"marker": f["marker"][::-1], "trial": f["trial"]}
        ),
        expected,
    )
    with pytest.raises(N4MError, match="marker"):
        loaded.predict(X)
    with pytest.raises(N4MError, match="unseen fixed"):
        loaded.predict(X[:1], factors={"marker": f["marker"], "trial": ["later"]})


def test_candidate_rank() -> None:
    ids = list("dbacfe")
    y = np.array([1, 2, 2, 0, 3, 1.0])
    group = np.repeat(["a", "b"], 3)
    r = CandidateRank(cutoff=1).run(y[:, None], factors={"id": ids, "group": group})
    assert_array_equal(
        r["rank"], rankdata(-y.reshape(2, 3), method="min", axis=1).ravel()
    )
    assert r["selected"] == ["a", "b", "f"]
    with pytest.raises(N4MError):
        CandidateRank().run(y[:, None], factors={"id": ["a"] * 6})


def test_panel_stability() -> None:
    panels = np.array([[1.0, 0, 1, 0], [1, 0, 0, 1]])
    f = {"chromosome": list("aabb"), "maf_bin": list("1122")}
    choices = [np.r_[a, b] for a, b in product(np.eye(2), repeat=2)]
    draws = np.array(list(product(choices, repeat=2)))
    out = PanelStability(exhaustive=True).run(
        panels, factors=f, X_target=draws.reshape(-1, 4)
    )
    ref = np.array([1 - jaccard(a, b) for a, b in draws])
    close(out["null_means"].ravel(), ref)
    close(out["inclusion"].ravel(), panels.mean(0))
    close(out["upper_tail"], np.mean(ref >= 1 - jaccard(*panels)))
    with pytest.raises(N4MError):
        PanelStability().run(panels, factors=f, X_target=np.ones_like(panels))


def test_inbred_parents() -> None:
    X = np.array([[0, 1, 0], [1, 1, 2], [2, 1, 0]], float)
    out = InbredParents().run(X, factors={"mother": list("aab"), "father": list("xyy")})
    assert out["parents"] == list("axyb")
    for j in range(3):
        feasible = [
            a
            for a in product([0, 1], repeat=4)
            if np.array_equal([a[0] + a[1], a[0] + a[2], a[3] + a[2]], X[:, j])
        ]
        for i in range(4):
            doses = {2 * a[i] for a in feasible}
            assert out["dose"][i, j] == (next(iter(doses)) if len(doses) == 1 else 3)
            assert out["ambiguous"][i, j] == (len(doses) > 1)
            assert out["inconsistent"][i, j] == (not doses)
    with pytest.raises(N4MError):
        InbredParents().run(X, factors={"mother": list("aab"), "father": list("xyb")})


def test_shared_replay() -> None:
    x = np.array([[0, 0], [0, 2], [2, 0], [2, 2]], float)
    i, j = np.repeat(np.arange(4), 4), np.tile(np.arange(4), 4)
    y = np.arange(16.0) % 5
    for name, m, X, f in [
        (
            "hybrid",
            HybridGBLUP(variance=[1.0, 2.0, 0.5, 1.0]),
            np.c_[x[i], x[j]],
            {"mother": np.array(list("ABCD"))[i], "father": np.array(list("abcd"))[j]},
        ),
        (
            "stage",
            TwoStage(stage_variance=[0.6, 1.0], variance=[1.0]),
            x[i],
            {
                "genotype": i.astype(str),
                "trial": (j // 2).astype(str),
                "block": (j % 2).astype(str),
            },
        ),
    ]:
        m.fit(X, y, factors=f)
        state = m.to_n4me(allow_training_rows=True)
        assert_array_equal(m.from_n4me(state).predict(X), m.predict(X))
        if path := os.getenv("N4M_BREEDING_STATES"):
            (Path(path) / f"{name}.n4me").write_bytes(state)


def test_shared_slope_replay() -> None:
    v = [1.0, 2.0, 0.5, 1.5]
    fit = MixedModel(random="g+g:x", residual="dsum(~units|h)", lower=v, upper=v).fit(
        y=np.arange(16.0) % 5,
        data={
            "g": list("AAAABBBBCCCCDDDD"),
            "h": list("abab" * 4),
            "x": np.tile(np.arange(4.0), 4),
        },
    )
    state = fit.to_n4me()
    q = MixedModel.from_n4me(state).query("predict", classify="g")
    close(q["mean"][0], 1.6955042794507595)
    close(q["pev"][0], 0.186002274278662)
    if path := os.getenv("N4M_BREEDING_STATES"):
        (Path(path) / "slopes.n4me").write_bytes(state)


def test_field_and_genetic_reml() -> None:
    rng = np.random.default_rng(375)
    markers = rng.binomial(2, 0.5, (12, 20)).astype(float)
    i, t, b = np.indices((12, 3, 4)).reshape(3, -1)
    y = rng.normal(size=len(i)) + 2 * t + markers[i, 0] + rng.normal(size=12)[b + 4 * t]
    factors = {
        "genotype": i.astype(str),
        "trial": t.astype(str),
        "block": b.astype(str),
    }
    fit = TwoStage().fit(markers[i], y, factors=factors)
    field = fit.fit_result_["stage_variance"].ravel()
    genetic = fit.fit_result_["variance"].ravel()
    assert len(field) == 6 and np.all(field > 0) and genetic[0] > 0 and genetic[1] == 1
    replay = TwoStage.from_n4me(fit.to_n4me(allow_training_rows=True))
    assert_array_equal(fit.predict(markers), replay.predict(markers))
    fixed = TwoStage(stage_variance=field, variance=genetic[:1]).fit(
        markers[i], y, factors=factors
    )
    close(fixed.predict(markers), fit.predict(markers))
