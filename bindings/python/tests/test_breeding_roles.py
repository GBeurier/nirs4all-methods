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
    with pytest.raises(N4MError, match="pools="):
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


def feature_model(
    doses: np.ndarray, first: np.ndarray, second: np.ndarray, reciprocal: str
) -> tuple[list[np.ndarray], np.ndarray]:
    """Explicit marker and marker-pair features of crosses in one shared pool.

    `first` and `second` hold twice the transmitted alleles of each parent, so
    a plant and the mean of a cross go through the same code.
    """
    p = doses.mean(0) / 2
    keep = (p > 0) & (p < 1)
    scale = np.sqrt((2 * p * (1 - p))[keep].sum())
    u, v = (((x - 2 * p)[:, keep]) / scale for x in (first, second))
    outer = np.einsum("ij,ik->ijk", u, v)
    other = outer.transpose(0, 2, 1)
    terms = [u + v, (outer + other).reshape(len(u), -1) / np.sqrt(2)]
    if reciprocal != "none":
        terms.append(u - v)
    if reciprocal == "full":
        terms.append((outer - other).reshape(len(u), -1) / np.sqrt(2))
    return terms, p


def diallel(rng: np.random.Generator, doses: np.ndarray) -> tuple[np.ndarray, ...]:
    """Every ordered cross and self, two plots each, in a random order."""
    i, j = np.indices((len(doses), len(doses))).reshape(2, -1)
    order = rng.permutation(np.repeat(np.arange(i.size), 2))
    i, j = i[order], j[order]
    return i, j, rng.normal(size=i.size)


@pytest.mark.parametrize("reciprocal", ["none", "general", "full"])
def test_shared_pool_diallel(reciprocal: str) -> None:
    rng = np.random.default_rng(11)
    doses = rng.integers(2, size=(5, 13)) * 2.0
    i, j, y = diallel(rng, doses)
    train = ~((i == 1) & (j == 3))  # the reciprocal 3 x 1 stays observed
    X = np.c_[doses[i], doses[j]]
    names = np.array([f"p{k}" for k in range(5)])
    variance = [1.3, 0.6, 0.4, 0.2][: {"none": 2, "general": 3, "full": 4}[reciprocal]]
    terms, _ = feature_model(doses, doses[i], doses[j], reciprocal)
    G = sum(v * z @ z.T for v, z in zip(variance, terms, strict=True))
    F = np.ones((y.size, 1))
    f = {"mother": names[i], "father": names[j]}
    spec = {"pools": "shared", "reciprocal": reciprocal}
    model = HybridGBLUP(variance=[*variance, 0.8], **spec).fit(
        X[train], y[train], factors={k: v[train] for k, v in f.items()}
    )
    q = model.query("predict", X, factors=f)
    for k in (
        np.flatnonzero(~train)[0],
        np.flatnonzero(i == j)[0],
        np.flatnonzero(train)[0],
    ):
        mean, pev = dense(
            y[train],
            F[train],
            G[np.ix_(train, train)] + 0.8 * np.eye(train.sum()),
            G[k : k + 1, train],
            G[k : k + 1, k : k + 1],
            F[:1],
        )
        close(q["mean"][k], mean)
        close(q["pev"][k : k + 1], pev)
        close(q["effects"][k].sum() + model.fit_result_["blue"][0, 0], mean)
    # Without reciprocal effects 1 x 3 has the value of the observed 3 x 1.
    assert q["unseen"][np.flatnonzero(~train)[0]] == (reciprocal != "none")
    state = model.from_n4me(model.to_n4me(allow_training_rows=True))
    assert_array_equal(state.predict(X), model.predict(X))
    if reciprocal == "none":
        close(model.query("predict", np.c_[doses[j], doses[i]])["mean"], q["mean"])


def test_shared_pool_matches_separate_pools() -> None:
    """Groups that segregate at different loci are unrelated in the shared pool."""
    rng = np.random.default_rng(5)
    A, B = np.ones((6, 24)), np.ones((4, 24))
    A[:, :12] = rng.permuted(np.tile([[0.0], [2]], (3, 12)), axis=0)
    B[:, 12:] = rng.permuted(np.tile([[0.0], [2]], (2, 12)), axis=0)
    i, j = np.indices((6, 4)).reshape(2, -1)
    y = rng.normal(size=i.size)
    X = np.c_[A[i], B[j]]
    f = {
        "mother": np.char.add("m", i.astype(str)),
        "father": np.char.add("f", j.astype(str)),
    }
    separate = HybridGBLUP(variance=[0.9, 0.9, 0.5, 1.0], parents="any").fit(
        X, y, factors=f
    )
    shared = HybridGBLUP(variance=[0.9, 0.5, 1.0], parents="any", pools="shared").fit(
        X, y, factors=f
    )
    left, right = (m.query("predict", X) for m in (separate, shared))
    for key in ("mean", "pev", "reliability"):
        close(left[key], right[key])


@pytest.mark.parametrize("pools", ["separate", "shared"])
def test_segregating_parents(pools: str) -> None:
    """Enumerate every gamete to obtain the covariance of single plants."""
    rng = np.random.default_rng(3)
    shared = pools == "shared"
    groups = [rng.integers(3, size=(4, 5)) * 1.0 for _ in range(1 if shared else 2)]
    mothers, fathers = groups[0], groups[-1]
    for x in groups:
        x[0], x[1] = 0, 2
    i, j = (k.ravel() for k in np.indices((4, 4)))
    plants = rng.integers(1, 5, size=i.size) * 1.0
    y = rng.normal(size=i.size)

    def features(u: np.ndarray, v: np.ndarray) -> list[np.ndarray]:
        if shared:
            return feature_model(mothers, u, v, "full")[0]
        z = []
        for x, side in ((mothers, u), (fathers, v)):
            p = x.mean(0) / 2
            z.append((side - 2 * p) / np.sqrt((2 * p * (1 - p)).sum()))
        return [*z, np.einsum("ij,ik->ijk", *z).reshape(len(u), -1)]

    def gametes(x: np.ndarray) -> np.ndarray:
        choices = [(0.0, 2.0) if dose == 1 else (dose,) for dose in x]
        return np.array(list(product(*choices)))

    variance = [1.1, 0.7, 0.5, 0.3][: 4 if shared else 3]
    means = features(mothers[i], fathers[j])
    G = sum(v * z @ z.T for v, z in zip(variance, means, strict=True))
    V = G.copy()
    for k in range(i.size):
        a, b = gametes(mothers[i[k]]), gametes(fathers[j[k]])
        u, v = (w.ravel() for w in np.indices((len(a), len(b))))
        for scale, z in zip(variance, features(a[u], b[v]), strict=True):
            V[k, k] += (
                scale * ((z**2).sum(1).mean() - (z.mean(0) ** 2).sum()) / plants[k]
            )
    names = [
        np.char.add(k, n.astype(str))
        for k, n in (("a", i), ("a" if shared else "b", j))
    ]
    spec = {"pools": pools, "parents": "any"} | (
        {"reciprocal": "full"} if shared else {}
    )
    model = HybridGBLUP(variance=[*variance, 0.9], **spec)
    X = np.c_[mothers[i], fathers[j]]
    f = dict(zip(("mother", "father"), names, strict=True))
    model.fit(X, y, factors=f, covariates={"plants": plants})
    q = model.query("predict", X[6:7])
    F = np.ones((y.size, 1))
    mean, pev = dense(y, F, V + 0.9 * np.eye(y.size), G[6:7], G[6:7, 6:7], F[:1])
    close(q["mean"].ravel(), mean)
    close(q["pev"], pev)
    # Without counts the records are means of many plants.
    mean, _ = dense(y, F, G + 0.9 * np.eye(y.size), G[6:7], G[6:7, 6:7], F[:1])
    close(model.fit(X, y, factors=f).predict(X[6:7]).ravel(), mean)


def test_three_way_cross_is_the_mean_of_its_single_crosses() -> None:
    rng = np.random.default_rng(8)
    doses = rng.integers(2, size=(6, 17)) * 2.0
    i, j = np.triu_indices(6, 1)
    y = rng.normal(size=i.size)
    names = np.array(list("ABCDEF"))
    model = HybridGBLUP(variance=[1.0, 0.5, 0.7], pools="shared", parents="any").fit(
        np.c_[doses[i], doses[j]], y, factors={"mother": names[i], "father": names[j]}
    )
    single = model.predict(np.c_[doses[[0, 1]], doses[[2, 2]]])
    close(model.predict(np.r_[doses[:2].mean(0), doses[2]][None]), single.mean())


def test_reciprocal_effects_through_relationships() -> None:
    """Related parents identify both roles without a parent used twice."""
    doses = np.array(
        [[0, 0, 0], [0, 0, 2], [0, 2, 2], [2, 0, 0], [2, 2, 0], [2, 2, 2.0]]
    )
    names = np.array(list("abcdef"))
    factorial = np.indices((3, 3)).reshape(2, -1) + [[0], [3]]
    for reciprocal, pairs in (("general", factorial), ("full", np.triu_indices(6, 1))):
        i, j = (np.repeat(k, 2) for k in pairs)
        y = np.random.default_rng(1).normal(size=i.size)
        terms, _ = feature_model(doses, doses[i], doses[j], reciprocal)
        variance = [1.0, 0.8, 0.6, 0.4][: len(terms)]
        G = sum(v * z @ z.T for v, z in zip(variance, terms, strict=True))
        model = HybridGBLUP(
            variance=[*variance, 0.5], pools="shared", reciprocal=reciprocal
        ).fit(
            np.c_[doses[i], doses[j]],
            y,
            factors={"mother": names[i], "father": names[j]},
        )
        V = G + 0.5 * np.eye(y.size)
        mean, _ = dense(y, np.ones((y.size, 1)), V, G[:1], G[:1, :1], np.ones((1, 1)))
        close(model.predict(np.c_[doses[i], doses[j]][:1]).ravel(), mean)


def test_reciprocal_term_that_cancels() -> None:
    """One marker has no antisymmetric pair, rounding must not replace it."""
    doses = np.array([2.0, 0, 1, 1, 0])[:, None]
    i = np.repeat([3, 4, 3, 0, 1, 1, 2, 0], 2)
    j = np.repeat([0, 2, 2, 1, 0, 2, 3, 3], 2)
    names = np.array(list("abcde"))
    y = np.random.default_rng(3).normal(size=16)
    with pytest.raises(N4MError, match="specific_reciprocal, its effect is the same"):
        HybridGBLUP(pools="shared", parents="any", reciprocal="full").fit(
            np.c_[doses[i], doses[j]],
            y,
            factors={"mother": names[i], "father": names[j]},
        )
    # With known variances the term is zero and the rest of the model holds.
    f = {"mother": names[i], "father": names[j]}
    X = np.c_[doses[i], doses[j]]
    spec = {"pools": "shared", "parents": "any"}
    known = [1.0, 0.5, 0.4]
    full = HybridGBLUP(reciprocal="full", variance=[*known, 0.3, 1.0], **spec)
    general = HybridGBLUP(reciprocal="general", variance=[*known, 1.0], **spec)
    left, right = (m.fit(X, y, factors=f).query("predict", X) for m in (full, general))
    close(left["mean"], right["mean"])
    close(left["pev"], right["pev"])


def test_rounding_makes_no_reciprocal_effect() -> None:
    """Neither the variance between plants nor a query brings the term back."""
    i, j = np.indices((3, 3)).reshape(2, -1).repeat(2, axis=1)
    X = np.array([1.0, 1, 2])[np.c_[i, j]]
    y = np.random.default_rng(0).normal(size=18)
    data = {
        "factors": {"mother": i.astype(str), "father": j.astype(str)},
        "covariates": {"plants": np.ones(18)},
    }
    spec = {"pools": "shared", "parents": "any"}
    with pytest.raises(N4MError, match="specific_reciprocal, its effect is the same"):
        HybridGBLUP(reciprocal="full", **spec).fit(X, y, **data)
    fixed = {"reciprocal": "full", "variance": [0.0, 0, 0, 1, 1]}
    q = HybridGBLUP(**fixed, **spec).fit(X, y, **data).query("predict", X)
    close(q["effects"], 0)
    close(q["mean"], y.mean())


def test_uniform_mothers() -> None:
    """Mothers without differences still segregate, known terms stay in the model."""
    B = np.array([[0.0, 0], [1, 2], [0, 2]])
    i, j = np.indices((3, 3)).reshape(2, -1).repeat(3, axis=1)
    X = np.c_[np.ones((27, 2)), B[j]]
    plants = np.arange(27) % 3 + 1.0
    y = np.random.default_rng(2).normal(size=27)
    f = {"mother": i.astype(str), "father": (j + 3).astype(str)}
    variance = [1.0, 2.0, 0.5, 0.8]
    K = relationship(B)
    spread = B.mean(0) * (1 - B.mean(0) / 2)
    h = (B * (2 - B)).sum(1) / spread.sum()
    # Both maternal loci are heterozygous, one relationship of 2 per gamete.
    inner = np.diag(K) + h
    G = 2 * K[np.ix_(j, j)]
    V = G + np.diag((2 + 2 * h[j] + 0.5 * 2 * inner[j]) / plants + 0.8)
    model = HybridGBLUP(parents="any", variance=variance)
    model.fit(X, y, factors=f, covariates={"plants": plants})
    q = model.query("predict", X)
    mean, pev = dense(y, np.ones((27, 1)), V, G[:1], G[:1, :1], np.ones((1, 1)))
    close(q["mean"][0], mean)
    close(q["pev"][:1], pev)
    with pytest.raises(N4MError, match="variance of mother, its effect is the same"):
        HybridGBLUP(parents="any").fit(X, y, factors=f)


def test_plants_of_common_heterozygous_loci() -> None:
    """A locus at which all parents are heterozygous still segregates."""
    doses = np.array([[0.0, 1], [2, 1]])
    i, j = np.array([0, 1, 0, 1]), np.array([1, 0, 0, 1])
    names = np.array(["a", "b"])
    y = np.array([1.0, 2, 4, 3])
    f = {"mother": names[i], "father": names[j]}
    X = np.c_[doses[i], doses[j]]
    spec = {"pools": "shared", "parents": "any", "variance": [1.0, 0.5, 1.0]}
    terms, _ = feature_model(doses, doses[i], doses[j], "none")
    G = terms[0] @ terms[0].T + 0.5 * terms[1] @ terms[1].T
    plants = np.array([1.0, 2, 1, 3])
    V = G + np.eye(4)
    for k in range(4):
        u, v = (
            np.array([[d[0], g] for g in (0, 2)]) for d in (doses[i[k]], doses[j[k]])
        )
        a, b = np.indices((2, 2)).reshape(2, -1)
        for scale, z in zip(
            [1, 0.5], feature_model(doses, u[a], v[b], "none")[0], strict=True
        ):
            V[k, k] += scale * z.var(0).sum() / plants[k]
    model = HybridGBLUP(**spec).fit(X, y, factors=f, covariates={"plants": plants})
    mean, pev = dense(y, np.ones((4, 1)), V, G[:1], G[:1, :1], np.ones((1, 1)))
    q = model.query("predict", X[:1])
    close(q["mean"].ravel(), mean)
    close(q["pev"], pev)
    # The count can be a fixed effect at the same time.
    both = HybridGBLUP(fixed="1+plants", **spec).fit(
        X, y, factors=f, covariates={"plants": plants}
    )
    F = np.c_[np.ones(4), plants]
    mean, _ = dense(y, F, V, G, G, F)
    close(both.predict(X, covariates={"plants": plants}).ravel(), mean)


def test_missing_calls_stay_within_one_locus() -> None:
    """The variance of a missing heterozygous call is at most that of a known one."""
    doses = np.array([[1.0, np.nan], [0, 0], [0, 2]])
    i, j = np.repeat([0, 0, 1, 2], 3), np.repeat([1, 2, 2, 0], 3)
    names = np.array(list("abc"))
    y = np.random.default_rng(2).normal(size=12)
    f = {"mother": names[i], "father": names[j]}
    spec = {"pools": "shared", "parents": "any", "variance": [1.0, 1e-9, 1.0]}
    X = np.c_[doses[i], doses[j]]
    model = HybridGBLUP(**spec).fit(X, y, factors=f, covariates={"plants": np.ones(12)})
    p = np.nanmean(doses, axis=0) / 2
    d = 2 * p @ (1 - p)
    z = np.nan_to_num(doses - 2 * p)
    K = z @ z.T / d
    G = K[np.ix_(i, i)] + K[np.ix_(i, j)] + K[np.ix_(j, i)] + K[np.ix_(j, j)]
    h = np.array([2, 0, 0]) / d  # both loci complete
    V = G + np.diag(1 + h[i] + h[j])
    mean, _ = dense(y, np.ones((12, 1)), V, G[:1], G[:1, :1], np.ones((1, 1)))
    assert_allclose(model.predict(X[:1]).ravel(), mean, atol=1e-7)


def test_cross_designs_refused() -> None:
    doses = np.array([[0.0, 2, 0, 2], [2, 0, 0, 0], [0, 0, 2, 2]])
    i, j = np.array([0, 0, 1, 0, 0, 1]), np.array([1, 2, 2, 1, 2, 2])
    names = np.array(list("ABC"))
    f = {"mother": names[i], "father": names[j]}
    X, y = np.c_[doses[i], doses[j]], np.arange(6.0)
    fixed = {"variance": [1.0, 1.0, 1.0], "pools": "shared"}
    with pytest.raises(N4MError, match="pools="):
        HybridGBLUP().fit(X, y, factors=f)
    same = {"mother": names[i], "father": names[i]}
    with pytest.raises(N4MError, match="of general_reciprocal, its effect is the same"):
        HybridGBLUP(pools="shared", reciprocal="general").fit(
            np.c_[doses[i], doses[i]], y, factors=same
        )
    changed = X.copy()
    changed[2, 0] = 0
    with pytest.raises(N4MError, match="conflicting calls for B"):
        HybridGBLUP(**fixed).fit(changed, y, factors=f)
    X[X == 2] = 1
    with pytest.raises(N4MError, match="parents="):
        HybridGBLUP(**fixed).fit(X, y, factors=f)
    with pytest.raises(N4MError, match="plants"):
        HybridGBLUP(parents="any", **fixed).fit(
            X, y, factors=f, covariates={"plants": np.zeros(6)}
        )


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
