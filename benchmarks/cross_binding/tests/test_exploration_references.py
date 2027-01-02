"""Live BSD reference stages and distributional checks for UMAP."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import pdist, squareform
from scipy.stats import wasserstein_distance
from sklearn.manifold import trustworthiness

from benchmarks.cross_binding import exploration_references as ref


@pytest.mark.skipif(
    not ref.umap_python().exists(),
    reason="requires umap-learn 0.6.1 qualification environment",
)
def test_umap() -> None:
    from n4m.roles import UMAP

    rng = np.random.default_rng(375)
    t = rng.uniform(-2, 2, size=(80, 2))
    x = np.column_stack([t, np.sin(t), t[:, 0] * t[:, 1]]) + rng.normal(0, 0.1, (80, 5))
    epochs = 3
    r = UMAP(n_epochs=epochs).fit(x).fit_result_
    settings = [(1, 0.1), (1, 0), (2, 0.8), (0.5, 0.4)]
    starts = {
        init: UMAP(init=init, n_epochs=3).fit(x).fit_result_["initial"]
        for init in ("spectral", "random", "pca")
    }
    small = UMAP(n_epochs=epochs).fit(x[:24]).fit_result_
    expected = ref.isolated(
        x=x,
        k=15,
        settings=settings,
        **starts,
        **r,
        **{"small_" + name: value for name, value in small.items()},
    )
    print("short spectral 24", abs(small["embedding"] - expected["small"]).max())
    assert_allclose(small["embedding"], expected["small"], atol=0.001, rtol=0)
    for metric, stock in [
        ("euclidean", "euclidean"),
        ("manhattan", "cityblock"),
        ("cosine", "cosine"),
        ("correlation", "correlation"),
    ]:
        u = UMAP(n_epochs=epochs, metric=metric).fit(x).fit_result_
        assert_array_equal(u["neighbors"], expected[stock + "_neighbors"])
        graph = np.zeros((len(x), len(x)))
        graph[u["head"].astype(int), u["tail"].astype(int)] = u["weights"]
        for key, actual, limit in [
            ("rho", u["rho"].ravel(), 5e-7),
            ("sigma", u["sigma"].ravel(), 2e-5),
            ("graph", graph, 3e-5),
        ]:
            delta = np.max(abs(actual - expected[stock + "_" + key]))
            print(metric, key, delta)
            assert delta < limit
    a, b = expected["curves"][0]
    for (s, m), curve in zip(settings, expected["curves"], strict=True):
        fit = UMAP(n_epochs=2, min_dist=m, spread=s).fit(x).fit_result_
        values = np.array([fit["a"], fit["b"]])
        print("curve", s, m, values - curve)
        assert_allclose(values, curve, rtol=3e-5, atol=0)
    dif = r["initial"] - expected["initial"]
    errors = np.minimum(
        abs(dif).max(0), abs(r["initial"] + expected["initial"] - 10).max(0)
    )
    print("spectral", errors)
    assert errors.max() < 0.002
    for init in starts:
        for budget in (2, 3):
            actual = UMAP(n_epochs=budget, init=init).fit_transform(x)
            diff = abs(actual - expected[f"{init}_{budget}"])
            print(
                "SGD",
                init,
                budget,
                "absolute max",
                diff.max(),
                "median",
                np.median(diff),
            )
            # The spectral run amplifies binary32 roundoff in the second update
            # pass. Retain the direct measurement and check the same trajectory
            # against the equations in double precision with package RNG draws.
            if budget == 3:
                equations = expected[f"{init}_double"]
                print("double equation error", abs(actual - equations).max())
                assert_allclose(actual, equations, atol=1e-6, rtol=0)
            if budget == 2 or init != "spectral":
                assert_allclose(
                    actual, expected[f"{init}_{budget}"], atol=0.001, rtol=0
                )
    g = squareform(expected["euclidean_graph"], checks=False)

    def quality(y: np.ndarray) -> tuple[float, float]:
        q = np.clip(1 / (1 + a * pdist(y) ** (2 * b)), 1e-15, 1 - 1e-15)
        return trustworthiness(x, y, n_neighbors=5), -np.mean(
            g * np.log(q) + (1 - g) * np.log1p(-q)
        )

    actual = np.array([quality(UMAP(seed=i).fit_transform(x)) for i in range(20)])
    reference = np.array([quality(y) for y in expected["layouts"]])
    for j in range(2):
        w = wasserstein_distance(actual[:, j], reference[:, j])
        print(
            "trustworthiness" if j == 0 else "cross entropy",
            actual[:, j].mean(),
            actual[:, j].std(),
            reference[:, j].mean(),
            reference[:, j].std(),
            "W1",
            w,
        )
        assert w < (0.025 if j == 0 else 0.1 * reference[:, j].mean())


@pytest.mark.parametrize("method", [ref.PAIRED, ref.SPREAD, ref.DESCRIPTORS])
@pytest.mark.parametrize("seed", [375, 376])
def test_exploration_campaign(method: str, seed: int) -> None:
    from n4m.roles import method_class

    params, inputs = ref.design(method, seed)
    observed = ref.native(method_class(method)(**params), method, inputs)
    expected = ref.stock(method, params, inputs)
    assert observed.keys() == expected.keys()
    for name, value in expected.items():
        assert_allclose(observed[name], value, atol=1e-12, rtol=0, err_msg=name)
