"""Exploration references. Run UMAP in its own pinned, single-thread environment."""

from __future__ import annotations

import os
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

UMAP_ID = "preprocessing.feature_selection.umap"
DESCRIPTORS = "preprocessing.feature_selection.spectral_descriptors"
PAIRED = "diagnostics.paired_distances"
SPREAD = "diagnostics.repetition_spread"
PROFILES = {
    "python-umap-exact": UMAP_ID,
    "python-scipy-spectral-descriptors": DESCRIPTORS,
    "python-scipy-paired-distances": PAIRED,
    "python-scipy-repetition-spread": SPREAD,
}


def design(method: str, seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(64, 9))
    if method == UMAP_ID:
        return {"n_neighbors": 11, "n_epochs": 50, "seed": seed}, {"X": x}
    if method == DESCRIPTORS:
        return {}, {"X": x, "axis": np.cumsum(rng.uniform(0.25, 1.5, x.shape[1]))}
    if method == SPREAD:
        return {"center": "first" if seed == 375 else "mean"}, {
            "X": x,
            "groups": np.arange(len(x)) // 4,
        }
    return {"metric": "manhattan" if seed == 375 else "mahalanobis"}, {
        "X": x,
        "y": rng.normal(size=x.shape),
    }


def descriptors(x: np.ndarray, axis: np.ndarray) -> np.ndarray:
    from scipy.integrate import trapezoid
    from scipy.signal import find_peaks
    from scipy.stats import linregress

    rows = []
    threshold = np.abs(x).max()
    for y in x:
        line = linregress(axis, y)
        peaks, props = find_peaks(y, prominence=0)
        dif = np.diff(y, n=2)
        sigma = np.median(abs(dif - np.median(dif))) * 1.4826 / np.sqrt(6)
        rows.append(
            [
                y.min(),
                y.max(),
                np.ptp(y),
                y.mean(),
                y.std(),
                np.linalg.norm(y),
                np.sqrt(np.mean(y**2)),
                trapezoid(y, axis),
                trapezoid(abs(y), axis),
                line.slope,
                line.intercept,
                len(peaks),
                props["prominences"].max(initial=0),
                sigma,
                abs(y).mean() / sigma,
                abs(np.diff(y)).mean(),
                np.isnan(y).sum(),
                np.isinf(y).sum(),
                (y == 0).sum(),
                (abs(y) >= threshold).sum(),
            ]
        )
    return np.array(rows)


def summaries(
    x: np.ndarray,
    y: np.ndarray,
    metric: str = "euclidean",
    groups: np.ndarray | None = None,
    center: str = "mean",
) -> dict:
    from scipy.spatial.distance import cdist

    kwargs = {}
    if metric == "mahalanobis":
        from sklearn.covariance import LedoitWolf

        kwargs["VI"] = LedoitWolf().fit(np.vstack([x, y])).precision_
    if groups is not None:
        ids, codes = np.unique(groups, return_inverse=True)
        samples = [x[groups == i] for i in ids]
        y = np.array([v[0] if center == "first" else v.mean(0) for v in samples])[codes]
    # One paired distance per row. Computing the n by n matrix would change the work.
    d = np.array(
        [
            cdist(
                a[None, :],
                b[None, :],
                "cityblock" if metric == "manhattan" else metric,
                **kwargs,
            )[0, 0]
            for a, b in zip(x, y, strict=True)
        ]
    )
    result = {
        "distances": d[:, None],
        "mean": d.mean(),
        "std": d.std(),
        "quantiles": np.quantile(d, [0.25, 0.5, 0.75])[:, None],
        "missing_count": 0,
    }
    if groups is not None:
        result.update(
            group_ids=ids,
            sample_count=np.bincount(codes),
            sample_valid_count=np.bincount(codes),
            singleton_count=0,
        )
        for key, fn in [("mean", np.mean), ("std", np.std), ("max", np.max)]:
            result["sample_" + key] = np.array([fn(d[groups == i]) for i in ids])[
                :, None
            ]
    return result


def umap_python() -> Path:
    from benchmarks.cross_binding.published_references.runtime import qualification_root

    return qualification_root() / "umap-learn/bin/python"


def isolated(**inputs: np.ndarray) -> dict:
    with tempfile.TemporaryDirectory() as work:
        np.savez(Path(work) / "input.npz", **inputs)
        subprocess.run(
            [str(umap_python()), str(Path(__file__).resolve())],
            check=True,
            cwd=work,
            env={
                **os.environ,
                "NUMBA_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
        )
        with np.load(Path(work) / "output.npz") as result:
            return dict(result)


def native(model, method: str, inputs: dict) -> dict:
    if method == UMAP_ID:
        result = model.fit(**inputs).fit_result_
        return {
            "neighbors": result["neighbors"].astype(int),
            "neighbor_distances": result["neighbor_distances"],
        }
    if method == DESCRIPTORS:
        return {"descriptors": model.fit(**inputs).transform(inputs["X"])}
    result = model.run(**inputs)
    result.pop("shrinkage", None)
    return result


def stock(method: str, params: dict, inputs: dict) -> dict:
    x = inputs["X"]
    if method == UMAP_ID:
        return isolated(x=x, k=params["n_neighbors"])
    if method == DESCRIPTORS:
        return {"descriptors": descriptors(x, inputs["axis"])}
    return summaries(x, inputs.get("y", x), groups=inputs.get("groups"), **params)


def exact(x: np.ndarray, k: int, metric: str) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial.distance import cdist
    from umap.utils import fast_knn_indices

    dist = cdist(x, x, metric)
    # Eliminate cancellation in SciPy self-distances before finding the first positive radius.
    np.fill_diagonal(dist, 0.0)
    indices = fast_knn_indices(dist, k)
    return indices, np.take_along_axis(dist, indices, axis=1)


def embedding(x: np.ndarray, seed: int, epochs: int = 500) -> np.ndarray:
    from umap import UMAP

    if version("umap-learn") != "0.6.1":
        raise RuntimeError("expected umap-learn 0.6.1")
    # Force exact neighbours at every size, including above the package's NNDescent cutoff.
    indices, dist = exact(x, 15, "euclidean")
    return UMAP(
        random_state=seed,
        n_jobs=1,
        n_epochs=epochs,
        init="spectral",
        compatibility_layout=True,
        precomputed_knn=(indices, dist.astype(np.float32), None),
        force_approximation_algorithm=True,
    ).fit_transform(x)


def equation_layout(data: dict) -> np.ndarray:
    """Check the sensitive three-epoch trajectory in binary64 with stock random draws."""
    from umap.utils import tau_rand_int

    z = data["initial"].copy()
    a, b = float(data["a"]), float(data["b"])
    periods = 1 / data["weights"].ravel()
    streams = (
        z[:, 0, None].copy().view(np.int64) + data["rng_state"].astype(np.int64).ravel()
    )
    positive = periods.copy()
    negative = periods / 5

    def step(i: int, j: int, alpha: float, attract: bool) -> None:
        v = z[i] - z[j]
        r2 = float(v @ v)
        if r2 == 0:
            return
        q = 1 / (1 + a * r2**b)
        force = 2 * b * ((q - 1) / r2 if attract else q / (r2 + 0.001))
        update = alpha * np.clip(force * v, -4.0, 4.0)
        z[i] += update
        if attract:
            z[j] -= update

    for epoch in range(1, 3):
        alpha = 1 - (epoch - 1) / 3
        for edge in np.flatnonzero(positive <= epoch):
            i, j = int(data["head"].ravel()[edge]), int(data["tail"].ravel()[edge])
            step(i, j, alpha, True)
            positive[edge] += periods[edge]
            dt = periods[edge] / 5
            count = int((epoch - negative[edge]) / dt)
            for _ in range(count):
                step(i, tau_rand_int(streams[i]) % len(z), alpha, False)
            negative[edge] += count * dt
    return z


def stages(data: dict) -> dict:
    from umap.layouts import optimize_layout_euclidean
    from umap.spectral import spectral_layout
    from umap.umap_ import find_ab_params, fuzzy_simplicial_set

    assert version("umap-learn") == "0.6.1"
    x = data["x"]
    k = int(data["k"])
    indices, dist = exact(x, k, "euclidean")
    result = {"neighbors": indices, "neighbor_distances": dist}
    if "initial" not in data:
        return result
    for metric in ("euclidean", "cityblock", "cosine", "correlation"):
        indices, dist = exact(x, k, metric)
        graph, sigma, rho = fuzzy_simplicial_set(
            x,
            k,
            np.random.RandomState(42),
            metric,
            knn_indices=indices,
            knn_dists=dist.astype(np.float32),
            compatibility_layout=True,
        )
        result[metric + "_neighbors"] = indices
        result[metric + "_rho"] = rho
        result[metric + "_sigma"] = sigma
        result[metric + "_graph"] = graph.toarray()
        if metric == "euclidean":
            start = spectral_layout(x, graph, 2, np.random.RandomState(42), tol=1e-10)
            result["initial"] = 10 * (start - start.min(0)) / np.ptp(start, axis=0)
    result["curves"] = np.array([find_ab_params(s, m) for s, m in data["settings"]])

    # Isolate SGD. Match edge order, sampling periods, initial positions and stream keys.
    def controlled(graph: dict, initial: np.ndarray, epochs: int) -> np.ndarray:
        start = initial.astype(np.float32)
        return optimize_layout_euclidean(
            start,
            start,
            graph["head"].ravel().astype(np.int32),
            graph["tail"].ravel().astype(np.int32),
            epochs,
            len(start),
            1 / graph["weights"].ravel(),
            float(graph["a"]),
            float(graph["b"]),
            graph["rng_state"].astype(np.int64),
            move_other=True,
            optimizer="compatibility",
        )

    small = {key[6:]: value for key, value in data.items() if key.startswith("small_")}
    result["small"] = controlled(small, small["initial"], 3)
    for init in ("spectral", "random", "pca"):
        for epochs in (2, 3):
            result[f"{init}_{epochs}"] = controlled(data, data[init], epochs)
        result[f"{init}_double"] = equation_layout({**data, "initial": data[init]})
    result["layouts"] = np.array([embedding(x, i) for i in range(20)])
    return result


if __name__ == "__main__":
    with np.load("input.npz") as source:
        np.savez("output.npz", **stages(dict(source)))
