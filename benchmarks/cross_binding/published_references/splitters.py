# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published splitter references: Python astartes Kennard-Stone and R stats::kmeans (Lloyd) with injected centres."""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.published_references import runtime

KENNARD_STONE_ASTARTES = "Python astartes train_test_split(sampler='kennard_stone')"
KMEANS_R_LLOYD = "R stats::kmeans(algorithm = 'Lloyd')"

KENNARD_STONE_MAPPING = {
    "test_size": "train_size = n - ceil(n * test_size), test_size = ceil(n * test_size)",
    "n_train": "train_size = n_train",
    "metric": "Euclidean distance on the raw rows",
}
KMEANS_MAPPING = {
    "test_size": "k = n - ceil(n * test_size) centres",
    "seed": "starting centres = the observed rows chosen by the native seeded k-means++ draws (PCG64), injected as `centers`",
    "max_iter": "iter.max",
}
KMEANS_DRAWS = "shared-draws: R does not seed k-means++; its starting centres are the native draws' rows"


def native_split(role: str, x: np.ndarray, **options) -> tuple[np.ndarray, np.ndarray]:
    """The native splitter's (train, test) row indices of one X-only split."""
    from n4m import roles

    train, test = next(iter(getattr(roles, role)(**options).split(x)))
    return np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)


def training_count(rows: int, test_size: float) -> int:
    """Rows kept for training when only ``test_size`` is given (the native holds out ceil(test_size * n))."""
    return rows - int(np.ceil(rows * test_size))


def kennard_stone_astartes(
    x: np.ndarray, n_train: int
) -> tuple[np.ndarray, np.ndarray]:
    """astartes's Kennard-Stone: the training rows in selection order, then the remaining rows."""
    import warnings

    from astartes import train_test_split

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Requested train/test split"
        )  # counts are normalised to fractions
        *_, train, test = train_test_split(
            x,
            train_size=n_train,
            test_size=len(x) - n_train,
            sampler="kennard_stone",
            return_indices=True,
        )
    if len(train) != n_train:
        raise ValueError(
            f"astartes held out {len(x) - len(train)} rows where {len(x) - n_train} were requested"
        )
    return np.asarray(train, dtype=np.int64), np.asarray(test, dtype=np.int64)


def starting_rows(x: np.ndarray, count: int, seed: int) -> np.ndarray:
    """The rows the native seeded k-means++ draws pick as starting centres.

    First centre ``int(u0 * n)``; every other one is the row at the cumulative squared-distance position ``u * total``
    (``u`` from ``numpy.random.default_rng(seed).random(count)``, the native PCG64 stream).
    """
    from scipy.spatial.distance import cdist

    draws = np.random.default_rng(seed).random(count)
    choices = [int(draws[0] * len(x))]
    for draw in draws[1:]:
        squared = cdist(x, x[choices], metric="sqeuclidean").min(axis=1)
        choices.append(int(np.searchsorted(squared.cumsum(), draw * squared.sum())))
    if len(set(choices)) != count:
        raise ValueError("The shared starting centres repeat a row")
    return np.asarray(choices, dtype=np.int64)


def kmeans_lloyd_r(
    x: np.ndarray, *, n_train: int, seed: int, max_iter: int = 100
) -> tuple[np.ndarray, runtime.Run]:
    """R's Lloyd k-means from the native starting centres; returns the training rows (sorted) and the run."""
    centers = x[starting_rows(x, n_train, seed)]
    run = runtime.run_r(
        "splitters",
        "kmeans_lloyd",
        {"x": x, "centers": centers},
        {"max_iter": max_iter},
    )
    return run.outputs["train"].ravel().astype(np.int64), run
