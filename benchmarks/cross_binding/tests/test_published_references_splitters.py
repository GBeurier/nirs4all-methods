"""The native Kennard-Stone and K-means splitters against astartes and R stats::kmeans (Lloyd)."""

from itertools import product

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import runtime, splitters

pytest.importorskip("n4m")


@pytest.mark.parametrize(
    ("rows", "features", "test_size"),
    [(40, 8, 0.25), (100, 50, 0.3), (24, 24, 0.25), (20, 220, 0.2)],
)
def test_kennard_stone_matches_astartes(rows, features, test_size):
    pytest.importorskip("astartes")
    x = np.random.default_rng(11 + rows).normal(size=(rows, features))
    train, test = splitters.native_split("KennardStone", x, test_size=test_size)
    expected_train, expected_test = splitters.kennard_stone_astartes(
        x, splitters.training_count(rows, test_size)
    )
    np.testing.assert_array_equal(train, expected_train)
    np.testing.assert_array_equal(np.sort(test), np.sort(expected_test))


@pytest.mark.skipif(not runtime.r_package_available("jsonlite"), reason="R is absent")
@pytest.mark.parametrize(
    ("shape", "seed"), list(product([(53, 8, 3), (28, 28, 5), (21, 53, 2)], (1, 17)))
)
def test_kmeans_matches_r_lloyd_on_clustered_rows(shape, seed):
    rows, features, clusters = shape
    rng = np.random.default_rng(374)
    centers = rng.normal(scale=30, size=(clusters, features))
    x = (
        centers[rng.permutation(np.arange(rows) % clusters)]
        + rng.standard_t(4, size=(rows, features)) * 0.2
    )
    test_size = (rows - clusters - 0.25) / rows
    train, _ = splitters.native_split(
        "KMeans", x, test_size=test_size, seed=seed, max_iter=100
    )
    reference, _ = splitters.kmeans_lloyd_r(x, n_train=clusters, seed=seed)
    np.testing.assert_array_equal(np.sort(train), reference)


@pytest.mark.skipif(not runtime.r_package_available("jsonlite"), reason="R is absent")
@pytest.mark.parametrize(
    ("rows", "features", "clusters", "seed"),
    [(100, 10, 5, 0), (100, 10, 8, 3), (60, 20, 6, 9), (200, 6, 12, 4), (40, 8, 20, 2)],
)
def test_kmeans_matches_r_lloyd_on_unstructured_rows(rows, features, clusters, seed):
    x = np.random.default_rng(5 + rows).normal(size=(rows, features))
    test_size = (rows - clusters - 0.25) / rows
    train, _ = splitters.native_split(
        "KMeans", x, test_size=test_size, seed=seed, max_iter=100
    )
    reference, _ = splitters.kmeans_lloyd_r(x, n_train=clusters, seed=seed)
    np.testing.assert_array_equal(np.sort(train), reference)
