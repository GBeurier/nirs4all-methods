# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent calibration split profiles through the public model selection API."""

import io
import shutil
import subprocess

import numpy as np
import pytest
from n4m import roles
from scipy.spatial.distance import cdist
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import KBinsDiscretizer


@pytest.mark.parametrize("shape", [(40, 8), (20, 20), (9, 60)])
@pytest.mark.parametrize("distribution", ["normal", "student", "reflectance"])
def test_kennard_stone_against_prospectr(shape, distribution):
    rscript = shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript is required for the live prospectr comparison")
    rng = np.random.default_rng(413)
    n, p = shape
    if distribution == "normal":
        x = rng.normal(size=shape)
    elif distribution == "student":
        x = 0.01 * rng.standard_t(3, size=shape) + 500
    else:
        wavelength = np.linspace(0.0, 1.0, p)
        bands = np.exp(-((wavelength - np.array([[0.3], [0.7]])) / 0.15) ** 2)
        x = 0.6 - rng.uniform(0.01, 0.2, size=(n, 2)) @ bands
        x += rng.normal(0.0, 0.002, size=shape)
    stream = io.StringIO()
    np.savetxt(stream, x, delimiter=",")
    r_code = """
    if (!requireNamespace('prospectr', quietly = TRUE)) quit(status=2L)
    x <- as.matrix(read.csv(file('stdin'), header=FALSE))
    cat(paste(getRversion(), packageVersion('prospectr')), '\\n', sep='')
    for (count in c(3, nrow(x) - 2L)) {
      split <- prospectr::kenStone(x, k=count, metric='euclid', .center=FALSE, .scale=FALSE)
      cat(paste(split$model - 1L, collapse=' '), '\\n', sep='')
      cat(paste(split$test - 1L, collapse=' '), '\\n', sep='')
    }
    """
    comparison = subprocess.run([rscript, "--vanilla", "-e", r_code], input=stream.getvalue(),
                                text=True, capture_output=True, timeout=30, check=False)
    if comparison.returncode == 2:
        pytest.skip("Install the pinned prospectr package for live comparison")
    comparison.check_returncode()
    version, *results = comparison.stdout.splitlines()
    assert version == "4.3.3 0.2.8"
    for count, train_row, test_row in zip((3, n - 2), results[::2], results[1::2], strict=True):
        train, test = next(roles.KennardStone(n_train=count).split(x))
        expected_train = np.fromstring(train_row, sep=" ", dtype=np.int64)
        expected_test = np.fromstring(test_row, sep=" ", dtype=np.int64)
        # R lists the initial pair in descending order; Methods uses ascending order.
        expected_train[:2] = np.sort(expected_train[:2])
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)


def _distance_inputs(n, p):
    rng = np.random.default_rng(413)
    x = rng.standard_t(4, size=(n, p)) * np.geomspace(0.01, 100, p) + 35.0
    y = np.column_stack((x[:, 2] + rng.normal(size=n), rng.normal(size=n)))
    return x, y


def _combined_distance(x, y, metric):
    d = cdist(x, x)
    d /= d.max()
    if metric == "hamming":
        d += cdist(y, y, metric="hamming") > 0.0
    elif metric != "x_only":
        dy = cdist(y, y)
        d += dy / dy.max()
    return d


@pytest.mark.parametrize("shape", [(52, 8), (24, 24), (13, 48)])
@pytest.mark.parametrize("fraction", [0.2, 0.4])
def test_spxy_matches_scipy_distances_and_farthest_sequence(shape, fraction):
    x, y = _distance_inputs(*shape)
    distances = _combined_distance(x, y, "euclidean")
    n = len(x)
    pair = list(np.unravel_index(distances.argmax(), distances.shape))
    remaining = set(range(n)) - set(pair)
    target_count = n - int(np.ceil(n * fraction))
    while len(pair) < target_count:
        index = max(remaining, key=lambda row: distances[row, pair].min())
        pair.append(index)
        remaining.remove(index)
    train, test = next(roles.SPXY(test_size=fraction).split(x, y))
    np.testing.assert_array_equal(train, pair)
    np.testing.assert_array_equal(test, sorted(remaining))


def _round_robin_maximin(distance, n_splits):
    seeds = np.argsort(distance.mean(axis=1), kind="stable")[-n_splits:].tolist()
    folds = [[seed] for seed in seeds]
    remaining = set(range(len(distance))) - set(seeds)
    while remaining:
        for fold in folds:
            if not remaining:
                break
            sample = max(remaining, key=lambda row: distance[row, fold].min())
            remaining.remove(sample)
            fold.append(sample)
    return folds


@pytest.mark.parametrize("shape", [(48, 9), (24, 24), (15, 42)])
@pytest.mark.parametrize("metric", ["x_only", "euclidean", "hamming"])
def test_spxy_fold_matches_independent_distance_assignment(shape, metric):
    x, y = _distance_inputs(*shape)
    if metric == "hamming":
        y = (y >= np.median(y, axis=0)).astype(np.float64)
    expected = _round_robin_maximin(_combined_distance(x, y, metric), 3)
    for (train, test), reference in zip(roles.SPXYFold(n_splits=3, y_metric=metric).split(x, y), expected, strict=True):
        np.testing.assert_array_equal(np.sort(test), np.sort(reference))
        np.testing.assert_array_equal(train, np.setdiff1d(np.arange(len(x)), reference))


@pytest.mark.parametrize("shape", [(52, 9), (24, 24), (15, 42)])
@pytest.mark.parametrize("aggregation", ["mean", "median"])
def test_spxy_group_fold_matches_independent_group_representatives(shape, aggregation):
    x, y = _distance_inputs(*shape)
    rng = np.random.default_rng(815)
    groups = rng.permutation(np.arange(len(x)) % 8) * 4 - 15
    order = np.array(list(dict.fromkeys(groups)))
    statistic = np.mean if aggregation == "mean" else np.median
    x_rep = np.stack([statistic(x[groups == g], axis=0) for g in order])
    y_rep = np.stack([statistic(y[groups == g], axis=0) for g in order])
    expected = _round_robin_maximin(_combined_distance(x_rep, y_rep, "euclidean"), 3)
    result = roles.SPXYGroupFold(n_splits=3, y_metric="euclidean", aggregation=aggregation)
    for (train, test), reference in zip(result.split(x, y, groups), expected, strict=True):
        membership = np.isin(groups, order[reference])
        np.testing.assert_array_equal(np.sort(train), np.flatnonzero(~membership))
        np.testing.assert_array_equal(np.sort(test), np.flatnonzero(membership))


@pytest.mark.parametrize("seed", [0, 17])
@pytest.mark.parametrize("n", [17, 40, 59])
def test_systematic_circular_uses_pcg64_offset_and_even_spacing(seed, n):
    y = np.random.default_rng(227).permutation(np.arange(n) // 2).reshape(-1, 1)
    x = np.zeros((n, 1))
    fraction = 0.3
    train_count = n - int(np.ceil(n * fraction))
    offset = int(np.random.default_rng(seed).random() * n)
    order = np.roll(np.argsort(y[:, 0], kind="stable"), offset)
    positions = np.rint(np.arange(train_count) * (n / train_count)).astype(np.int64)
    train, test = next(roles.SystematicCircular(test_size=fraction, seed=seed).split(x, y))
    np.testing.assert_array_equal(train, order[positions])
    np.testing.assert_array_equal(test, np.delete(order, positions))


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("seed", [0, 73])
@pytest.mark.parametrize("n", [20, 33, 72])
def test_kbins_matches_sklearn_stratification(strategy, seed, n):
    generator = np.random.default_rng(227)
    y = (500 + generator.permutation(np.linspace(0.0, 1.0, n)) ** 1.4).reshape(-1, 1)
    x = np.zeros_like(y)
    binned = KBinsDiscretizer(n_bins=3, encode="ordinal", strategy=strategy, subsample=None)
    bins = binned.fit_transform(y).ravel()
    settings = {"test_size": 0.25, "n_bins": 3, "strategy": strategy, "seed": seed}
    expected = next(StratifiedShuffleSplit(n_splits=1, test_size=settings["test_size"], random_state=seed).split(x, bins))
    actual = next(roles.KBinsStratified(**settings).split(x, y))
    for indices, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(indices, reference)
