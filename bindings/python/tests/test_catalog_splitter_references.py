# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent calibration split profiles through the public model selection API."""

import io
import json
import math
import shutil
import subprocess
from importlib.metadata import version as package_version

import numpy as np
import pytest
from _reference_measurements import kbins_reference
from n4m import roles
from n4m._errors import N4MError
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedShuffleSplit


@pytest.fixture
def check_split(request, record_property):
    def compare(
        shape,
        train,
        test,
        expected_train,
        expected_test,
        reference,
        *,
        seed=None,
        label=None,
        packages=(),
        r_versions=None,
    ):
        metrics = []
        for name, actual, expected in (
            ("training", train, expected_train),
            ("test", test, expected_test),
        ):
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape, name
            metrics.append(
                {
                    "name": f"{name} index mismatches",
                    "value": int(np.count_nonzero(actual != expected)),
                    "tolerance": 0,
                }
            )
        versions = ", ".join(
            [
                f"NumPy {np.__version__}",
                *(f"{pkg} {package_version(pkg)}" for pkg in packages),
            ]
        )
        case_name = request.node.name.removeprefix("test_")
        case = {
            "label": f"{case_name} / {label}" if label else case_name,
            "shape": list(shape),
            "reference": {
                "name": reference,
                "language": "R" if r_versions else "Python",
                "version": r_versions or versions,
            },
            "metrics": metrics,
        }
        if seed is not None:
            case["seed"] = seed
        record_property("n4m_case", json.dumps(case, allow_nan=False))
        np.testing.assert_array_equal(train, expected_train)
        np.testing.assert_array_equal(test, expected_test)

    return compare


@pytest.mark.parametrize("shape", [(40, 8), (20, 20), (9, 60)])
@pytest.mark.parametrize("distribution", ["normal", "student", "reflectance"])
def test_kennard_stone_against_prospectr(shape, distribution, check_split, tmp_path):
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
        bands = np.exp(-(((wavelength - np.array([[0.3], [0.7]])) / 0.15) ** 2))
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
    script = tmp_path / "reference.R"
    script.write_text(r_code, encoding="utf-8")
    comparison = subprocess.run(
        [rscript, "--vanilla", str(script)],
        input=stream.getvalue(),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if comparison.returncode == 2:
        pytest.skip("Install the pinned prospectr package for live comparison")
    comparison.check_returncode()
    version, *results = comparison.stdout.splitlines()
    assert version == "4.3.3 0.2.8"
    for count, train_row, test_row in zip(
        (3, n - 2), results[::2], results[1::2], strict=True
    ):
        train, test = next(roles.KennardStone(n_train=count).split(x))
        expected_train = np.fromstring(train_row, sep=" ", dtype=np.int64)
        expected_test = np.fromstring(test_row, sep=" ", dtype=np.int64)
        # R lists the initial pair in descending order; Methods uses ascending order.
        expected_train[:2] = np.sort(expected_train[:2])
        r, prospectr = version.split()
        check_split(
            shape,
            train,
            test,
            expected_train,
            expected_test,
            "prospectr::kenStone with canonicalized initial pair",
            r_versions=f"R {r}, prospectr {prospectr}",
            seed=413,
            label=f"{count} calibration rows",
        )


def _distance_inputs(n, p):
    rng = np.random.default_rng(413)
    x = rng.standard_t(4, size=(n, p)) * np.geomspace(0.01, 100, p) + 35.0
    y = np.column_stack((x[:, 2] + rng.normal(size=n), rng.normal(size=n)))
    return x, y


@pytest.mark.parametrize("shape", [(48, 8), (25, 25), (13, 46)])
@pytest.mark.parametrize("ratio", [0.25, 0.5])
@pytest.mark.parametrize("seed", [0, 1])
def test_twinning_against_r_with_shared_start(shape, ratio, seed, check_split, tmp_path):
    # twinning::twin takes an integer reciprocal r and selects ceil(n / r)
    # rows; these ratios give the same count as ceil(ratio * n).
    rscript = shutil.which("Rscript")
    if not rscript:
        pytest.skip("Rscript is required for the live twinning comparison")
    rows, cols = shape
    rng = np.random.default_rng(413 * rows + cols)
    if cols < rows:
        x = rng.normal(size=shape)
    elif cols == rows:
        x = 35 + 0.01 * rng.standard_t(4, size=shape)
    else:
        wavelengths = np.linspace(0, 1, cols)
        x = 0.5 - rng.uniform(0.01, 0.15, size=(rows, 1)) * np.exp(
            -(((wavelengths - 0.25) / 0.1) ** 2)
        )
        x += rng.normal(0, 0.002, size=shape)
    start = int(np.random.default_rng(seed).random() * rows)
    stream = io.StringIO()
    np.savetxt(stream, x, delimiter=",")
    r_code = """
    if (!requireNamespace('twinning', quietly=TRUE)) quit(status=2L)
    args <- as.integer(commandArgs(TRUE))
    x <- as.matrix(read.csv(file('stdin'), header=FALSE))
    cat(paste(getRversion(), packageVersion('twinning')), '\\n', sep='')
    cat(twinning::twin(x, r=args[1], u1=args[2]) - 1L, sep=' ')
    """
    script = tmp_path / "reference.R"
    script.write_text(r_code, encoding="utf-8")
    result = subprocess.run(
        [rscript, "--vanilla", str(script), str(round(1.0 / ratio)), str(start + 1)],
        input=stream.getvalue(),
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode == 2:
        pytest.skip("Install the pinned twinning package for live comparison")
    result.check_returncode()
    version, selected = result.stdout.splitlines()
    assert version == "4.3.3 1.1"
    expected = np.fromstring(selected, sep=" ", dtype=np.int64)
    train, test = next(roles.SPlitSplitter(test_size=ratio, seed=seed).split(x))
    r, twinning = version.split()
    check_split(
        shape,
        train,
        test,
        np.setdiff1d(np.arange(rows), expected),
        expected,
        "twinning::twin with shared starting row",
        r_versions=f"R {r}, twinning {twinning}",
        seed=seed,
        label=f"Starting row {start}, data seed {413 * rows + cols}",
    )


@pytest.mark.parametrize("rows", [13, 25, 48, 186, 525])
@pytest.mark.parametrize(
    "ratio", [0.2, 0.25, 0.3, 1 / 3, 0.34, 0.4, 0.45, 0.49, 0.5, 1 / 93, 1 / 75]
)
def test_twinning_test_size_matches_scikit_learn(rows, ratio):
    """The test set holds ceil(test_size * n) rows, as train_test_split."""
    from sklearn.model_selection import train_test_split

    n_test = math.ceil(ratio * rows)
    x = np.column_stack(
        (np.sin(0.37 * np.arange(rows)), np.cos(1.13 * np.arange(rows)))
    )
    if n_test < 2 or n_test > (rows + 1) // 2:
        with pytest.raises(N4MError):
            next(roles.SPlitSplitter(test_size=ratio, seed=0).split(x))
        return
    _, expected = train_test_split(np.arange(rows), test_size=ratio, random_state=0)
    train, test = next(roles.SPlitSplitter(test_size=ratio, seed=0).split(x))
    assert len(test) == len(expected) == n_test
    assert sorted(np.concatenate((train, test)).tolist()) == list(range(rows))


def test_twinning_refuses_unrepresentable_reciprocal():
    with pytest.raises(N4MError):
        next(
            roles.SPlitSplitter(test_size=1e-310).split(np.arange(12.0).reshape(-1, 1))
        )


@pytest.mark.parametrize("params", [(53, 8, 3), (28, 28, 5), (21, 53, 2)])
@pytest.mark.parametrize("seed", [1, 17])
def test_kmeans_representatives_with_shared_initial_centroids(
    params, seed, check_split
):
    rows, cols, count = params
    rng = np.random.default_rng(374)
    centers = rng.normal(scale=30, size=(count, cols))
    x = (
        centers[rng.permutation(np.arange(rows) % count)]
        + rng.standard_t(4, size=(rows, cols)) * 0.2
    )
    draws = np.random.default_rng(seed).random(count)
    choices = [int(draws[0] * rows)]
    for draw in draws[1:]:
        squared = cdist(x, x[choices], metric="sqeuclidean").min(axis=1)
        choices.append(np.searchsorted(squared.cumsum(), draw * squared.sum()))
    assert len(np.unique(choices)) == count
    estimator = KMeans(
        n_clusters=count,
        init=x[choices],
        n_init=1,
        algorithm="lloyd",
        tol=0.0,
        max_iter=100,
    )
    estimator.fit(x)
    expected = np.unique(
        cdist(estimator.cluster_centers_, x, metric="sqeuclidean").argmin(axis=1)
    )
    train, test = next(
        roles.KMeans(test_size=(rows - count - 0.25) / rows, seed=seed).split(x)
    )
    check_split(
        x.shape,
        train,
        test,
        expected,
        np.setdiff1d(np.arange(rows), expected),
        "sklearn.cluster.KMeans Lloyd with shared starting centroids",
        packages=("scipy", "scikit-learn"),
        seed=seed,
        label="Data seed 374",
    )


@pytest.mark.parametrize("n_splits", [2, 4])
@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_binned_group_folds_match_independent_group_allocation(
    n_splits, strategy, shuffle, check_split
):
    n_bins, seed = 3, 43
    rng = np.random.default_rng(seed)
    groups = rng.permutation(np.arange(210) % 70) * 7 - 111
    y = rng.permutation(np.arange(groups.size) // 2).astype(float)
    if strategy == "uniform":
        bins = np.searchsorted(
            np.linspace(y.min(), y.max(), n_bins + 1)[1:-1], y, side="right"
        )
    else:
        ranks = np.argsort(np.argsort(y, kind="stable"))
        bins = ranks * n_bins // len(y)
    first = {}
    for group, bin_id in zip(groups, bins, strict=True):
        first.setdefault(group, bin_id)
    ordered_groups = []
    draws = np.random.default_rng(seed)
    for bin_id in range(n_bins):
        members = [group for group, stratum in first.items() if stratum == bin_id]
        if shuffle:
            for i in range(len(members) - 1, 0, -1):
                j = int(draws.random() * (i + 1))
                members[i], members[j] = members[j], members[i]
        ordered_groups.extend(members)
    assignment = {group: pos % n_splits for pos, group in enumerate(ordered_groups)}
    expected = np.array([assignment[group] for group in groups])
    splitter = roles.BinnedStratifiedGroupKFold(
        n_bins=n_bins, n_splits=n_splits, strategy=strategy, shuffle=shuffle, seed=seed
    )
    for i, (train, test) in enumerate(
        splitter.split(np.zeros((len(y), 1)), y.reshape(-1, 1), groups)
    ):
        check_split(
            (len(y), 1),
            train,
            test,
            np.flatnonzero(expected != i),
            np.flatnonzero(expected == i),
            "NumPy seeded group allocation",
            seed=seed,
            label=f"Fold {i + 1}",
        )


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
def test_spxy_matches_scipy_distances_and_farthest_sequence(
    shape, fraction, check_split
):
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
    check_split(
        shape,
        train,
        test,
        pair,
        sorted(remaining),
        "SciPy Euclidean distance with independent greedy maximin allocation",
        packages=("scipy",),
        seed=413,
    )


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
def test_spxy_fold_matches_independent_distance_assignment(shape, metric, check_split):
    x, y = _distance_inputs(*shape)
    if metric == "hamming":
        y = (y >= np.median(y, axis=0)).astype(np.float64)
    expected = _round_robin_maximin(_combined_distance(x, y, metric), 3)
    actual = roles.SPXYFold(n_splits=3, y_metric=metric).split(x, y)
    for i, ((train, test), reference) in enumerate(zip(actual, expected, strict=True)):
        check_split(
            shape,
            train,
            np.sort(test),
            np.setdiff1d(np.arange(len(x)), reference),
            np.sort(reference),
            "SciPy distances with independent round-robin maximin folds",
            packages=("scipy",),
            seed=413,
            label=f"Fold {i + 1}",
        )


@pytest.mark.parametrize("shape", [(52, 9), (24, 24), (15, 42)])
@pytest.mark.parametrize("aggregation", ["mean", "median"])
def test_spxy_group_fold_matches_independent_group_representatives(
    shape, aggregation, check_split
):
    x, y = _distance_inputs(*shape)
    rng = np.random.default_rng(815)
    groups = rng.permutation(np.arange(len(x)) % 8) * 4 - 15
    order = np.array(list(dict.fromkeys(groups)))
    statistic = np.mean if aggregation == "mean" else np.median
    x_rep = np.stack([statistic(x[groups == g], axis=0) for g in order])
    y_rep = np.stack([statistic(y[groups == g], axis=0) for g in order])
    expected = _round_robin_maximin(_combined_distance(x_rep, y_rep, "euclidean"), 3)
    result = roles.SPXYGroupFold(
        n_splits=3, y_metric="euclidean", aggregation=aggregation
    )
    for i, ((train, test), reference) in enumerate(
        zip(result.split(x, y, groups), expected, strict=True)
    ):
        membership = np.isin(groups, order[reference])
        check_split(
            shape,
            np.sort(train),
            np.sort(test),
            np.flatnonzero(~membership),
            np.flatnonzero(membership),
            "SciPy distances and independent group maximin folds",
            packages=("scipy",),
            seed=413,
            label=f"Fold {i + 1}, group seed 815",
        )


@pytest.mark.parametrize("seed", [0, 17])
@pytest.mark.parametrize("n", [17, 40, 59])
def test_systematic_circular_uses_pcg64_offset_and_even_spacing(seed, n, check_split):
    y = np.random.default_rng(227).permutation(np.arange(n) // 2).reshape(-1, 1)
    x = np.zeros((n, 1))
    fraction = 0.3
    train_count = n - int(np.ceil(n * fraction))
    offset = int(np.random.default_rng(seed).random() * n)
    order = np.roll(np.argsort(y[:, 0], kind="stable"), offset)
    positions = np.rint(np.arange(train_count) * (n / train_count)).astype(np.int64)
    train, test = next(
        roles.SystematicCircular(test_size=fraction, seed=seed).split(x, y)
    )
    check_split(
        x.shape,
        train,
        test,
        order[positions],
        np.delete(order, positions),
        "NumPy PCG64 circular offset and evenly spaced ranks",
        seed=seed,
        label="Data seed 227",
    )


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
@pytest.mark.parametrize("seed", [0, 73])
@pytest.mark.parametrize("n", [20, 33, 72])
def test_kbins_matches_sklearn_stratification(strategy, seed, n, check_split):
    generator = np.random.default_rng(227)
    y = (500 + generator.permutation(np.linspace(0.0, 1.0, n)) ** 1.4).reshape(-1, 1)
    x = np.zeros_like(y)
    binned = kbins_reference(3, strategy)
    bins = binned.fit_transform(y).ravel()
    settings = {"test_size": 0.25, "n_bins": 3, "strategy": strategy, "seed": seed}
    expected = next(
        StratifiedShuffleSplit(
            n_splits=1, test_size=settings["test_size"], random_state=seed
        ).split(x, bins)
    )
    actual = next(roles.KBinsStratified(**settings).split(x, y))
    check_split(
        x.shape,
        *actual,
        *expected,
        "sklearn KBinsDiscretizer and StratifiedShuffleSplit",
        packages=("scikit-learn",),
        seed=seed,
        label=f"Data seed 227, {'linear quantiles' if strategy == 'quantile' else 'uniform bins'}",
    )
