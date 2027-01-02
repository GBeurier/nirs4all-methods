# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Edge cases of the splitters, sample filters and augmenters.

Invariants come from the declared groups and counts, values from NumPy, SciPy or
scikit-learn. The general values are in ``test_catalog_splitter_references.py``,
``test_outlier_score_references.py`` and ``test_catalog_augmentation_references.py``.
"""

import random

import numpy as np
import pytest
from n4m import N4MError, roles
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.stats import chi2
from sklearn.base import clone
from sklearn.decomposition import PCA

# Splitters ------------------------------------------------------------------


def _check_partition(folds, rows):
    """Each row is validated once and is never in the training rows of that fold."""
    for train, test in folds:
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(rows))
    np.testing.assert_array_equal(
        np.sort(np.concatenate([test for _, test in folds])), np.arange(rows)
    )


@pytest.mark.parametrize("aggregation", ["mean", "median"])
@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "cosine"])
@pytest.mark.parametrize("holdout", [False, True])
def test_spxy_group_folds_keep_groups_whole(aggregation, metric, holdout):
    rng = np.random.default_rng(42)
    groups = rng.permutation(np.repeat(np.arange(20), 3))
    x = rng.normal(size=(60, 8))
    folds = list(
        roles.SPXYGroupFold(
            aggregation=aggregation,
            metric=metric,
            n_splits=4,
            pca_components=3,
            test_size=0.25 if holdout else 0.0,
        ).split(x, groups / 10, groups)
    )
    assert len(folds) == (1 if holdout else 4)
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(60))
        assert len(test) == 15
    if not holdout:
        _check_partition(folds, 60)


@pytest.mark.parametrize("metric", ["euclidean", "x_only", "hamming"])
@pytest.mark.parametrize("components", [0, 3])
def test_spxy_folds_are_balanced_and_repeat(metric, components):
    x = np.random.default_rng(7).normal(size=(50, 8))
    y = np.arange(50) % 3
    role = roles.SPXYFold(n_splits=5, y_metric=metric, pca_components=components)
    folds = list(role.split(x, y))
    assert role.get_n_splits(x, y) == len(folds) == 5
    _check_partition(folds, 50)
    for (train, test), again in zip(folds, role.split(x, y), strict=True):
        assert (len(train), len(test)) == (40, 10)
        np.testing.assert_array_equal(train, again[0])
        np.testing.assert_array_equal(test, again[1])
        if metric == "hamming":
            assert len(np.unique(y[train])) == 3


@pytest.mark.parametrize(
    "role",
    [
        roles.SPXYFold(n_splits=1),
        roles.SPXYFold(n_splits=21),
        roles.SPXYGroupFold(n_splits=11),
        roles.SPXYGroupFold(aggregation="unknown"),
    ],
    ids=["one-fold", "more-folds-than-rows", "more-folds-than-groups", "aggregation"],
)
def test_spxy_refuses_impossible_folds(role):
    x = np.arange(60.0).reshape(20, 3)
    groups = np.arange(20) // 2 if isinstance(role, roles.SPXYGroupFold) else None
    with pytest.raises((N4MError, ValueError)):
        list(role.split(x, x[:, 0], groups))


def test_spxy_group_fold_needs_groups():
    with pytest.raises((N4MError, ValueError)):
        list(roles.SPXYGroupFold().split(np.ones((10, 4)), np.arange(10)))


@pytest.mark.parametrize("strategy", ["quantile", "kmeans"])
def test_binned_group_folds_keep_groups_whole(strategy):
    groups = np.random.default_rng(42).permutation(np.repeat(np.arange(25), 2))
    folds = list(
        roles.BinnedStratifiedGroupKFold(
            n_splits=5, n_bins=5, strategy=strategy, shuffle=False
        ).split(np.arange(150.0).reshape(50, 3), groups / 10, groups)
    )
    assert len(folds) == 5
    _check_partition(folds, 50)
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])


@pytest.mark.parametrize("constant, representatives", [(False, 21), (True, 1)])
def test_kmeans_takes_one_row_per_occupied_cluster(constant, representatives):
    x = np.ones((30, 3)) if constant else np.random.default_rng(4).normal(size=(30, 3))
    train, test = next(roles.KMeans(test_size=0.3, seed=5).split(x))
    assert len(train) == representatives
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(30))


def test_spxy_with_pca_keeps_the_original_target_distance():
    x = np.random.default_rng(4).normal(size=(30, 5))
    y = x[:, 0] ** 2 + 0.3 * x[:, 1]
    scores = PCA(3).fit_transform(x)
    dx, dy = cdist(scores, scores), cdist(y[:, None], y[:, None])
    distances = dx / dx.max() + dy / dy.max()
    selected = list(np.unravel_index(np.argmax(distances), distances.shape))
    while len(selected) < 21:
        remaining = np.setdiff1d(np.arange(30), selected)
        selected.append(
            remaining[distances[np.ix_(remaining, selected)].min(axis=1).argmax()]
        )
    train, test = next(roles.SPXY(test_size=0.3, pca_components=3).split(x, y))
    np.testing.assert_array_equal(train, selected)
    np.testing.assert_array_equal(test, np.setdiff1d(np.arange(30), selected))


@pytest.mark.parametrize(
    "role, held_out",
    [
        *(
            (roles.SPlitSplitter(test_size=f, seed=9), int(np.ceil(40 * f)))
            for f in (0.5, 0.25, 1 / 3, 0.3, 0.4, 0.15)
        ),
        (roles.SystematicCircular(test_size=0.25, seed=12), 10),
    ],
)
def test_seeded_splits_repeat_and_leave_the_global_generators(role, held_out):
    x = np.random.default_rng(8).normal(size=(40, 5))
    python_state, numpy_state = random.getstate(), np.random.get_state()
    y = None if isinstance(role, roles.SPlitSplitter) else x[:, 0]
    train, test = next(role.split(x, y))
    again = next(role.split(x, y))
    assert random.getstate() == python_state
    for before, after in zip(numpy_state, np.random.get_state(), strict=True):
        np.testing.assert_array_equal(before, after)
    np.testing.assert_array_equal(train, again[0])
    np.testing.assert_array_equal(test, again[1])
    assert len(test) == held_out
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(40))


@pytest.mark.parametrize("fraction", [0.6, 0, np.nan])
def test_split_refuses_unsupported_ratios(fraction):
    with pytest.raises((N4MError, ValueError)):
        next(
            roles.SPlitSplitter(test_size=fraction).split(
                np.arange(100.0).reshape(20, 5)
            )
        )


def test_kbins_refuses_a_stratum_of_one_row():
    x, y = np.arange(100.0).reshape(20, 5), np.r_[np.zeros(19), 100.0]
    with pytest.raises(N4MError):
        next(roles.KBinsStratified().split(x, y))


# Sample filters -------------------------------------------------------------


@pytest.mark.parametrize("method", ["mahalanobis", "pca_residual", "pca_leverage"])
def test_default_outlier_cutoffs(method):
    x = np.random.default_rng(3).normal(size=(80, 5))
    result = (
        roles.XOutlierFilter(diagnostics=True, method=method, n_components=3)
        .fit(x)
        .fit_result_
    )
    expected = (
        np.sqrt(chi2.ppf(0.975, 3))
        if method == "mahalanobis"
        else np.percentile(result["scores"], 95)
    )
    assert result["threshold"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "method",
    [
        "mahalanobis",
        "robust_mahalanobis",
        "pca_residual",
        "pca_leverage",
        "isolation_forest",
        "lof",
    ],
)
def test_outlier_filter_repeats_and_round_trips(method: str) -> None:
    x = np.random.default_rng(42).normal(size=(80, 5))
    x[-1] *= 100
    role = roles.XOutlierFilter(
        method=method, n_components=3, seed=7, diagnostics=True
    ).fit(x)
    scores, mask = np.ravel(role.fit_result_["scores"]), role.get_mask(x)
    assert scores.shape == mask.shape == (80,)
    assert np.isfinite(scores).all()
    assert mask.any() and not mask.all()
    np.testing.assert_array_equal(clone(role).fit(x).get_mask(x), mask)
    retains = method == "lof"
    assert role.contains_training_rows_ == retains
    if retains:
        with pytest.raises(N4MError, match="training rows"):
            role.to_n4me()
    state = role.to_n4me(allow_training_rows=retains)
    back = roles.NativeEstimator.from_n4me(state)
    assert back.contains_training_rows_ == retains
    assert back.to_n4me(allow_training_rows=retains) == state
    assert back.query("scores", x)["scores"].tobytes() == scores.tobytes()
    for rows in (x, x[::-2] + 0.25, np.asfortranarray(x[:7])):
        before = role.query("scores", rows)
        after = back.query("scores", rows)
        assert before["scores"].tobytes() == after["scores"].tobytes()
        assert (
            before["threshold"] == after["threshold"] == role.fit_result_["threshold"]
        )
        np.testing.assert_array_equal(role.get_mask(rows), back.get_mask(rows))
    with pytest.raises(N4MError):
        back.query("scores", x[:, 1:])
    for damaged in (state[:-1], state[:-9] + bytes([state[-9] ^ 1]) + state[-8:]):
        with pytest.raises(N4MError):
            roles.NativeEstimator.from_n4me(damaged)


@pytest.mark.parametrize(
    "params",
    [
        {"method": "robust_mahalanobis", "threshold": 2.0},
        {"method": "robust_mahalanobis", "preset": "sklearn_1_9"},
        {"method": "lof", "lof_n_neighbors": 2},
        {"method": "lof", "preset": "sklearn_1_9", "lof_n_neighbors": 2},
        {"method": "isolation_forest", "max_samples": 1},
    ],
)
def test_outlier_duplicate_rows_and_exact_fit_state(params: dict) -> None:
    axis = np.repeat(np.arange(10.0), 4)
    train = np.column_stack((axis, 2 * axis))
    fit = roles.XOutlierFilter(**params).fit(train)
    state = fit.to_n4me(allow_training_rows=True)
    back = roles.NativeEstimator.from_n4me(state)
    for x in (train, train[::-1], np.array([[1.0, 2.0], [1.0, -2.0]])):
        before = fit.query("scores", x)
        after = back.query("scores", x)
        assert before["scores"].tobytes() == after["scores"].tobytes()
        np.testing.assert_array_equal(fit.get_mask(x), back.get_mask(x))


# Augmenters -----------------------------------------------------------------


@pytest.mark.parametrize(
    "role",
    [
        roles.GaussianNoise(smoothing_kernel_width=2),
        roles.BandPerturb(),
        roles.SpikeNoise(),
        roles.MultiplicativeNoise(per_wavelength=True),
        roles.PathLength(),
        roles.HeteroNoise(),
    ],
    ids=lambda role: type(role).__name__,
)
def test_batch_scope_gives_equal_rows_one_draw(role):
    x = np.tile(np.linspace(0.1, 0.9, 64), (4, 1))
    batch = clone(role).set_params(seed=42, variation_scope="batch").augment(x)
    np.testing.assert_array_equal(batch, np.broadcast_to(batch[0], x.shape))
    assert not np.array_equal(batch, x)
    samples = clone(role).set_params(seed=42, variation_scope="sample").augment(x)
    assert not np.array_equal(samples[0], samples[1])


def test_scatter_simulation_without_reference_scales_the_row():
    x = np.array([[1.0, 2.0, 3.0], [3.0, 5.0, 8.0]]) + 0.3
    role = roles.ScatterSimMSC(a_low=0.2, a_high=0.2, b_low=1.4, b_high=1.4)
    np.testing.assert_allclose(role.augment(x), 1.4 * x + 0.2)


def test_scatter_simulation_refuses_a_reference_of_another_width():
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        roles.ScatterSimMSC(reference=[1.0, 2.0]).augment(np.ones((3, 4)))


def test_edge_artifacts_follow_set_params():
    axis = np.linspace(1000, 2500, 301)
    x = np.ones((5, 301))
    role = roles.EdgeArtifacts(seed=12)
    first = role.augment(x, axis=axis)
    role.set_params(seed=18, overall_strength=0.4, detector_roll_off=False)
    changed = role.augment(x, axis=axis)
    new = roles.EdgeArtifacts(seed=18, overall_strength=0.4, detector_roll_off=False)
    np.testing.assert_array_equal(changed, new.augment(x, axis=axis))
    np.testing.assert_array_equal(changed, clone(role).augment(x, axis=axis))
    assert not np.allclose(changed, first)
    assert not np.allclose(
        changed, clone(role).set_params(seed=19).augment(x, axis=axis)
    )


@pytest.fixture
def bands():
    axis = np.linspace(1100, 2500, 150)
    return np.tile(np.sin(np.linspace(0, 4 * np.pi, 150)) + 1.5, (5, 1)), axis


@pytest.mark.parametrize("effect", ["shift", "intensity", "broadening"])
def test_one_temperature_effect(bands, effect):
    """Without regions, each effect uses the mean of the six band coefficients."""
    x, axis = bands
    delta = 60.0
    enabled = {
        f"enable_{name}": name == effect
        for name in ("shift", "intensity", "broadening")
    }
    shift, intensity = np.array([-1.4, -0.008]) / 6 * delta
    widths = np.array([120, 100, 130, 70, 40, 60])  # four standard deviations
    growth = np.array([1, 1.2, 0.8, 1, 0.8, 1.5]) * 1e-3 * delta
    added = np.mean((widths / 4) ** 2 * ((1 + growth) ** 2 - 1))
    sigma = np.sqrt(added) / (axis[1] - axis[0])
    expected = {
        "shift": np.tile(np.interp(axis - shift, axis, x[0]), (5, 1)),
        "intensity": x * (1 + intensity),
        "broadening": gaussian_filter1d(x, sigma, mode="reflect"),
    }[effect]
    role = roles.Temperature(temperature_delta=delta, region_specific=False, **enabled)
    actual = role.augment(x, axis=axis)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=2e-12)
    assert not np.allclose(actual, x)


@pytest.mark.parametrize("effect", ["shift", "intensity"])
def test_one_temperature_effect_by_region(bands, effect):
    x, axis = bands
    enabled = {
        f"enable_{name}": name == effect
        for name in ("shift", "intensity", "broadening")
    }
    actual = roles.Temperature(temperature_delta=10.0, **enabled).augment(x, axis=axis)
    assert not np.allclose(actual, x)
    # No band starts below 1380 nm or ends above 2000 nm.
    outside = (axis < 1300) | (axis > 2100)
    np.testing.assert_allclose(actual[:, outside], x[:, outside], rtol=1e-6)


def test_temperature_changes_water_bands_more_than_ch_bands():
    axis = np.linspace(1300, 2100, 200)
    x = np.ones((5, 200))
    role = roles.Temperature(temperature_delta=20.0, enable_broadening=False, seed=42)
    change = np.abs(role.augment(x, axis=axis) - x)
    water = change[:, (axis >= 1400) & (axis <= 1520)].mean()
    assert water > change[:, (axis >= 1650) & (axis <= 1780)].mean() > 0


def test_temperature_range_draws_one_value_per_row(bands):
    x, axis = bands
    role = roles.Temperature(use_temp_range=True, temp_low=-5, temp_high=10, seed=123)
    assert clone(role).get_params() == role.get_params()
    actual = role.augment(x, axis=axis)
    np.testing.assert_array_equal(actual, clone(role).augment(x, axis=axis))
    assert len(np.unique(actual, axis=0)) == len(x)
    assert not np.allclose(actual, clone(role).set_params(seed=2).augment(x, axis=axis))
