# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live reference comparisons for native sample filtering."""

import json

import numpy as np
import pytest
from n4m.outlier_detection import (
    CompositeFilter,
    HighLeverageFilter,
    SpectralQualityFilter,
    YOutlierFilter,
)


def _check_mask(
    actual,
    expected,
    record_property,
    label,
    reference,
    seed=None,
    shape=None,
    scipy_version=None,
    threshold_delta=None,
):
    mask, stats = actual
    np.testing.assert_array_equal(mask, expected)
    assert (stats.n_samples, stats.n_kept, stats.n_excluded) == (
        len(expected),
        expected.sum(),
        (~expected).sum(),
    )
    metrics = [{"name": "mask mismatches", "value": 0, "tolerance": 0}]
    if threshold_delta is not None:
        metrics.append(
            {
                "name": "absolute threshold error",
                "value": threshold_delta,
                "tolerance": 1e-12,
            }
        )
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": f"{label} ({stats.n_kept} retained, {stats.n_excluded} excluded)",
                **({"seed": seed} if seed is not None else {}),
                "shape": list(shape or expected.shape),
                "reference": {
                    "name": reference,
                    "language": "Python",
                    "version": f"NumPy {np.__version__}"
                    + (f", SciPy {scipy_version}" if scipy_version else ""),
                },
                "metrics": metrics,
            }
        ),
    )


@pytest.mark.parametrize("seed", [112, 218])
@pytest.mark.parametrize("method", ["iqr", "zscore", "percentile", "mad"])
def test_target_filter_live_numpy(seed, method, record_property):
    from scipy import __version__ as scipy_version
    from scipy.stats import median_abs_deviation

    rng = np.random.default_rng(seed)
    train = rng.lognormal(mean=1.2, sigma=0.6, size=47)
    train[2] = np.nan
    valid = train[~np.isnan(train)]
    lower_quartile, upper_quartile = np.quantile(valid, [0.25, 0.75])
    spread = upper_quartile - lower_quartile
    width = 1.4826 * median_abs_deviation(valid)
    bounds = {
        "iqr": (lower_quartile - 1.5 * spread, upper_quartile + 1.5 * spread),
        "zscore": valid.mean() + np.array([-1.5, 1.5]) * valid.std(),
        "percentile": np.percentile(valid, [10, 85]),
        "mad": np.median(valid) + np.array([-1.5, 1.5]) * width,
    }
    low, high = bounds[method]
    probe = np.r_[rng.lognormal(mean=1.2, sigma=0.8, size=13), np.nan, -20.0, 60.0]
    expected = (probe >= low) & (probe <= high)
    assert expected.any() and (~expected).any()
    fitted = YOutlierFilter(method, 1.5, lower_percentile=10, upper_percentile=85).fit(
        train
    )
    _check_mask(
        fitted.apply(probe),
        expected,
        record_property,
        method,
        "NumPy quantile/standard deviation and SciPy median_abs_deviation",
        seed=seed,
        scipy_version=scipy_version,
    )


def _leverage_scores(train, probe, components, center):
    mean = train.mean(axis=0) if center else 0
    _, singular, vt = np.linalg.svd(train - mean, full_matrices=False)
    squared = singular**2
    reg = 1e-10 * squared.sum() / train.shape[1]
    return np.sum(
        ((probe - mean) @ vt[:components].T) ** 2 / (squared[:components] + reg), axis=1
    )


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "center", "absolute"),
    [
        (331, 31, 5, None, True, None),
        (562, 17, 26, 4, True, 0.32),
        (884, 42, 3, None, False, 0.38),
    ],
    ids=("tall-centered-hat", "wide-truncated-pca", "tall-uncentered-hat"),
)
def test_leverage_filter_live_svd(
    seed, rows, columns, components, center, absolute, record_property
):
    rng = np.random.default_rng(seed)
    train = rng.normal(size=(rows, columns)) * np.linspace(0.5, 3, columns) + 2.0
    probe = np.vstack([train[:7], 4 * train[7:11]])
    cutoff = absolute
    if cutoff is None:
        cutoff = 2.0 * _leverage_scores(train, train, components, center).mean()
    expected = _leverage_scores(train, probe, components, center) <= cutoff
    assert expected.any() and (~expected).any()
    method = HighLeverageFilter(
        method="pca" if components else "hat",
        n_components=components or 0,
        absolute_threshold=absolute,
        center=center,
    ).fit(train)
    np.testing.assert_allclose(method.threshold_, cutoff, atol=1e-12, rtol=1e-12)
    _check_mask(
        method.apply(probe),
        expected,
        record_property,
        method.method,
        "NumPy SVD",
        seed=seed,
        shape=probe.shape,
        threshold_delta=abs(method.threshold_ - cutoff),
    )


def _quality_mask(values, options):
    return (
        (np.isnan(values).mean(axis=1) <= options["max_nan_ratio"])
        & ((values == 0).mean(axis=1) <= options["max_zero_ratio"])
        & ~np.isinf(values).any(axis=1)
        & (np.nanvar(values, axis=1) >= options["min_variance"])
        & (np.nanmin(values, axis=1) >= options["min_value"])
        & (np.nanmax(values, axis=1) <= options["max_value"])
    )


@pytest.mark.parametrize("width", [4, 12])
def test_spectral_quality_live_numpy(width, record_property):
    probe = np.tile(np.linspace(0.5, 1.5, width), (9, 1))
    probe[1, 0] = np.nan
    probe[2, : width // 2] = np.nan
    probe[3, : width // 2] = 0
    probe[4, : width // 2 + 1] = 0
    probe[5] = 1
    probe[6, 0] = np.inf
    probe[7, 0] = -2
    probe[8, -1] = 4
    options = dict(
        max_nan_ratio=0.25,
        max_zero_ratio=0.5,
        min_variance=0.02,
        min_value=-1,
        max_value=3,
    )
    with np.errstate(invalid="ignore"):
        expected = _quality_mask(probe, options)
    np.testing.assert_array_equal(
        expected, [True, True, False, True, False, False, False, False, False]
    )
    _check_mask(
        SpectralQualityFilter(**options).apply(probe),
        expected,
        record_property,
        f"{width}-channel row checks",
        "NumPy nanvar/nanmin/nanmax",
        shape=probe.shape,
    )


@pytest.mark.parametrize("mode", ["any", "all"])
def test_composite_filter_live_independent_masks(mode, record_property):
    rng = np.random.default_rng(591)
    train = rng.normal(size=(40, 4))
    probe = np.vstack([train[:7], np.zeros(4), [4, 1, -3, 0], np.full(4, 6.0)])
    options = dict(
        max_nan_ratio=0.25,
        max_zero_ratio=0.5,
        min_variance=0.0,
        min_value=-10,
        max_value=10,
    )
    high = _leverage_scores(train, probe, None, True) <= 0.4
    quality = _quality_mask(probe, options)
    assert (high & ~quality).any() and (~high & quality).any()
    expected = (high & quality) if mode == "any" else (high | quality)
    fitted = CompositeFilter(
        mode,
        [HighLeverageFilter(absolute_threshold=0.4), SpectralQualityFilter(**options)],
    ).fit(train)
    _check_mask(
        fitted.apply(probe),
        expected,
        record_property,
        f"exclude {mode}",
        "NumPy SVD and boolean composition",
        seed=591,
        shape=probe.shape,
    )
