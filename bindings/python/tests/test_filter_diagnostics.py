"""Fit-time diagnostics should explain the actual sample masks."""

import numpy as np
import pytest
from n4m import roles
from n4m._impl.native import y_outlier_filter
from n4m.outlier_detection import YOutlierFilter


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
def test_cutoffs(method):
    x = np.random.default_rng(42).normal(size=(41, 5))
    x[-1] += 15
    est = roles.XOutlierFilter(
        method=method, diagnostics=True, seed=3, n_components=2
    ).fit(x)
    result = est.fit_result_
    scores, threshold = result["scores"].ravel(), result["threshold"]
    expected = (
        scores < threshold
        if method in ("isolation_forest", "lof")
        else scores <= threshold
    )
    np.testing.assert_array_equal(est.get_mask(x), expected)
    if method == "robust_mahalanobis":
        assert len(result["reweight_support"]) > 0
    if method == "pca_residual":
        xc = x - x.mean(0)
        vt = np.linalg.svd(xc, full_matrices=False)[2][:2]
        np.testing.assert_allclose(
            scores, ((xc - xc @ vt.T @ vt) ** 2).sum(1), atol=1e-10
        )


@pytest.mark.parametrize("method, published", [("iqr", 1.5), ("zscore", 3.0), ("mad", 3.5)])
def test_default_threshold_is_the_published_one(method, published):
    y = np.random.default_rng(4).normal(size=400)
    y[:3] = 8.0
    x = y[:, None]
    center, scale = {
        "iqr": (np.quantile(y, [0.25, 0.75]), np.subtract(*np.quantile(y, [0.75, 0.25]))),
        "zscore": (y.mean(), y.std()),
        "mad": (np.median(y), 1.4826 * np.median(np.abs(y - np.median(y)))),
    }[method]
    low, high = center + published * scale * np.array([-1, 1])
    expected = (y >= low) & (y <= high)
    assert not expected[:3].any() and expected.mean() > 0.95
    np.testing.assert_array_equal(roles.YOutlierFilter(method=method).fit(x, y).get_mask(x, y), expected)
    np.testing.assert_array_equal(YOutlierFilter(method).fit(y).apply(y)[0], expected)
    np.testing.assert_array_equal(y_outlier_filter(y, method)[0], expected)
    preset = roles.YOutlierFilter(method=method, preset="feature_engine_1_9").fit(x, y)
    explicit = roles.YOutlierFilter(method=method, threshold=1.5).fit(x, y)
    np.testing.assert_array_equal(preset.get_mask(x, y), explicit.get_mask(x, y))


@pytest.mark.parametrize("method", ["iqr", "mad", "zscore", "percentile"])
def test_bounds(method):
    x = np.arange(10.0)[:, None]
    y = np.array([3, 5, 7, 9, 10, 14, 16, 20, 91, np.nan])
    m = roles.YOutlierFilter(method=method, diagnostics=True).fit(x, y)
    r = m.fit_result_
    lo, hi = r["lower_bound"], r["upper_bound"]
    np.testing.assert_array_equal(m.get_mask(x, y), (y >= lo) & (y <= hi))
    expected = {
        "iqr": 9,
        "mad": 5 * 1.4826,
        "zscore": np.nanstd(y),
        "percentile": hi - lo,
    }
    assert r["center"] == pytest.approx(np.nanmean(y) if method == "zscore" else 10.0)
    assert r["scale"] == pytest.approx(expected[method])


def test_missing_responses_leave_location_and_scale_undefined():
    x = np.arange(4.0)[:, None]
    y = np.full(4, np.nan)
    model = roles.YOutlierFilter(diagnostics=True).fit(x, y)
    assert np.isnan(model.fit_result_["center"])
    assert np.isnan(model.fit_result_["scale"])
    assert not model.get_mask(x, y).any()


def test_quality_breakdown():
    x = np.array([[0, 1, 2], [1, 1, 1], [1, np.nan, 2], [1, 2, np.inf], [-1, 3, 7]])
    m = roles.SpectralQualityFilter(
        diagnostics=True,
        min_variance=0.1,
        min_value=0,
        max_value=5,
        max_nan_ratio=0,
        max_zero_ratio=0.5,
    ).fit(x)
    result = m.fit_result_
    columns = dict(zip(result["conditions"], result["checks"].T))
    np.testing.assert_array_equal(columns["inf"], [1, 1, 1, 0, 1])
    np.testing.assert_array_equal(columns["variance"], [1, 0, 1, 0, 1])
    np.testing.assert_array_equal(columns["max_value"], [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(result["checks"].all(axis=1), m.get_mask(x))


def test_reason():
    x = np.random.default_rng(42).random(size=(10, 12))
    result = roles.SignalTypeDetector(include_reason=True).run(x)
    assert result.pop("reason")[0]
    assert result == roles.SignalTypeDetector().run(x)


def test_cars_endpoints():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(45, 12))
    y = x[:, 2] + 2 * x[:, 4] + rng.normal(size=45)
    m = roles.CARS(
        n_runs=6,
        fit_samples_ratio=0.75,
        n_variables_ratio_start=0.8,
        n_variables_ratio_end=0.15,
    ).fit(x, y)
    np.testing.assert_allclose(
        m.fit_result_["ratio_by_run"].ravel(), np.geomspace(0.8, 0.15, 6), atol=1e-14
    )
    other = roles.CARS(
        n_runs=6,
        fit_samples_ratio=0.95,
        n_variables_ratio_start=0.8,
        n_variables_ratio_end=0.15,
    ).fit(x, y)
    assert not np.array_equal(
        other.fit_result_["coefficients_by_run"], m.fit_result_["coefficients_by_run"]
    )


@pytest.mark.parametrize("percentile", [0.0, 72.5, 100.0])
def test_mcuve_noise_percentile(percentile):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(45, 12))
    y = x[:, 2] + 2 * x[:, 4] + rng.normal(size=45)
    result = (
        roles.UVE(resampling="monte_carlo", n_runs=20, threshold_percentile=percentile)
        .fit(x, y)
        .fit_result_
    )
    threshold = np.percentile(result["noise_stability_scores"], percentile)
    assert result["noise_threshold"] == pytest.approx(threshold)
    np.testing.assert_array_equal(
        result["raw_selected_indices"],
        np.flatnonzero(result["real_stability_scores"] > threshold),
    )


def test_cars_rejects_constant_response():
    x = np.random.default_rng(7).normal(size=(24, 8))
    with pytest.raises(Exception, match="nonzero variance"):
        roles.CARS(n_components=2, n_runs=4, n_folds=3, seed=0, fit_samples_ratio=0.8,
                   n_variables_ratio_end=0.1).fit(x, np.zeros(24))


@pytest.mark.parametrize("name", ["IRIV", "ST", "Shaving"])
def test_pls_selectors_reject_constant_response(name):
    x = np.random.default_rng(7).normal(size=(30, 10))
    with pytest.raises(Exception, match="nonzero variance"):
        getattr(roles, name)().fit(x, np.zeros(30))
