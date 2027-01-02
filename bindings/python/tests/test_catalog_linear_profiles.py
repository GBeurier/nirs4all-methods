# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent linear-model and preprocessing witnesses through native roles."""

import json
from importlib.metadata import version

import numpy as np
import pytest
from n4m import N4MError, roles
from scipy.ndimage import gaussian_filter1d
from scipy.stats import pearsonr
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, normalize


@pytest.fixture(params=[(48, 9), (24, 24), (11, 40)])
def spectral_grid(request):
    n, p = request.param
    rng = np.random.default_rng(8641)
    spectra = (
        rng.normal(size=(n + 4, p)),
        500 + rng.standard_t(3, size=(n + 4, p)) * np.geomspace(0.01, 100, p),
        rng.uniform(0.3, 0.9, size=(n + 4, p)),
    )
    return [
        (f"{label}, {n} calibration rows", x[:n].copy(), x[n:].copy())
        for label, x in zip(("Normal", "Student t", "Uniform"), spectra, strict=True)
    ]


@pytest.fixture
def measure(request, record_property):
    def record(
        reference,
        shape,
        comparisons,
        *,
        package=None,
        label=None,
        seed=None,
        atol=0.0,
        rtol=0.0,
    ):
        metrics = []
        for name, actual, expected in comparisons:
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape
            assert np.isfinite(actual).all() and np.isfinite(expected).all()
            if atol == rtol == 0:
                metrics.append(
                    {
                        "name": f"{name} mismatches",
                        "value": int(np.count_nonzero(actual != expected)),
                        "tolerance": 0,
                    }
                )
            else:
                difference = np.abs(actual - expected)
                allowed = atol + rtol * np.abs(expected)
                metrics.append(
                    {
                        "name": f"{name} max. absolute error",
                        "value": float(difference.max()),
                        "tolerance": float(allowed.max()),
                    }
                )
                metrics.append(
                    {
                        "name": f"{name} max. fraction of elementwise tolerance",
                        "value": float((difference / allowed).max()),
                        "tolerance": 1,
                    }
                )
        versions = f"NumPy {np.__version__}"
        if package:
            versions += f", {package} {version(package)}"
        case_name = request.node.name.removeprefix("test_")
        case = {
            "label": f"{case_name} / {label}" if label else case_name,
            "shape": list(shape),
            "reference": {"name": reference, "language": "Python", "version": versions},
            "metrics": metrics,
        }
        if seed is not None:
            case["seed"] = seed
        record_property("n4m_case", json.dumps(case, allow_nan=False))
        for name, actual, expected in comparisons:
            np.testing.assert_allclose(
                actual, expected, atol=atol, rtol=rtol, err_msg=name
            )

    return record


@pytest.mark.parametrize("center", [False, True])
@pytest.mark.parametrize("scale", [False, True])
def test_standard_scale_matches_sklearn_on_held_out_rows(
    spectral_grid, center, scale, measure
):
    for label, training, held_out in spectral_grid:
        training[:, 0] = 15.0
        expected = StandardScaler(with_mean=center, with_std=scale).fit(training)
        actual = roles.StandardScale(with_mean=center, with_std=scale, ddof=0).fit(
            training
        )
        measure(
            "sklearn.preprocessing.StandardScaler",
            held_out.shape,
            [
                (
                    "held-out scaled spectra",
                    actual.transform(held_out),
                    expected.transform(held_out),
                ),
            ],
            package="scikit-learn",
            label=label,
            seed=8641,
            atol=1e-10,
            rtol=2e-10,
        )


def test_row_l2_normalize_matches_sklearn_on_held_out_rows(spectral_grid, measure):
    for label, training, held_out in spectral_grid:
        held_out[0, :] = 0.0
        expected = normalize(held_out, norm="l2", axis=1)
        actual = roles.RowL2Normalize().fit(training).transform(held_out)
        measure(
            "sklearn.preprocessing.normalize",
            held_out.shape,
            [
                ("row L2 normalized spectra", actual, expected),
            ],
            package="scikit-learn",
            label=label,
            seed=8641,
            atol=1e-15,
            rtol=1e-14,
        )
        np.testing.assert_array_equal(actual[0], held_out[0])


@pytest.mark.parametrize("threshold", [0.0, 0.02])
def test_variance_filter_matches_sklearn_on_held_out_rows(
    spectral_grid, threshold, measure
):
    for label, training, held_out in spectral_grid:
        training[:, 0] = -20.0
        expected = VarianceThreshold(threshold=threshold).fit(training)
        actual = roles.VarianceFilter(threshold=threshold).fit(training)
        measure(
            "sklearn.feature_selection.VarianceThreshold",
            held_out.shape,
            [
                (
                    "selected feature indices",
                    actual.selected_indices_,
                    expected.get_support(indices=True),
                ),
                (
                    "selected held-out values",
                    actual.transform(held_out),
                    expected.transform(held_out),
                ),
            ],
            package="scikit-learn",
            label=label,
            seed=8641,
        )


def test_slope_bias_matches_sklearn_on_held_out_rows(spectral_grid, measure):
    for label, training, held_out in spectral_grid:
        source = training[:, :1]
        target = 20.0 - 0.875 * source[:, 0] + np.linspace(-0.02, 0.01, len(source))
        expected = LinearRegression().fit(source, target).predict(held_out[:, :1])
        actual = (
            roles.SlopeBiasCorrection().fit(source, y=target).transform(held_out[:, :1])
        )
        measure(
            "sklearn.linear_model.LinearRegression",
            held_out[:, :1].shape,
            [
                ("transferred held-out values", actual.ravel(), expected),
            ],
            package="scikit-learn",
            label=label,
            seed=8641,
            atol=1e-10,
            rtol=1e-12,
        )


@pytest.mark.parametrize("threshold", [0.2, 0.6])
def test_correlation_filter_matches_scipy_on_held_out_rows(
    spectral_grid, threshold, measure
):
    for label, training, held_out in spectral_grid:
        y = 2 * training[:, 1] + training[:, 2]
        training[:, 0] = 4.0
        correlations = np.array(
            [pearsonr(col, y).statistic for col in training[:, 1:].T]
        )
        selected = np.flatnonzero(np.abs(correlations) >= threshold) + 1
        model = roles.CorrelationFilter(threshold=threshold).fit(training, y)
        measure(
            "scipy.stats.pearsonr",
            held_out.shape,
            [
                ("selected feature indices", model.selected_indices_, selected),
                (
                    "selected held-out values",
                    model.transform(held_out),
                    held_out[:, selected],
                ),
            ],
            package="SciPy",
            label=label,
            seed=8641,
        )


@pytest.mark.parametrize("intercept", [False, True])
def test_direct_standardization_matches_sklearn_ridge(
    spectral_grid, intercept, measure
):
    for label, training, held_out in spectral_grid:
        target = 0.75 * training + 0.2 * np.roll(training, 1, axis=1)
        if intercept:
            target += np.linspace(-0.02, 0.02, target.shape[1])
        expected = _ridge_transfer(training, held_out, target, intercept)
        model = roles.DirectStandardization(fit_intercept=intercept, ridge=0.25)
        model.fit(training, X_target=target)
        measure(
            "sklearn.linear_model.Ridge (SVD)",
            held_out.shape,
            [
                ("transferred held-out spectra", model.transform(held_out), expected),
            ],
            package="scikit-learn",
            label=label,
            seed=8641,
            atol=1e-7,
            rtol=1e-9,
        )


def _ridge_transfer(training, held_out, target, intercept):
    reference = Ridge(alpha=0.25, solver="svd", fit_intercept=intercept)
    return reference.fit(training, target).predict(held_out)


@pytest.mark.parametrize("window", [1, 5])
@pytest.mark.parametrize("intercept", [False, True])
def test_piecewise_standardization_matches_sklearn_ridge(
    spectral_grid, window, intercept, measure
):
    for label, training, held_out in spectral_grid:
        target = 0.75 * training + 0.2 * np.roll(training, 1, axis=1)
        features = training.shape[1]
        expected = np.empty_like(held_out)
        for col in range(features):
            window_slice = slice(
                max(0, col - window // 2), min(features, col + window // 2 + 1)
            )
            expected[:, col] = _ridge_transfer(
                training[:, window_slice],
                held_out[:, window_slice],
                target[:, col],
                intercept,
            )
        model = roles.PiecewiseDirectStandardization(
            window_size=window, fit_intercept=intercept, ridge=0.25
        )
        model.fit(training, X_target=target)
        measure(
            "sklearn.linear_model.Ridge (SVD)",
            held_out.shape,
            [
                ("transferred held-out spectra", model.transform(held_out), expected),
            ],
            package="scikit-learn",
            label=label,
            seed=8641,
            atol=1e-7,
            rtol=1e-9,
        )


@pytest.mark.parametrize("shape", [(24, 6), (8, 24)])
def test_ridge_predicts_like_sklearn_on_tall_and_wide_designs(shape, measure):
    rng = np.random.default_rng(2027)
    train = rng.normal(size=shape) + 2.0
    y = 5.0 + train[:, 1] - train[:, 2] + rng.normal(size=shape[0])
    query = rng.normal(size=(5, shape[1]))
    actual = roles.Ridge(alpha=0.75, scale_x=False).fit(train, y)
    expected = Ridge(alpha=0.75, solver="svd").fit(train, y)
    measure(
        "sklearn.linear_model.Ridge (SVD)",
        query.shape,
        [
            ("held-out predictions", actual.predict(query), expected.predict(query)),
        ],
        package="scikit-learn",
        label=f"{shape[0]} calibration rows",
        seed=2027,
        atol=2e-10,
        rtol=2e-10,
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        actual.predict(query[:, :-1])


def test_standardization_recovers_multivariate_affine_instrument_map():
    source = np.array([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    mixing = np.array([[2.0, 3.0], [-1.0, 4.0]])
    offset = np.array([7.0, 1.0])
    target = source @ mixing + offset
    method = roles.DirectStandardization().fit(source, X_target=target)
    query = np.array([[3.0, 5.0], [-4.0, 2.0]])
    np.testing.assert_allclose(
        method.transform(query), query @ mixing + offset, rtol=1e-12, atol=1e-12
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform(query[:, :1])


def test_correlation_filter_selects_a_negative_unit_correlation():
    y = np.array([-1.0, -1.0, 1.0, 1.0])
    orthogonal = np.array([-1.0, 1.0, -1.0, 1.0])
    train = np.column_stack((orthogonal, -y, np.ones(4)))
    method = roles.CorrelationFilter(threshold=0.75).fit(train, y)
    np.testing.assert_array_equal(method.selected_indices_, [1])
    np.testing.assert_array_equal(method.transform([[7.0, 11.0, 13.0]]), [[11.0]])
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform([[7.0, 11.0]])


def test_xcorr_realigns_unique_one_bin_shift():
    reference = np.array([0.0, 0.0, 3.0, 7.0, 2.0, 0.0, 0.0])
    query = np.array([[0.0, 0.0, 0.0, 3.0, 7.0, 2.0, 0.0]])
    method = roles.CrossCorrelationAlignment(reference=reference, max_shift=1)
    method.fit(reference[None, :])
    np.testing.assert_array_equal(method.transform(query), reference[None, :])
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform(query[:, :-1])


def test_linear_stack_compression_preserves_composed_affine_predictions():
    base_weights = np.array([[1.0, 0.0], [-2.0, 3.0], [1.0, 2.0]])
    base_bias = np.array([1.0, -4.0])
    meta_weights = np.array([[2.0, 4.0], [-3.0, 1.0]])
    meta_bias = np.array([5.0, -2.0])
    query = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 4.0]])
    expected = (query @ base_weights + base_bias) @ meta_weights + meta_bias
    method = roles.method_class("aom_pop.linear_stack_compress")(
        base_intercepts=base_bias,
        meta_weights=meta_weights.ravel(),
        meta_intercept=meta_bias,
    )
    out = method.run(base_weights)
    np.testing.assert_array_equal(
        query @ out["coefficients"] + out["intercept"].ravel(), expected
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH|INVALID_ARGUMENT"):
        method.run(base_weights[:, :1])


def test_fixed_instrument_broadening_matches_scipy_gaussian_impulse(measure):
    axis = np.arange(1000.0, 1041.0)
    spectra = np.zeros((2, axis.size))
    spectra[0, 20], spectra[1, 21] = 1.0, 2.0
    fwhm = 4.0
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    expected = gaussian_filter1d(spectra, sigma, axis=1, truncate=4.0)
    actual = roles.InstrumentBroaden(fwhm=fwhm, seed=107).augment(spectra, axis=axis)
    measure(
        "scipy.ndimage.gaussian_filter1d",
        spectra.shape,
        [
            ("broadened spectra", actual, expected),
            ("impulse areas", actual.sum(axis=1), [1.0, 2.0]),
        ],
        package="SciPy",
        seed=107,
        atol=2e-15,
    )


def test_mahalanobis_filter_matches_covariance_ellipsoid(measure):
    train = np.array([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    query = np.array([[0.0, 0.0], [1.0, 0.5], [10.0, 0.0], [0.0, 10.0]])
    centered = query - train.mean(axis=0)
    precision = np.linalg.inv(np.cov(train, rowvar=False))
    expected = np.einsum("ni,ij,nj->n", centered, precision, centered) <= 4.0
    method = roles.XOutlierFilter(method="mahalanobis", threshold=2.0).fit(train)
    measure(
        "NumPy covariance ellipsoid",
        query.shape,
        [
            ("rows retained by Mahalanobis distance", method.get_mask(query), expected),
        ],
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.get_mask(query[:, :1])


@pytest.mark.parametrize("cols", [1, 3, 8])
def test_mahalanobis_default_cutoff_is_the_exact_chi2_quantile(cols):
    """Default cutoff sqrt(chi2.ppf(0.975, p)) on the sample covariance (ddof 1).

    Rows at 1 -+ 1e-7 of the cutoff separate the exact quantile from the former
    Wilson-Hilferty approximation (0.96 % low at p = 1) and ddof 1 from ddof 0.
    """
    from scipy.stats import chi2

    rng = np.random.default_rng(29 + cols)
    train = rng.normal(size=(40, cols)) * np.linspace(1.0, 3.0, cols) + 5.0
    mean = train.mean(axis=0)
    precision = np.linalg.inv(np.atleast_2d(np.cov(train, rowvar=False)))
    cutoff = np.sqrt(chi2.ppf(0.975, cols))
    factors = np.array([1 - 1e-7, 1 + 1e-7, 1 - 1e-6, 1 + 1e-6, 0.5, 1.5])
    directions = rng.normal(size=(len(factors), cols))
    norms = np.sqrt(np.einsum("ni,ij,nj->n", directions, precision, directions))
    query = mean + directions * (cutoff * factors / norms)[:, None]
    method = roles.XOutlierFilter(method="mahalanobis").fit(train)
    np.testing.assert_array_equal(method.get_mask(query), factors <= 1)


def test_transfer_metrics_recover_pca_subspace_rotation_and_variance(measure):
    source = np.random.default_rng(42).normal(size=(30, 4)) * [4, 3, 2, 1]
    target = np.ascontiguousarray(source[:, ::-1])
    _, singular, source_axes = np.linalg.svd(
        source - source.mean(0), full_matrices=False
    )
    _, target_singular, target_axes = np.linalg.svd(
        target - target.mean(0), full_matrices=False
    )
    cosines = np.linalg.svd(source_axes[:2] @ target_axes[:2].T, compute_uv=False)
    distance = np.linalg.norm(np.arccos(np.clip(cosines, 0, 1)))
    method = roles.TransferMetrics(n_components=2, k_neighbors=3, seed=3, paired=True)
    result = method.run(source, X_target=target)
    comparisons = [("Grassmann distance", result["grassmann_distance"], distance)]
    for name, spectrum in (("evr_source", singular), ("evr_target", target_singular)):
        expected = np.sum(spectrum[:2] ** 2) / np.sum(spectrum**2)
        comparisons.append((name, result[name], expected))
    for key in ("cka_similarity", "rv_coefficient", "trustworthiness"):
        comparisons.append((key, result[key], 1))
    comparisons.append(("Procrustes disparity", result["procrustes_disparity"], 0))
    measure(
        "NumPy SVD and orthogonal-feature-permutation invariants",
        source.shape,
        comparisons,
        label="Reversed feature order",
        seed=42,
        atol=1e-12,
    )


def test_signal_type_heuristic_marks_centered_derivative_unavailable():
    centered = np.tile([-2.0, -1.0, 0.0, 1.0, 2.0], (2, 1))
    result = roles.SignalTypeDetector().run(centered)
    assert result["signal_type"] == 9  # N4M_SIGNAL_PREPROCESSED
    assert result["confidence"] == 0.9


def test_preprocessed_before_raw_confidence_threshold() -> None:
    detector = roles.SignalTypeDetector(confidence_threshold=1.0, include_reason=True)
    for values in ([-0.95, 1.05], [-0.6] + [0.006] * 100):
        result = detector.run(np.array([values]))
        assert result["signal_type"] == 9
        assert result["confidence"] == 0.9
        assert result["reason"][0] == "Data appears preprocessed (centered/normalized)"
    assert detector.run(np.array([[-0.001, 0.001]]))["signal_type"] == 0
