# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Analytic witnesses for diagnostic and utility protocols."""

import numpy as np
import pytest
from n4m.feature_selection.interval import IntervalGenerator
from n4m.lowlevel.moments import moments
from n4m.metrics import diagnostics, preflight
from n4m.outlier_detection import HighLeverageFilter, SpectralQualityFilter
from n4m.roles import RaggedSummary, method_class


def test_zero_correlation_uses_inclusive_absolute_tail():
    result = diagnostics.correlation_test(
        [-1, -1, 1, 1], [-1, 1, -1, 1], permutations=19, seed=2
    )
    assert result.coefficient == 0
    assert result.exceedances == 19
    assert result.p_value == 1


def test_identical_replicates_have_unit_icc():
    x = np.repeat([1.0, 3.0, 8.0], 2).reshape(-1, 1)
    result = preflight.repeatability(x, np.repeat([0, 1, 2], 2))
    np.testing.assert_array_equal(result.pooled_sd, [0.0])
    np.testing.assert_array_equal(result.icc, [1.0])


def test_affine_spectra_have_no_derivative_events():
    result = method_class("diagnostics.spectral_events_qc")().run(
        np.array([[2.0, 5.0, 8.0, 11.0, 14.0]])
    )
    assert result["global_jump_count"] == 0
    assert result["global_spike_count"] == 0


def test_second_difference_noise_for_three_known_residuals():
    result = method_class("diagnostics.spectral_noise_proxy")().run(
        np.array([[0.0, 0.0, -1.0, -2.0, -2.0]])
    )
    assert result["global_noise_sigma"] == pytest.approx(1.4826 / np.sqrt(6))


def test_exact_affine_spectral_reference():
    reference = np.array([[1.0, 2.0, 3.0, 4.0]])
    method = method_class("diagnostics.spectral_reference_qc")(
        reference_mode="supplied"
    )
    result = method.run(2 + 3 * reference, X_target=reference)
    assert result["affine_offset_values"].item() == pytest.approx(2)
    assert result["affine_gain_values"].item() == pytest.approx(3)
    assert result["affine_residual_rms_values"].item() == pytest.approx(0, abs=1e-12)

    reference = np.array([[1.0, 0.0, 0.0, 0.0]])
    result = method.run(3 * reference, X_target=reference)
    assert result["sam_values"].item() == 0


def test_hat_leverage_from_a_single_centered_column():
    x = np.array([[-2.0], [0.0], [2.0]])
    fit = HighLeverageFilter(method="hat", center=True, absolute_threshold=0.25).fit(x)
    mask, _stats = fit.apply(x)
    np.testing.assert_array_equal(mask, [False, True, False])


def test_spectral_quality_variance_cutoff_is_inclusive():
    x = np.array([[1.0, 1.0], [0.0, 2.0]])
    filt = SpectralQualityFilter(
        min_variance=1.0, max_zero_ratio=0.5, min_value=0.0, max_value=2.0
    )
    mask, _stats = filt.apply(x)
    np.testing.assert_array_equal(mask, [False, True])


def test_overlapped_intervals_truncate_the_tail():
    x = np.arange(10.0).reshape(1, -1)
    result = IntervalGenerator(interval_size=3, step=2).fit_transform(x)
    np.testing.assert_array_equal(
        np.concatenate(result, axis=1), [[0, 1, 2, 2, 3, 4, 4, 5, 6, 6, 7, 8, 8, 9]]
    )


def test_centered_moments_follow_raw_moments_and_raw_moments_are_additive():
    x = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 1.0], [2.0, 8.0]])
    y = np.array([[2.0], [1.0], [3.0], [7.0]])
    result = moments(x, y)
    left = moments(x, y, row_indices=[0, 2])
    right = moments(x, y, row_indices=[1, 3])
    for key in ("x_sum", "y_sum", "xtx", "xty", "yty"):
        np.testing.assert_array_equal(result[key], left[key] + right[key])
    for centered, raw, a, b in (
        ("cxx", "xtx", "x_sum", "x_sum"),
        ("cxy", "xty", "x_sum", "y_sum"),
        ("cyy", "yty", "y_sum", "y_sum"),
    ):
        np.testing.assert_array_equal(
            result[centered], result[raw] - np.outer(result[a], result[b]) / len(x)
        )


def test_two_point_series_and_explicit_absence():
    result = RaggedSummary(
        offsets=[0, 2, 2],
        presence=[1, 0],
        time_coordinates=[1.0, 4.0],
        missing_policy="zero_with_indicator",
    ).run(np.array([[2.0], [4.0]]))
    np.testing.assert_array_equal(result["features"], [[3, 1, 2, 4, 2, 3, 1], [0] * 7])
    np.testing.assert_array_equal(result["presence"], [1, 0])
