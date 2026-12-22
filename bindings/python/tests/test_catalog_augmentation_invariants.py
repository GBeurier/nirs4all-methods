# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Test documented boundaries and structural properties without an RNG oracle."""

import numpy as np
import pytest
from n4m import N4MError, roles


@pytest.fixture
def spectra():
    return (5.0 + np.arange(96).reshape(3, 32) / 8).copy(order="F")


def _augment(method, spectra, *, axis=None):
    before = spectra.copy()
    result = method.augment(spectra, axis=axis)
    assert result.shape == before.shape
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(spectra, before)
    return result


def test_gaussian_zero_standard_deviation_is_identity(spectra):
    np.testing.assert_array_equal(
        _augment(roles.GaussianNoise(sigma=0, seed=107), spectra), spectra
    )


def test_heteroscedastic_zero_noise_terms_are_identity(spectra):
    np.testing.assert_array_equal(
        _augment(
            roles.HeteroNoise(noise_base=0, noise_signal_dep=0, seed=107), spectra
        ),
        spectra,
    )


def test_multiplicative_noise_preserves_zero_channels(spectra):
    spectra[:, ::3] = 0
    actual = _augment(roles.MultiplicativeNoise(sigma_gain=0.1, seed=107), spectra)
    np.testing.assert_array_equal(actual[:, ::3], 0)
    assert np.any(actual != spectra)
    np.testing.assert_array_equal(
        _augment(roles.MultiplicativeNoise(sigma_gain=0, seed=107), spectra), spectra
    )


def test_one_fixed_spike_changes_exactly_one_channel(spectra):
    method = roles.SpikeNoise(
        n_spikes_min=1,
        n_spikes_max=1,
        amplitude_min=0.25,
        amplitude_max=0.25,
        seed=107,
    )
    residual = _augment(method, spectra) - spectra
    np.testing.assert_array_equal(np.count_nonzero(residual, axis=1), 1)
    np.testing.assert_array_equal(residual[residual != 0], 0.25)


def test_linear_drift_with_fixed_offset_and_zero_slope(spectra):
    method = roles.LinearDrift(
        offset_min=0.125, offset_max=0.125, slope_min=0, slope_max=0, seed=107
    )
    np.testing.assert_array_equal(_augment(method, spectra), spectra + 0.125)


def test_zero_path_length_variance_is_identity(spectra):
    np.testing.assert_array_equal(
        _augment(roles.PathLength(path_length_std=0, seed=107), spectra), spectra
    )


def test_polynomial_drift_with_only_fixed_constant(spectra):
    coefficients = (0.25, 0, 0)
    method = roles.PolyDrift(coeff_min=coefficients, coeff_max=coefficients, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra + 0.25)


def test_band_mask_zeros_one_contiguous_band(spectra):
    method = roles.BandMask(n_bands_lo=1, n_bands_hi=1, bw_lo=4, bw_hi=5, seed=107)
    actual = _augment(method, spectra)
    masked = actual == 0
    assert np.isin(np.sum(masked, axis=1), [4, 5]).all()
    for row in masked:
        np.testing.assert_array_equal(np.diff(np.flatnonzero(row)), 1)
    np.testing.assert_array_equal(actual[~masked], spectra[~masked])


def test_band_perturb_identity_when_gain_and_offset_are_neutral(spectra):
    method = roles.BandPerturb(gain_lo=1, gain_hi=1, offset_lo=0, offset_hi=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)


def test_channel_dropout_probability_endpoints(spectra):
    keep = _augment(roles.ChannelDropout(dropout_prob=0, seed=107), spectra)
    drop = _augment(roles.ChannelDropout(dropout_prob=1, seed=107), spectra)
    np.testing.assert_array_equal(keep, spectra)
    np.testing.assert_array_equal(drop, 0)


def test_normalized_gaussian_jitter_preserves_interior_constants(spectra):
    spectra[:] = np.array([4.0, 6.0, 8.0])[:, None]
    method = roles.GaussJitter(sigma_lo=1, sigma_hi=1, kernel_width=7, seed=107)
    actual = _augment(method, spectra)
    np.testing.assert_allclose(actual[:, 3:-3], spectra[:, 3:-3], atol=2e-15, rtol=0)


def test_local_clip_does_not_change_a_constant_signal(spectra):
    spectra[:] = 5.0
    method = roles.LocalClip(n_regions=1, width_lo=5, width_hi=6, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)


def test_constant_unit_magnitude_warp_is_identity(spectra):
    method = roles.MagnitudeWarp(n_control_points=5, gain_lo=1, gain_hi=1, seed=107)
    np.testing.assert_allclose(_augment(method, spectra), spectra, atol=1e-14, rtol=0)


def test_zero_unsharp_amount_is_identity(spectra):
    method = roles.UnsharpMask(amount_lo=0, amount_hi=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)


def _check_mixup_uses_one_convex_weight_for_all_features_and_targets(method):
    spectra = np.array([[0.0, 3.0, -4.0], [1.0, 5.0, 7.0]])
    targets = np.array([[8.0, 1.0], [-4.0, 3.0]])
    before_x, before_y = spectra.copy(), targets.copy()
    mixed_x, mixed_y = method.augment(spectra, targets)
    assert mixed_x.shape == spectra.shape
    assert mixed_y.shape == targets.shape
    weight = mixed_x[:, 0]
    assert np.all((weight >= 0) & (weight <= 1))
    assert np.any((weight > 0) & (weight < 1))
    np.testing.assert_allclose(
        mixed_x, spectra[0] + weight[:, None] * (spectra[1] - spectra[0]), atol=1e-14
    )
    np.testing.assert_allclose(
        mixed_y, targets[0] + weight[:, None] * (targets[1] - targets[0]), atol=1e-14
    )
    np.testing.assert_array_equal(spectra, before_x)
    np.testing.assert_array_equal(targets, before_y)


def test_mixup_shares_convex_weights_between_spectra_and_targets():
    _check_mixup_uses_one_convex_weight_for_all_features_and_targets(
        roles.Mixup(alpha=2.0, seed=3)
    )


def test_local_mixup_shares_weights_between_single_neighbors():
    _check_mixup_uses_one_convex_weight_for_all_features_and_targets(
        roles.LocalMixup(alpha=2.0, k_neighbors=1, seed=107)
    )


def test_wavelength_shift_zero_and_invalid_range(spectra):
    method = roles.WavelengthShift(shift_lo=0, shift_hi=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        roles.WavelengthShift(shift_lo=1, shift_hi=-1, seed=107).augment(spectra)


def test_wavelength_stretch_unity_and_invalid_range(spectra):
    method = roles.WavelengthStretch(stretch_lo=1, stretch_hi=1, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        roles.WavelengthStretch(stretch_lo=0, stretch_hi=1, seed=107).augment(spectra)


def test_local_warp_zero_maximum_shift_is_identity(spectra):
    method = roles.LocalWarp(max_shift=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)


def test_fixed_scatter_simulation_applies_affine_spectrum(spectra):
    method = roles.ScatterSimMSC(a_low=0.25, a_high=0.25, b_low=2, b_high=2, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), 2 * spectra + 0.25)


@pytest.mark.parametrize("scope", ["sample", "batch"])
def test_batch_effect_zero_deviations_are_identity(spectra, scope):
    method = roles.BatchEffect(
        offset_std=0, slope_std=0, gain_std=0, variation_scope=scope, seed=107
    )
    np.testing.assert_array_equal(_augment(method, spectra), spectra)


def test_dead_band_zero_event_probability_is_identity(spectra):
    method = roles.DeadBand(probability=0, noise_std=10, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra), spectra)


def test_emsc_fixed_scale_offset_without_polynomial(spectra):
    axis = 1000.0 + np.arange(spectra.shape[1])
    method = roles.EMSCDistort(
        mult_low=2,
        mult_high=2,
        add_low=0.25,
        add_high=0.25,
        polynomial_strength=0,
        seed=107,
    )
    np.testing.assert_array_equal(
        _augment(method, spectra, axis=axis), 2 * spectra + 0.25
    )


def test_particle_size_with_both_effects_disabled_is_identity(spectra):
    axis = 1000.0 + np.arange(spectra.shape[1])
    method = roles.ParticleSize(
        size_effect_strength=0, include_path_length=False, seed=107
    )
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_temperature_zero_delta_is_identity(spectra):
    axis = np.linspace(1000.0, 2500.0, spectra.shape[1])
    method = roles.Temperature(temperature_delta=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_moisture_with_both_effects_disabled_is_identity(spectra):
    axis = np.linspace(1000.0, 2500.0, spectra.shape[1])
    method = roles.Moisture(enable_shift=False, enable_intensity=False, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_random_x_operator_applies_fixed_nonidentity_scalar(spectra):
    method = roles.RandomXOp(
        op_kind="subtract", operator_range_min=0.25, operator_range_max=0.25, seed=107
    )
    np.testing.assert_array_equal(_augment(method, spectra), spectra - 0.25)


def test_rotate_translate_zero_rotation_preserves_spectral_differences(spectra):
    method = roles.RotateTranslate(p_range=0, seed=107)
    actual = _augment(method, spectra)
    assert np.any(actual != spectra)
    np.testing.assert_allclose(
        np.diff(actual, axis=1), np.diff(spectra, axis=1), rtol=0, atol=4e-15
    )


def test_detector_rolloff_zero_effect_and_noise(spectra):
    axis = np.linspace(900.0, 2500.0, spectra.shape[1])
    method = roles.DetectorRolloff(
        effect_strength=0,
        noise_amplification=0,
        include_baseline_distortion=False,
        seed=107,
    )
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_combined_edge_artifacts_disabled_components(spectra):
    axis = np.linspace(900.0, 2500.0, spectra.shape[1])
    method = roles.EdgeArtifacts(
        detector_roll_off=False,
        stray_light=False,
        edge_curvature=False,
        truncated_peaks=False,
        seed=107,
    )
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_edge_curvature_zero_strength(spectra):
    axis = np.linspace(900.0, 2500.0, spectra.shape[1])
    method = roles.EdgeCurvature(curvature_strength=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_stray_light_zero_fraction_without_truncation(spectra):
    spectra /= 32
    method = roles.StrayLight(
        stray_light_fraction=0, include_peak_truncation=False, seed=107
    )
    np.testing.assert_allclose(_augment(method, spectra), spectra, rtol=0, atol=1e-15)


def test_truncated_peaks_zero_probability(spectra):
    axis = np.linspace(900.0, 2500.0, spectra.shape[1])
    method = roles.TruncatedPeak(peak_probability=0, seed=107)
    np.testing.assert_array_equal(_augment(method, spectra, axis=axis), spectra)


def test_spline_x_zero_displacement_preserves_affine_spectra(spectra):
    method = roles.SplineXPerturbations(
        perturbation_range_min=0, perturbation_range_max=0, seed=107
    )
    np.testing.assert_allclose(_augment(method, spectra), spectra, rtol=0, atol=1e-12)


def test_spline_y_zero_intensity_preserves_affine_spectra(spectra):
    method = roles.SplineYPerturbations(perturbation_intensity=0, seed=107)
    np.testing.assert_allclose(_augment(method, spectra), spectra, rtol=0, atol=1e-12)


def test_spline_x_simplification_uniform_knots_reproduce_affine_spectra(spectra):
    method = roles.SplineXSimplification(spline_points=8, uniform=True, seed=107)
    np.testing.assert_allclose(_augment(method, spectra), spectra, rtol=0, atol=1e-12)


def test_spline_curve_uniform_knots_reproduce_affine_spectra(spectra):
    method = roles.SplineCurveSimplification(spline_points=8, uniform=True, seed=107)
    np.testing.assert_allclose(_augment(method, spectra), spectra, rtol=0, atol=1e-12)


def test_spline_smoothing_preserves_constant_spectra(spectra):
    spectra[:] = np.array([4.0, 6.0, 8.0])[:, None]
    method = roles.SplineSmoothing(seed=107)
    np.testing.assert_allclose(_augment(method, spectra), spectra, rtol=0, atol=1e-12)


@pytest.mark.parametrize("descriptor", [
    pytest.param(entry, id=entry["method_id"]) for entry in roles.manifest()["methods"]
    if "augmenter" in entry["roles"]
])
def test_batch_dependent_is_declared_when_other_rows_change_a_row(descriptor):
    """Change every row but one, with the same seed: does the kept row change?"""
    rng = np.random.default_rng(5)
    grid = np.linspace(0, 1, 64)
    X = 1.0 + np.exp(-(((grid - rng.uniform(0.2, 0.8, (8, 1))) / 0.1) ** 2)) + 0.2 * grid
    y = rng.normal(size=8)
    inputs = descriptor["inputs"]
    axis = 1100.0 + 10.0 * np.arange(64) if inputs["axis"] != "none" else None

    def run(rows, seed):
        method = roles.method_class(descriptor["method_id"])(seed=seed)
        out = method.augment(rows, *([y] if inputs["y"] != "none" else []), axis=axis)
        return out[0] if isinstance(out, tuple) else out

    changed = False
    for seed in range(3):
        reference = run(X, seed)
        for kept in range(len(X)):
            other = 0.5 + 3.0 * X[::-1]
            other[kept] = X[kept]
            changed |= not np.array_equal(run(other, seed)[kept], reference[kept])
    assert changed == ("batch_dependent" in descriptor["capabilities"])
