# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Test documented boundaries and structural properties without an RNG oracle."""

import numpy as np
import pytest
from n4m import roles


@pytest.fixture
def spectra():
    return (5.0 + np.arange(96).reshape(3, 32) / 8).copy(order="F")


def _augment(method, spectra):
    before = spectra.copy()
    result = method.augment(spectra)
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
