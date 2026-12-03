# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent NumPy and SciPy reference operators for native augmentation."""

import numpy as np
import pytest
from n4m import roles
from scipy.interpolate import BSpline, CubicSpline, UnivariateSpline, make_interp_spline
from scipy.ndimage import gaussian_filter1d

SEED = 107


@pytest.fixture(params=[(3, 32, "F"), (7, 17, "C")])
def sample(request):
    rows, cols, order = request.param
    x = np.arange(cols, dtype=float)
    spectra = np.sin(x / 2.5) + np.arange(rows)[:, None] * np.cos(x / 4) + x / 10
    spectra[0] = -0.5
    spectra[-1, ::4] = 0
    return spectra.copy(order=order), np.random.Generator(np.random.PCG64(SEED))


def _compare(method, spectra, expected, **kwargs):
    before = spectra.copy()
    actual = method.augment(spectra, **kwargs)
    assert np.any(np.abs(expected - spectra) > 1e-8)
    np.testing.assert_array_equal(spectra, before)
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=2e-13)


def test_gaussian_noise_numpy(sample):
    x, rng = sample
    expected = x + 0.19 * x.std(axis=1, keepdims=True) * rng.standard_normal(x.shape)
    _compare(roles.GaussianNoise(sigma=0.19, seed=SEED), x, expected)


def test_hetero_noise_numpy(sample):
    x, rng = sample
    expected = x + (0.13 + 0.07 * np.abs(x)) * rng.standard_normal(x.shape)
    _compare(roles.HeteroNoise(noise_base=0.13, noise_signal_dep=0.07, seed=SEED), x, expected)


def test_multiplicative_noise_numpy(sample):
    x, rng = sample
    expected = x * (1 + 0.1 * rng.standard_normal((len(x), 1)))
    _compare(roles.MultiplicativeNoise(sigma_gain=0.1, seed=SEED), x, expected)


def test_path_length_numpy(sample):
    x, rng = sample
    gain = np.maximum(0.9, rng.normal(1, 0.5, (len(x), 1)))
    assert np.any(gain == 0.9)
    _compare(roles.PathLength(path_length_std=0.5, min_path_length=0.9, seed=SEED), x, gain * x)


def test_linear_drift_numpy(sample):
    x, rng = sample
    axis = np.arange(x.shape[1], dtype=float)
    offset = rng.uniform(-0.2, 0.5, (len(x), 1))
    slope = rng.uniform(-0.13, 0.02, (len(x), 1))
    method = roles.LinearDrift(
        offset_min=-0.2, offset_max=0.5, slope_min=-0.13, slope_max=0.02, seed=SEED
    )
    _compare(method, x, x + offset + slope * (axis - axis.mean()))


def test_poly_drift_numpy(sample):
    x, rng = sample
    lo, hi = (-0.3, -0.7, 0.1, -0.2), (0.2, -0.1, 0.5, 0.3)
    coef = rng.uniform(np.array(lo)[:, None], np.array(hi)[:, None], (len(lo), len(x)))
    expected = x + np.polynomial.polynomial.polyval(np.linspace(-1, 1, x.shape[1]), coef)
    _compare(roles.PolyDrift(coeff_min=lo, coeff_max=hi, seed=SEED), x, expected)


@pytest.fixture
def axis_sample(sample):
    x, rng = sample
    axis = 900 + np.linspace(0, 27, x.shape[1]) ** 1.3
    return x, rng, axis


def _resample(spectra, axis, query):
    return np.stack([np.interp(grid, axis, row) for grid, row in zip(query, spectra)])


def test_wavelength_shift_numpy(axis_sample):
    x, rng, axis = axis_sample
    shift = rng.uniform(-2, 5, (len(x), 1))
    expected = _resample(x, axis, axis - shift)
    _compare(roles.WavelengthShift(shift_lo=-2, shift_hi=5, seed=SEED), x, expected, axis=axis)


def test_wavelength_stretch_numpy(axis_sample):
    x, rng, axis = axis_sample
    center = axis.mean()
    scale = rng.uniform(0.8, 1.3, (len(x), 1))
    expected = _resample(x, axis, center + (axis - center) / scale)
    method = roles.WavelengthStretch(stretch_lo=0.8, stretch_hi=1.3, seed=SEED)
    _compare(method, x, expected, axis=axis)


def test_local_warp_numpy(axis_sample):
    x, rng, axis = axis_sample
    knots = np.linspace(axis[0], axis[-1], 5)
    shifts = rng.uniform(-2, 2, (len(x), len(knots)))
    expected = _resample(x, axis, axis - _resample(shifts, knots, np.tile(axis, (len(x), 1))))
    _compare(roles.LocalWarp(n_control_points=5, max_shift=2, seed=SEED), x, expected, axis=axis)


def test_magnitude_warp_numpy(sample):
    x, rng = sample
    axis = np.arange(x.shape[1])
    knots = np.linspace(axis[0], axis[-1], 5)
    gains = rng.uniform(0.7, 1.2, (len(x), len(knots)))
    expected = x * _resample(gains, knots, np.tile(axis, (len(x), 1)))
    method = roles.MagnitudeWarp(n_control_points=5, gain_lo=0.7, gain_hi=1.2, seed=SEED)
    _compare(method, x, expected)


def test_gauss_jitter_scipy(sample):
    x, rng = sample
    sigmas = rng.uniform(0.8, 1.7, len(x))
    expected = np.stack(
        [gaussian_filter1d(row, sigma, radius=4, mode="mirror") for row, sigma in zip(x, sigmas)]
    )
    method = roles.GaussJitter(sigma_lo=0.8, sigma_hi=1.7, kernel_width=9, seed=SEED)
    _compare(method, x, expected)


def test_unsharp_mask_scipy(sample):
    x, rng = sample
    amount = rng.uniform(0.3, 0.9, (len(x), 1))
    smooth = gaussian_filter1d(x, 1.4, radius=4, mode="reflect")
    method = roles.UnsharpMask(
        amount_lo=0.3, amount_hi=0.9, sigma=1.4, kernel_width=9, seed=SEED
    )
    _compare(method, x, x + amount * (x - smooth))


def test_scatter_sim_msc_numpy(sample):
    x, rng = sample
    offset = rng.uniform(-0.2, 0.17, (len(x), 1))
    gain = rng.uniform(0.8, 1.3, (len(x), 1))
    method = roles.ScatterSimMSC(a_low=-0.2, a_high=0.17, b_low=0.8, b_high=1.3, seed=SEED)
    _compare(method, x, offset + gain * x)


@pytest.mark.parametrize("op_kind, op", [("add", np.add), ("subtract", np.subtract), ("multiply", np.multiply)])
def test_random_x_op_numpy(sample, op_kind, op):
    x, rng = sample
    method = roles.RandomXOp(
        op_kind=op_kind, operator_range_min=0.2, operator_range_max=1.3, seed=SEED
    )
    _compare(method, x, op(x, rng.uniform(0.2, 1.3, x.shape)))


def test_rotate_translate_numpy(sample):
    x, rng = sample
    axis = np.linspace(0, 1, x.shape[1])
    left, right = rng.uniform(-0.12, 0.12, (2, len(x), 1))
    pivot, height = rng.random((2, len(x), 1))
    dx = axis - pivot
    direction = np.where(dx <= 0, left, right)
    intercept = height * np.maximum(0, x.max(axis=1, keepdims=True) / 3)
    expected = x + (intercept + direction * dx) * x.std(axis=1, keepdims=True)
    _compare(roles.RotateTranslate(p_range=0.6, y_factor=3, seed=SEED), x, expected)


@pytest.mark.parametrize("mode", ["zero", "interp"])
def test_channel_dropout_numpy(sample, mode):
    x, rng = sample
    dropped = rng.random(x.shape) < 0.3
    expected = np.where(dropped, 0, x)
    if mode == "interp":
        axis = np.arange(x.shape[1])
        expected = np.stack([np.interp(axis, axis[~mask], row[~mask]) for mask, row in zip(dropped, x)])
    _compare(roles.ChannelDropout(dropout_prob=0.3, mode=mode, seed=SEED), x, expected)


def _spline_simplification_reference(sample, constructor, uniform):
    x, rng = sample
    axis = np.arange(x.shape[1])
    points = 6
    expected = []
    for row in x:
        if uniform:
            knots = np.linspace(0, axis[-1], points).astype(int)
        else:
            knots = np.unique(np.r_[0, rng.choice(axis, points, replace=False), axis[-1]])
        expected.append(CubicSpline(knots, row[knots])(axis))
    _compare(constructor(spline_points=points, uniform=uniform, seed=SEED), x, expected)


@pytest.mark.parametrize("uniform", [True, False])
def test_spline_curve_simplification_scipy(sample, uniform):
    _spline_simplification_reference(sample, roles.SplineCurveSimplification, uniform)


@pytest.mark.parametrize("uniform", [True, False])
def test_spline_x_simplification_scipy(sample, uniform):
    _spline_simplification_reference(sample, roles.SplineXSimplification, uniform)


def test_spline_smoothing_scipy(sample):
    x, _ = sample
    axis = np.arange(x.shape[1])
    expected = [UnivariateSpline(axis, row, k=3, s=1 / len(axis))(axis) for row in x]
    _compare(roles.SplineSmoothing(seed=SEED), x, expected)


def test_spline_x_perturbations_scipy(sample):
    x, rng = sample
    axis = np.arange(x.shape[1])
    density = 0.21
    anchors = np.linspace(0, axis[-1], max(2, round((len(axis) + 4) * density)))
    expected = []
    for row in x:
        spline = make_interp_spline(axis, row)
        displacement = np.interp(spline.t, anchors, rng.uniform(-0.2, 0.3, len(anchors)))
        expected.append(BSpline(spline.t + displacement, spline.c, spline.k)(axis))
    method = roles.SplineXPerturbations(
        perturbation_density=density, perturbation_range_min=-0.2,
        perturbation_range_max=0.3, seed=SEED,
    )
    _compare(method, x, expected)


def test_spline_y_perturbations_scipy(sample):
    x, rng = sample
    axis = np.arange(x.shape[1])
    intensity = 0.08
    variation = x.max() * intensity
    baseline = rng.uniform(-variation, variation)
    anchors = np.linspace(0, len(axis), 7)
    values = baseline + rng.uniform(-variation, variation, (len(x), len(anchors)))
    expected = x + CubicSpline(anchors, values, axis=1)(axis)
    method = roles.SplineYPerturbations(spline_points=7, perturbation_intensity=intensity, seed=SEED)
    _compare(method, x, expected)


@pytest.mark.parametrize("scope", ["batch", "sample"])
def test_batch_effect_numpy(sample, scope):
    x, rng = sample
    axis = np.arange(x.shape[1])
    size = (len(x) if scope == "sample" else 1, 1)
    offset = rng.normal(0, 0.2, size)
    slope = rng.normal(0, 0.3, size)
    gain = rng.normal(1, 0.1, size)
    expected = x * gain + offset + slope * (axis - axis.mean()) / (np.ptp(axis) + 1e-10)
    method = roles.BatchEffect(
        offset_std=0.2, slope_std=0.3, gain_std=0.1, variation_scope=scope, seed=SEED,
    )
    _compare(method, x, expected)


def test_spike_noise_numpy(sample):
    x, rng = sample
    counts = rng.integers(1, 7, len(x))
    channels = rng.integers(0, x.shape[1], (len(x), 6))
    heights = rng.uniform(-0.2, 0.7, channels.shape)
    expected = x.copy()
    for row, count, candidate, height in zip(expected, counts, channels, heights):
        positions = np.unique(candidate[:count])
        row[positions] += height[:len(positions)]
    method = roles.SpikeNoise(
        n_spikes_min=1, n_spikes_max=6, amplitude_min=-0.2, amplitude_max=0.7, seed=SEED,
    )
    _compare(method, x, expected)


def _integer_block(rng, low, high, shape):
    # The region operators start each parameter block on a fresh uint64 word.
    result = rng.integers(low, high, shape)
    state = rng.bit_generator.state
    state["has_uint32"] = 0
    rng.bit_generator.state = state
    return result


def _regions(rng, spectra, count, low, high):
    shape = (len(spectra), count)
    centers = _integer_block(rng, 0, spectra.shape[1], shape)
    half_width = _integer_block(rng, low, high, shape) // 2
    return (np.maximum(centers - half_width, 0), np.minimum(centers + half_width, spectra.shape[1]))


@pytest.mark.parametrize("mode", ["zero", "interp"])
def test_band_mask_numpy(sample, mode):
    x, rng = sample
    counts = _integer_block(rng, 1, 4, len(x))
    starts, ends = _regions(rng, x, 3, 5, 12)
    expected = x.copy()
    for row, count, row_starts, row_ends in zip(expected, counts, starts, ends):
        for start, end in zip(row_starts[:count], row_ends[:count]):
            if mode == "zero":
                row[start:end] = 0
            else:
                boundary = row[[max(start - 1, 0), min(end, len(row) - 1)]]
                row[start:end] = np.linspace(*boundary, end - start + 2)[1:-1]
    method = roles.BandMask(n_bands_lo=1, n_bands_hi=3, bw_lo=5, bw_hi=12, mode=mode, seed=SEED)
    _compare(method, x, expected)


def test_band_perturb_numpy(sample):
    x, rng = sample
    starts, ends = _regions(rng, x, 3, 5, 12)
    gains = rng.uniform(0.7, 1.4, starts.shape)
    offsets = rng.uniform(-0.2, 0.5, starts.shape)
    expected = x.copy()
    for row, a, b, g, o in zip(expected, starts, ends, gains, offsets):
        for start, end, gain, offset in zip(a, b, g, o):
            row[start:end] = gain * row[start:end] + offset
    method = roles.BandPerturb(
        n_bands=3, bw_lo=5, bw_hi=12, gain_lo=0.7, gain_hi=1.4,
        offset_lo=-0.2, offset_hi=0.5, seed=SEED,
    )
    _compare(method, x, expected)


def test_local_clip_numpy(sample):
    x, rng = sample
    starts, ends = _regions(rng, x, 3, 5, 12)
    expected = x.copy()
    for row, a, b in zip(expected, starts, ends):
        for start, end in zip(a, b):
            segment = row[start:end]
            row[start:end] = np.minimum(segment, np.quantile(segment, 0.9, method="linear"))
    _compare(roles.LocalClip(n_regions=3, width_lo=5, width_hi=12, seed=SEED), x, expected)
