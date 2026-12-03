# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent NumPy and SciPy reference operators for native augmentation."""

import numpy as np
import pytest
from n4m import roles
from scipy.interpolate import BSpline, CubicSpline, UnivariateSpline, make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import kstest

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
    _compare(
        roles.HeteroNoise(noise_base=0.13, noise_signal_dep=0.07, seed=SEED),
        x,
        expected,
    )


def test_multiplicative_noise_numpy(sample):
    x, rng = sample
    expected = x * (1 + 0.1 * rng.standard_normal((len(x), 1)))
    _compare(roles.MultiplicativeNoise(sigma_gain=0.1, seed=SEED), x, expected)


def test_path_length_numpy(sample):
    x, rng = sample
    gain = np.maximum(0.9, rng.normal(1, 0.5, (len(x), 1)))
    assert np.any(gain == 0.9)
    _compare(
        roles.PathLength(path_length_std=0.5, min_path_length=0.9, seed=SEED),
        x,
        gain * x,
    )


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
    expected = x + np.polynomial.polynomial.polyval(
        np.linspace(-1, 1, x.shape[1]), coef
    )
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
    _compare(
        roles.WavelengthShift(shift_lo=-2, shift_hi=5, seed=SEED),
        x,
        expected,
        axis=axis,
    )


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
    expected = _resample(
        x, axis, axis - _resample(shifts, knots, np.tile(axis, (len(x), 1)))
    )
    _compare(
        roles.LocalWarp(n_control_points=5, max_shift=2, seed=SEED),
        x,
        expected,
        axis=axis,
    )


def test_magnitude_warp_numpy(sample):
    x, rng = sample
    axis = np.arange(x.shape[1])
    knots = np.linspace(axis[0], axis[-1], 5)
    gains = rng.uniform(0.7, 1.2, (len(x), len(knots)))
    expected = x * _resample(gains, knots, np.tile(axis, (len(x), 1)))
    method = roles.MagnitudeWarp(
        n_control_points=5, gain_lo=0.7, gain_hi=1.2, seed=SEED
    )
    _compare(method, x, expected)


def test_gauss_jitter_scipy(sample):
    x, rng = sample
    sigmas = rng.uniform(0.8, 1.7, len(x))
    expected = np.stack(
        [
            gaussian_filter1d(row, sigma, radius=4, mode="mirror")
            for row, sigma in zip(x, sigmas)
        ]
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
    method = roles.ScatterSimMSC(
        a_low=-0.2, a_high=0.17, b_low=0.8, b_high=1.3, seed=SEED
    )
    _compare(method, x, offset + gain * x)


@pytest.mark.parametrize(
    "op_kind, op",
    [("add", np.add), ("subtract", np.subtract), ("multiply", np.multiply)],
)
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
        expected = np.stack(
            [np.interp(axis, axis[~mask], row[~mask]) for mask, row in zip(dropped, x)]
        )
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
            knots = np.unique(
                np.r_[0, rng.choice(axis, points, replace=False), axis[-1]]
            )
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
        displacement = np.interp(
            spline.t, anchors, rng.uniform(-0.2, 0.3, len(anchors))
        )
        expected.append(BSpline(spline.t + displacement, spline.c, spline.k)(axis))
    method = roles.SplineXPerturbations(
        perturbation_density=density,
        perturbation_range_min=-0.2,
        perturbation_range_max=0.3,
        seed=SEED,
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
    method = roles.SplineYPerturbations(
        spline_points=7, perturbation_intensity=intensity, seed=SEED
    )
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
        offset_std=0.2,
        slope_std=0.3,
        gain_std=0.1,
        variation_scope=scope,
        seed=SEED,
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
        row[positions] += height[: len(positions)]
    method = roles.SpikeNoise(
        n_spikes_min=1,
        n_spikes_max=6,
        amplitude_min=-0.2,
        amplitude_max=0.7,
        seed=SEED,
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
    return (
        np.maximum(centers - half_width, 0),
        np.minimum(centers + half_width, spectra.shape[1]),
    )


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
    method = roles.BandMask(
        n_bands_lo=1, n_bands_hi=3, bw_lo=5, bw_hi=12, mode=mode, seed=SEED
    )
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
        n_bands=3,
        bw_lo=5,
        bw_hi=12,
        gain_lo=0.7,
        gain_hi=1.4,
        offset_lo=-0.2,
        offset_hi=0.5,
        seed=SEED,
    )
    _compare(method, x, expected)


def test_local_clip_numpy(sample):
    x, rng = sample
    starts, ends = _regions(rng, x, 3, 5, 12)
    expected = x.copy()
    for row, a, b in zip(expected, starts, ends):
        for start, end in zip(a, b):
            segment = row[start:end]
            row[start:end] = np.minimum(
                segment, np.quantile(segment, 0.9, method="linear")
            )
    _compare(
        roles.LocalClip(n_regions=3, width_lo=5, width_hi=12, seed=SEED), x, expected
    )


def _gaussian(axis, center, width):
    return np.exp(-0.5 * np.square((axis - center) / width))


@pytest.fixture
def instrument_sample(sample):
    x, rng = sample
    return np.abs(x) + 0.02, rng, np.linspace(850, 2450, x.shape[1])


def _detector_rolloff(x, rng, axis, strength, noise):
    outside = np.maximum(1000 - axis, axis - 1600).clip(min=0)
    sensitivity = 0.3 + 0.7 * np.exp(-0.008 * strength * outside)
    baseline = 0.01 * strength * (1 - sensitivity)
    return x + baseline + noise * rng.standard_normal(x.shape) * (1 / sensitivity - 1)


def test_detector_rolloff_model(instrument_sample):
    x, rng, axis = instrument_sample
    strength = 1.3
    method = roles.DetectorRolloff(
        detector_model="ingaas_standard",
        effect_strength=strength,
        noise_amplification=0.04,
        include_baseline_distortion=True,
        seed=SEED,
    )
    _compare(method, x, _detector_rolloff(x, rng, axis, strength, 0.04), axis=axis)


@pytest.mark.parametrize("kind, sign", [("smile", 1), ("frown", -1)])
def test_edge_curvature_model(instrument_sample, kind, sign):
    x, rng, axis = instrument_sample
    shape = np.abs((axis - axis[0]) / np.ptp(axis) - 0.5) ** 3.2
    strength = 0.2
    expected = x + shape * (sign * 2 * strength * rng.normal(1, 0.1, (len(x), 1)))
    method = roles.EdgeCurvature(
        curvature_strength=strength,
        curvature_type=kind,
        edge_focus=0.6,
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


def _stray_light(x, rng, fraction, enhancement, edge_width, truncate):
    edge_channels = int(x.shape[1] * edge_width)
    profile = np.full(x.shape[1], fraction)
    edge = 1 + (enhancement - 1) * expit(np.linspace(2.5, -2.5, edge_channels))
    profile[:edge_channels] *= edge
    profile[-edge_channels:] *= (
        edge[::-1] if edge_channels > 1 else 1 + (enhancement - 1) * expit(-2.5)
    )
    stray = np.clip(profile * rng.normal(1, 0.1, x.shape), 0, 0.1)
    transmittance = np.clip(10**-x, 1e-10, 1)
    expected = -np.log10((transmittance + stray) / (1 + stray))
    if truncate:
        expected *= 1 - 0.05 * np.clip(x - 1.5, 0, 2)
    return expected


@pytest.mark.parametrize("truncate", [False, True])
def test_stray_light_model(instrument_sample, truncate):
    x, rng, _ = instrument_sample
    method = roles.StrayLight(
        stray_light_fraction=0.035,
        edge_enhancement=3.0,
        edge_width=0.25,
        include_peak_truncation=truncate,
        seed=SEED,
    )
    _compare(method, x, _stray_light(x, rng, 0.035, 3.0, 0.25, truncate))


@pytest.mark.parametrize("edges", [(True, False), (False, True), (True, True)])
def test_truncated_peak_model(instrument_sample, edges):
    x, rng, axis = instrument_sample
    expected = x.copy()
    for row in expected:
        for edge, sign, enabled in zip(axis[[0, -1]], (-1, 1), edges):
            if enabled and rng.random() < 0.8:
                height = rng.uniform(0.06, 0.17)
                width = rng.uniform(55, 110)
                peak = edge + sign * width * rng.uniform(0.5, 1.5)
                row += height * _gaussian(axis, peak, width)
    method = roles.TruncatedPeak(
        peak_probability=0.8,
        amplitude_min=0.06,
        amplitude_max=0.17,
        width_min=55,
        width_max=110,
        left_edge=edges[0],
        right_edge=edges[1],
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


def test_edge_artifacts_composition(instrument_sample):
    x, rng, axis = instrument_sample
    detector_seed, stray_seed = rng.integers(0, 2**31, 2)
    strength = 1.4
    expected = _stray_light(
        x,
        np.random.default_rng(stray_seed),
        0.001 * strength,
        2.0,
        0.1,
        True,
    )
    expected = _detector_rolloff(
        expected, np.random.default_rng(detector_seed), axis, strength, 0.02
    )
    method = roles.EdgeArtifacts(
        detector_model="ingaas_standard",
        overall_strength=strength,
        detector_roll_off=True,
        stray_light=True,
        edge_curvature=False,
        truncated_peaks=False,
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


@pytest.mark.parametrize(
    "shift, intensity", [(True, True), (True, False), (False, True)]
)
def test_moisture_model(instrument_sample, shift, intensity):
    x, rng, axis = instrument_sample
    activity = np.clip(0.7 + rng.uniform(-0.15, 0.4, len(x)), 0, 1)
    bound = 1 - 0.35 * expit(8 * (activity - 0.5))
    expected = x.copy()
    if shift:
        for i, fraction in enumerate(bound):
            first = axis + 13 * fraction * _gaussian(axis, 1435, 50)
            second = axis + 10.4 * fraction * _gaussian(axis, 1930, 40)
            expected[i] = np.interp(axis, second, np.interp(axis, first, x[i]))
    if intensity:
        bands = _gaussian(axis, 1435, 40) + _gaussian(axis, 1930, 35)
        expected += 0.08 * bands * np.abs(expected.mean(axis=1, keepdims=True))
    method = roles.Moisture(
        use_aw_range=True,
        aw_low=-0.15,
        aw_high=0.4,
        reference_water_activity=0.7,
        free_water_fraction=0.35,
        bound_water_shift=13,
        moisture_content=0.18,
        enable_shift=shift,
        enable_intensity=intensity,
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


@pytest.mark.parametrize("delta", [-80, 120])
def test_temperature_model(instrument_sample, delta):
    x, _, axis = instrument_sample
    # Uniform coefficients are the mean of the six declared band coefficients.
    shift, intensity, broadening = np.array([-1.4, -0.008, 0.0063]) / 6
    expected = _resample(x, axis, np.tile(axis - shift * delta, (len(x), 1)))
    expected *= 1 + intensity * delta
    sigma = 5 * broadening * delta
    if sigma > 0.1:
        expected = gaussian_filter1d(expected, sigma, mode="reflect")
    method = roles.Temperature(
        temperature_delta=delta,
        region_specific=False,
        enable_shift=True,
        enable_intensity=True,
        enable_broadening=True,
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


@pytest.mark.parametrize("scope", ["batch", "sample"])
def test_dead_band_numpy(instrument_sample, scope):
    x, rng, _ = instrument_sample
    expected = x.copy()
    groups = [expected] if scope == "batch" else [row[None, :] for row in expected]
    for group in groups:
        if rng.random() < 0.85:
            for _ in range(2):
                width = rng.integers(4, 8)
                start = rng.integers(0, x.shape[1] - width)
                group[:, start : start + width] = rng.normal(
                    0, 0.08, (len(group), width)
                )
    method = roles.DeadBand(
        n_bands=2,
        width_low=4,
        width_high=7,
        noise_std=0.08,
        probability=0.85,
        variation_scope=scope,
        seed=SEED,
    )
    _compare(method, x, expected)


def test_emsc_distort_model(instrument_sample):
    x, rng, axis = instrument_sample
    draws = rng.standard_normal((len(x), 5)).T
    gain = np.clip(1.05 + 0.175 * draws[0], 0.7, 1.4)
    corr = 0.55
    offset = np.clip(
        0.1 + 0.15 * (np.sqrt(1 - corr**2) * draws[1] - corr * (gain - 1) / 0.175),
        -0.2,
        0.4,
    )
    polynomial = np.vstack(
        [offset, draws[2:] * (0.12 / np.sqrt(np.arange(1, 4)))[:, None]]
    )
    expected = gain[:, None] * x + np.polynomial.polynomial.polyval(
        2 * (axis - axis.min()) / np.ptp(axis) - 1,
        polynomial,
    )
    method = roles.EMSCDistort(
        mult_low=0.7,
        mult_high=1.4,
        add_low=-0.2,
        add_high=0.4,
        polynomial_order=3,
        polynomial_strength=0.12,
        correlation=corr,
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


@pytest.mark.parametrize("path_length", [False, True])
def test_particle_size_model(instrument_sample, path_length):
    x, rng, axis = instrument_sample
    ratio = rng.uniform(40, 130, (len(x), 1)) / 65
    wavelength_gain = (axis / 1500) ** -2.3
    scatter = 0.3 * (ratio**-0.5 - 1) * (wavelength_gain - wavelength_gain.mean())
    expected = x + scatter
    if path_length:
        expected *= np.clip(1 + 0.32 * np.log(ratio), 0.7, 1.5)
    expected += gaussian_filter1d(rng.normal(0, 0.0015, x.shape), 3, mode="reflect")
    method = roles.ParticleSize(
        use_size_range=True,
        size_range_low_um=40,
        size_range_high_um=130,
        reference_size_um=65,
        wavelength_exponent=2.3,
        size_effect_strength=0.3,
        include_path_length=path_length,
        path_length_sensitivity=0.32,
        seed=SEED,
    )
    _compare(method, x, expected, axis=axis)


def _check_mixup_law(local_neighbors):
    # Identity targets reveal both partner identity and the shared mixing weight.
    rng = np.random.default_rng(921)
    x = rng.normal(size=(53, 11)) * np.geomspace(1, 4, 53)[:, None]
    y = np.eye(len(x))
    indices = np.arange(len(x))
    nearest = np.argsort(cdist(x, x, metric="sqeuclidean"), axis=1)[:, 1:]
    alpha = 1.8
    weights = []
    for seed in range(16):
        if local_neighbors:
            method = roles.LocalMixup(
                alpha=alpha, k_neighbors=local_neighbors, seed=seed
            )
        else:
            method = roles.Mixup(alpha=alpha, seed=seed)
        mixed_x, mixed_y = method.augment(x, y)
        own_weight = mixed_y[indices, indices]
        partner = np.argmax(mixed_y - own_weight[:, None] * y, axis=1)
        partner[own_weight == 1] = indices[own_weight == 1]
        assert np.all((0 <= own_weight) & (own_weight <= 1))
        if local_neighbors:
            assert np.all(
                (nearest[:, :local_neighbors] == partner[:, None]).any(axis=1)
            )
        else:
            np.testing.assert_array_equal(np.sort(partner), indices)
        w = own_weight[:, None]
        np.testing.assert_allclose(
            mixed_x, w * x + (1 - w) * x[partner], rtol=2e-13, atol=2e-12
        )
        np.testing.assert_allclose(
            mixed_y, w * y + (1 - w) * y[partner], rtol=2e-13, atol=2e-12
        )
        weights.extend(own_weight[partner != indices])
    assert len(weights) > 800
    # Compare against the theoretical symmetric beta law instead of forcing
    # a library-specific sequence of floating-point rejection samples.
    assert kstest(weights, "beta", args=(alpha, alpha)).statistic < 0.075


def test_mixup_paper_law():
    _check_mixup_law(local_neighbors=None)


@pytest.mark.parametrize("neighbors", [2, 5])
def test_local_mixup_neighbor_law(neighbors):
    _check_mixup_law(local_neighbors=neighbors)
