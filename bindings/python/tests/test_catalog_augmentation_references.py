# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent NumPy and SciPy reference operators for native augmentation."""

import json

import numpy as np
import pytest
from n4m import roles
from scipy import __version__ as scipy_version
from scipy.interpolate import BSpline, CubicSpline, UnivariateSpline, make_interp_spline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.special import expit
from scipy.stats import kstest

SEED = 107
ABSOLUTE_TOLERANCE = 2e-12
RELATIVE_TOLERANCE = 2e-13


@pytest.fixture(params=[(3, 32, "F"), (7, 17, "C")])
def sample(request):
    rows, cols, order = request.param
    x = np.arange(cols, dtype=float)
    spectra = np.sin(x / 2.5) + np.arange(rows)[:, None] * np.cos(x / 4) + x / 10
    spectra[0] = -0.5
    spectra[-1, ::4] = 0
    return spectra.copy(order=order), np.random.Generator(np.random.PCG64(SEED))


def _case(label, spectra, reference, versions, seed, metrics):
    return json.dumps(
        {
            "label": label,
            "shape": list(spectra.shape),
            "seed": seed,
            "reference": {"name": reference, "language": "Python", "version": versions},
            "metrics": [
                {"name": name, "value": float(value), "tolerance": float(tolerance)}
                for name, value, tolerance in metrics
            ],
        },
        allow_nan=False,
    )


@pytest.fixture
def compare(request, record_property):
    def compare_arrays(method, spectra, expected, *, scipy_reference=None, **kwargs):
        before = spectra.copy()
        expected = np.asarray(expected)
        actual = method.augment(spectra, **kwargs)
        assert actual.shape == expected.shape
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        delta = np.abs(actual - expected)
        allowed = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(expected)
        mutations = np.count_nonzero(spectra != before)
        reference = "NumPy PCG64 and independent augmentation equations"
        versions = f"NumPy {np.__version__}"
        if scipy_reference:
            reference += f" with {scipy_reference}"
            versions += f", SciPy {scipy_version}"
        layout = "column-major" if spectra.flags.f_contiguous else "row-major"
        case_id = request.node.callspec.id
        record_property(
            "n4m_case",
            _case(
                f"{type(method).__name__} ({layout}, {case_id})",
                spectra,
                reference,
                versions,
                SEED,
                [
                    ("max. absolute spectrum error", delta.max(), allowed.max()),
                    (
                        "max. fraction of elementwise tolerance",
                        (delta / allowed).max(),
                        1,
                    ),
                    ("changed input values", mutations, 0),
                ],
            ),
        )
        assert np.any(np.abs(expected - before) > 1e-8)
        np.testing.assert_array_equal(spectra, before)
        np.testing.assert_allclose(
            actual, expected, atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE
        )

    return compare_arrays


def test_gaussian_noise_numpy(sample, compare):
    x, rng = sample
    expected = x + 0.19 * x.std(axis=1, keepdims=True) * rng.standard_normal(x.shape)
    compare(roles.GaussianNoise(sigma=0.19, seed=SEED), x, expected)


def test_hetero_noise_numpy(sample, compare):
    x, rng = sample
    expected = x + (0.13 + 0.07 * np.abs(x)) * rng.standard_normal(x.shape)
    compare(
        roles.HeteroNoise(noise_base=0.13, noise_signal_dep=0.07, seed=SEED),
        x,
        expected,
    )


def test_multiplicative_noise_numpy(sample, compare):
    x, rng = sample
    expected = x * (1 + 0.1 * rng.standard_normal((len(x), 1)))
    compare(roles.MultiplicativeNoise(sigma_gain=0.1, seed=SEED), x, expected)


def test_path_length_numpy(sample, compare):
    x, rng = sample
    gain = np.maximum(0.9, rng.normal(1, 0.5, (len(x), 1)))
    assert np.any(gain == 0.9)
    compare(
        roles.PathLength(path_length_std=0.5, min_path_length=0.9, seed=SEED),
        x,
        gain * x,
    )


def test_linear_drift_numpy(sample, compare):
    x, rng = sample
    axis = np.arange(x.shape[1], dtype=float)
    offset = rng.uniform(-0.2, 0.5, (len(x), 1))
    slope = rng.uniform(-0.13, 0.02, (len(x), 1))
    method = roles.LinearDrift(
        offset_min=-0.2, offset_max=0.5, slope_min=-0.13, slope_max=0.02, seed=SEED
    )
    compare(method, x, x + offset + slope * (axis - axis.mean()))


def test_poly_drift_numpy(sample, compare):
    x, rng = sample
    lo, hi = (-0.3, -0.7, 0.1, -0.2), (0.2, -0.1, 0.5, 0.3)
    coef = rng.uniform(np.array(lo)[:, None], np.array(hi)[:, None], (len(lo), len(x)))
    expected = x + np.polynomial.polynomial.polyval(
        np.linspace(-1, 1, x.shape[1]), coef
    )
    compare(roles.PolyDrift(coeff_min=lo, coeff_max=hi, seed=SEED), x, expected)


@pytest.mark.parametrize("name", ["LinearDrift", "PolyDrift", "BatchEffect"])
def test_drift_on_a_descending_axis_numpy(sample, name):
    """Wavenumbers in the order of FT-NIR files, from 10000 to 4000 cm-1."""
    x, rng = sample
    n = len(x)
    axis = 1e4 - 6000 * np.linspace(0, 1, x.shape[1]) ** 1.2
    if name == "LinearDrift":
        params = dict(offset_min=-0.2, offset_max=0.5, slope_min=-1e-3, slope_max=2e-3)
        offset, slope = rng.uniform(-0.2, 0.5, (n, 1)), rng.uniform(-1e-3, 2e-3, (n, 1))
        expected = x + offset + slope * (axis - axis.mean())
    elif name == "PolyDrift":
        lo, hi = (-0.3, -0.7, 0.1), (0.2, -0.1, 0.5)
        params = dict(coeff_min=lo, coeff_max=hi)
        coef = rng.uniform(np.array(lo)[:, None], np.array(hi)[:, None], (3, n))
        position = -1 + 2 * (axis - axis.min()) / np.ptp(axis)
        expected = x + np.polynomial.polynomial.polyval(position, coef)
    else:
        params = dict(offset_std=0.2, slope_std=0.3, gain_std=0.1, variation_scope="sample")
        offset, slope = rng.normal(0, 0.2, (n, 1)), rng.normal(0, 0.3, (n, 1))
        gain = rng.normal(1, 0.1, (n, 1))
        expected = x * gain + offset + slope * (axis - axis.mean()) / (np.ptp(axis) + 1e-10)
    method = getattr(roles, name)(**params, seed=SEED)
    np.testing.assert_allclose(method.run(x, axis=axis)["X"], expected, rtol=1e-10, atol=1e-12)
    axis[3] = axis[4]
    with pytest.raises(Exception, match="axis" if name != "PolyDrift" else "INVALID_ARGUMENT"):
        method.run(x, axis=axis)


@pytest.fixture
def axis_sample(sample):
    x, rng = sample
    axis = 900 + np.linspace(0, 27, x.shape[1]) ** 1.3
    return x, rng, axis


def _resample(spectra, axis, query):
    return np.stack([np.interp(grid, axis, row) for grid, row in zip(query, spectra)])


def test_wavelength_shift_numpy(axis_sample, compare):
    x, rng, axis = axis_sample
    shift = rng.uniform(-2, 5, (len(x), 1))
    expected = _resample(x, axis, axis - shift)
    compare(
        roles.WavelengthShift(shift_lo=-2, shift_hi=5, seed=SEED),
        x,
        expected,
        axis=axis,
    )


def test_wavelength_stretch_numpy(axis_sample, compare):
    x, rng, axis = axis_sample
    center = axis.mean()
    scale = rng.uniform(0.8, 1.3, (len(x), 1))
    expected = _resample(x, axis, center + (axis - center) / scale)
    method = roles.WavelengthStretch(stretch_lo=0.8, stretch_hi=1.3, seed=SEED)
    compare(method, x, expected, axis=axis)


def test_local_warp_numpy(axis_sample, compare):
    x, rng, axis = axis_sample
    knots = np.linspace(axis[0], axis[-1], 5)
    shifts = rng.uniform(-2, 2, (len(x), len(knots)))
    expected = _resample(
        x, axis, axis - _resample(shifts, knots, np.tile(axis, (len(x), 1)))
    )
    compare(
        roles.LocalWarp(n_control_points=5, max_shift=2, seed=SEED),
        x,
        expected,
        axis=axis,
    )


def test_magnitude_warp_numpy(sample, compare):
    x, rng = sample
    axis = np.arange(x.shape[1])
    knots = np.linspace(axis[0], axis[-1], 5)
    gains = rng.uniform(0.7, 1.2, (len(x), len(knots)))
    expected = x * _resample(gains, knots, np.tile(axis, (len(x), 1)))
    method = roles.MagnitudeWarp(
        n_control_points=5, gain_lo=0.7, gain_hi=1.2, seed=SEED
    )
    compare(method, x, expected)


@pytest.mark.parametrize("name", ["WavelengthShift", "WavelengthStretch", "LocalWarp", "MagnitudeWarp"])
def test_warp_on_a_descending_axis_numpy(sample, name):
    """The formulas of a rising axis; np.interp reads the falling tables from their end."""
    x, rng = sample
    n = len(x)
    axis = 1e4 - 6000 * np.linspace(0, 1, x.shape[1]) ** 1.2

    def falling(rows, table, query):
        return _resample(rows[:, ::-1], table[::-1], query)

    knots, same = np.linspace(axis[0], axis[-1], 5), np.tile(axis, (n, 1))
    if name == "WavelengthShift":
        params = dict(shift_lo=-90, shift_hi=200)
        expected = falling(x, axis, axis - rng.uniform(-90, 200, (n, 1)))
    elif name == "WavelengthStretch":
        params = dict(stretch_lo=0.8, stretch_hi=1.3)
        expected = falling(x, axis, axis.mean() + (axis - axis.mean()) / rng.uniform(0.8, 1.3, (n, 1)))
    elif name == "LocalWarp":
        params = dict(n_control_points=5, max_shift=90)
        expected = falling(x, axis, axis - falling(rng.uniform(-90, 90, (n, 5)), knots, same))
    else:
        params = dict(n_control_points=5, gain_lo=0.7, gain_hi=1.2)
        expected = x * falling(rng.uniform(0.7, 1.2, (n, 5)), knots, same)
    method = getattr(roles, name)(**params, seed=SEED)
    np.testing.assert_allclose(method.run(x, axis=axis)["X"], expected, rtol=1e-10, atol=1e-12)
    axis[3] = axis[4]
    with pytest.raises(Exception, match="axis"):
        method.run(x, axis=axis)


def test_gauss_jitter_scipy(sample, compare):
    x, rng = sample
    sigmas = rng.uniform(0.8, 1.7, len(x))
    expected = np.stack(
        [
            gaussian_filter1d(row, sigma, radius=4, mode="mirror")
            for row, sigma in zip(x, sigmas)
        ]
    )
    method = roles.GaussJitter(sigma_lo=0.8, sigma_hi=1.7, kernel_width=9, seed=SEED)
    compare(
        method, x, expected, scipy_reference="scipy.ndimage.gaussian_filter1d (mirror)"
    )


def test_unsharp_mask_scipy(sample, compare):
    x, rng = sample
    amount = rng.uniform(0.3, 0.9, (len(x), 1))
    smooth = gaussian_filter1d(x, 1.4, radius=4, mode="reflect")
    method = roles.UnsharpMask(
        amount_lo=0.3, amount_hi=0.9, sigma=1.4, kernel_width=9, seed=SEED
    )
    compare(
        method,
        x,
        x + amount * (x - smooth),
        scipy_reference="scipy.ndimage.gaussian_filter1d (reflect)",
    )


def test_scatter_sim_msc_numpy(sample, compare):
    x, rng = sample
    offset = rng.uniform(-0.2, 0.17, (len(x), 1))
    gain = rng.uniform(0.8, 1.3, (len(x), 1))
    method = roles.ScatterSimMSC(
        a_low=-0.2, a_high=0.17, b_low=0.8, b_high=1.3, seed=SEED
    )
    compare(method, x, offset + gain * x)


@pytest.mark.parametrize(
    "op_kind, op",
    [("add", np.add), ("subtract", np.subtract), ("multiply", np.multiply)],
)
def test_random_x_op_numpy(sample, op_kind, op, compare):
    x, rng = sample
    method = roles.RandomXOp(
        op_kind=op_kind, operator_range_min=0.2, operator_range_max=1.3, seed=SEED
    )
    compare(method, x, op(x, rng.uniform(0.2, 1.3, x.shape)))


def test_random_x_op_float32_rounds_operands_before_addition():
    x = np.array([[2**24, 2**24 + 1.0, 2**24 + 3.0]])
    options = {
        "op_kind": "add",
        "operator_range_min": -(2**24) - 1.0,
        "operator_range_max": -(2**24) - 1.0,
    }
    native = roles.RandomXOp(arithmetic="float32", **options).augment(x)
    expected = x.astype(np.float32) + np.float32(options["operator_range_min"])
    np.testing.assert_array_equal(native, expected)
    np.testing.assert_array_equal(roles.RandomXOp(**options).augment(x), [[-1.0, 0.0, 2.0]])


def test_rotate_translate_numpy(sample, compare):
    x, rng = sample
    axis = np.linspace(0, 1, x.shape[1])
    left, right = rng.uniform(-0.12, 0.12, (2, len(x), 1))
    pivot, height = rng.random((2, len(x), 1))
    dx = axis - pivot
    direction = np.where(dx <= 0, left, right)
    expected = x + (height / 3 + direction * dx) * x.std(axis=1, keepdims=True)
    compare(roles.RotateTranslate(p_range=0.6, y_factor=3, seed=SEED), x, expected)


@pytest.mark.parametrize("mode", ["zero", "interp"])
def test_channel_dropout_numpy(sample, mode, compare):
    x, rng = sample
    dropped = rng.random(x.shape) < 0.3
    expected = np.where(dropped, 0, x)
    if mode == "interp":
        axis = np.arange(x.shape[1])
        expected = np.stack(
            [np.interp(axis, axis[~mask], row[~mask]) for mask, row in zip(dropped, x)]
        )
    compare(roles.ChannelDropout(dropout_prob=0.3, mode=mode, seed=SEED), x, expected)


def _spline_simplification_reference(sample, constructor, uniform, compare):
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
    compare(
        constructor(spline_points=points, uniform=uniform, seed=SEED),
        x,
        expected,
        scipy_reference="scipy.interpolate.CubicSpline",
    )


@pytest.mark.parametrize("uniform", [True, False])
def test_spline_curve_simplification_scipy(sample, uniform, compare):
    _spline_simplification_reference(
        sample, roles.SplineCurveSimplification, uniform, compare
    )


@pytest.mark.parametrize("uniform", [True, False])
def test_spline_x_simplification_scipy(sample, uniform, compare):
    _spline_simplification_reference(
        sample, roles.SplineXSimplification, uniform, compare
    )


def test_spline_smoothing_scipy(sample, compare):
    x, _ = sample
    axis = np.arange(x.shape[1])
    expected = [UnivariateSpline(axis, row, k=3, s=1 / len(axis))(axis) for row in x]
    compare(
        roles.SplineSmoothing(seed=SEED),
        x,
        expected,
        scipy_reference="scipy.interpolate.UnivariateSpline",
    )


def test_spline_x_perturbations_scipy(sample, compare):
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
    compare(
        method,
        x,
        expected,
        scipy_reference="scipy.interpolate.make_interp_spline and BSpline",
    )


def test_spline_y_perturbations_scipy(sample, compare):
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
    compare(method, x, expected, scipy_reference="scipy.interpolate.CubicSpline")


@pytest.mark.parametrize("scope", ["batch", "sample"])
def test_batch_effect_numpy(sample, scope, compare):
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
    compare(method, x, expected)


def test_spike_noise_numpy(sample, compare):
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
    compare(method, x, expected)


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
    widths = _integer_block(rng, low, high, shape)
    starts = centers - widths // 2
    return np.maximum(starts, 0), np.minimum(starts + widths, spectra.shape[1])


@pytest.mark.parametrize("mode", ["zero", "interp"])
def test_band_mask_numpy(sample, mode, compare):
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
    compare(method, x, expected)


def test_band_perturb_numpy(sample, compare):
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
    compare(method, x, expected)


def test_local_clip_numpy(sample, compare):
    x, rng = sample
    starts, ends = _regions(rng, x, 3, 5, 12)
    expected = x.copy()
    for row, a, b in zip(expected, starts, ends):
        for start, end in zip(a, b):
            segment = row[start:end]
            row[start:end] = np.minimum(
                segment, np.quantile(segment, 0.9, method="linear")
            )
    compare(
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


def test_detector_rolloff_model(instrument_sample, compare):
    x, rng, axis = instrument_sample
    strength = 1.3
    method = roles.DetectorRolloff(
        detector_model="ingaas_standard",
        effect_strength=strength,
        noise_amplification=0.04,
        include_baseline_distortion=True,
        seed=SEED,
    )
    compare(method, x, _detector_rolloff(x, rng, axis, strength, 0.04), axis=axis)


@pytest.mark.parametrize("kind, sign", [("smile", 1), ("frown", -1)])
def test_edge_curvature_model(instrument_sample, kind, sign, compare):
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
    compare(method, x, expected, axis=axis)


def _stray_light(x, rng, fraction, enhancement, edge_width, truncate):
    edge_channels = int(x.shape[1] * edge_width)
    profile = np.full(x.shape[1], fraction)
    edge = 1 + (enhancement - 1) * expit(np.linspace(2.5, -2.5, edge_channels))
    profile[:edge_channels] *= edge
    profile[-edge_channels:] *= (
        edge[::-1] if edge_channels > 1 else 1 + (enhancement - 1) * expit(-2.5)
    )
    stray = np.maximum(profile * rng.normal(1, 0.1, x.shape), 0)
    expected = -np.log10((10**-x + stray) / (1 + stray))
    if truncate:
        expected *= 1 - 0.05 * np.clip(x - 1.5, 0, 2)
    return expected


@pytest.mark.parametrize("truncate", [False, True])
def test_stray_light_model(instrument_sample, truncate, compare):
    x, rng, _ = instrument_sample
    method = roles.StrayLight(
        stray_light_fraction=0.035,
        edge_enhancement=3.0,
        edge_width=0.25,
        include_peak_truncation=truncate,
        seed=SEED,
    )
    compare(
        method,
        x,
        _stray_light(x, rng, 0.035, 3.0, 0.25, truncate),
        scipy_reference="scipy.special.expit",
    )


@pytest.mark.parametrize("edges", [(True, False), (False, True), (True, True)])
def test_truncated_peak_model(instrument_sample, edges, compare):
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
    compare(method, x, expected, axis=axis)


def test_edge_artifacts_composition(instrument_sample, compare):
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
    compare(method, x, expected, axis=axis, scipy_reference="scipy.special.expit")


@pytest.mark.parametrize(
    "shift, intensity", [(True, True), (True, False), (False, True)]
)
def test_moisture_model(instrument_sample, shift, intensity, compare):
    x, rng, axis = instrument_sample
    activity = np.clip(0.7 + rng.uniform(-0.15, 0.4, len(x)), 0, 1)
    bound = 1 - 0.35 * expit(8 * (activity - 0.5))
    expected = x.copy()
    if shift:
        for i, change in enumerate(bound - (1 - 0.35 * expit(8 * (0.7 - 0.5)))):
            first = axis - 13 * change * _gaussian(axis, 1435, 50)
            second = axis - 10.4 * change * _gaussian(axis, 1930, 40)
            expected[i] = np.interp(second, axis, np.interp(first, axis, x[i]))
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
    compare(method, x, expected, axis=axis, scipy_reference="scipy.special.expit")


@pytest.mark.parametrize("delta", [-80, 120])
def test_temperature_model(instrument_sample, delta, compare):
    x, _, axis = instrument_sample
    # Uniform coefficients are the mean of the six declared band coefficients.
    shift, intensity = np.array([-1.4, -0.008]) / 6
    expected = _resample(x, axis, np.tile(axis - shift * delta, (len(x), 1)))
    expected *= 1 + intensity * delta
    # A region is four standard deviations of a band that becomes
    # 1 + broadening * delta times as wide.
    widths = np.array([120, 100, 130, 70, 40, 60])
    growth = np.array([1, 1.2, 0.8, 1, 0.8, 1.5]) * 1e-3 * delta
    variance = np.mean((widths / 4) ** 2 * ((1 + growth) ** 2 - 1))
    sigma = np.sqrt(max(variance, 0)) / (axis[1] - axis[0]) if delta > 0 else 0
    if sigma**2 >= 0.4:
        expected = gaussian_filter1d(expected, sigma, mode="reflect")
    elif sigma > 0:
        padded = np.pad(expected, ((0, 0), (1, 1)), mode="symmetric")
        expected += sigma**2 * (padded[:, 2:] / 2 + padded[:, :-2] / 2 - expected)
    method = roles.Temperature(
        temperature_delta=delta,
        region_specific=False,
        enable_shift=True,
        enable_intensity=True,
        enable_broadening=True,
        seed=SEED,
    )
    compare(
        method,
        x,
        expected,
        axis=axis,
        scipy_reference="scipy.ndimage.gaussian_filter1d (reflect)"
        if sigma**2 >= 0.4
        else None,
    )


@pytest.mark.parametrize("scope", ["batch", "sample"])
def test_dead_band_numpy(instrument_sample, scope, compare):
    x, rng, _ = instrument_sample
    expected = x.copy()
    groups = [expected] if scope == "batch" else [row[None, :] for row in expected]
    for group in groups:
        if rng.random() < 0.85:
            for _ in range(2):
                width = rng.integers(4, 8)
                start = rng.integers(0, x.shape[1] - width + 1)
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
    compare(method, x, expected)


def test_emsc_distort_model(instrument_sample, compare):
    x, rng, axis = instrument_sample
    draws = rng.standard_normal((len(x), 5)).T
    gain = np.clip(1.05 + 0.175 * draws[0], 0.7, 1.4)
    corr = 0.55
    offset = np.clip(
        0.1 + 0.15 * (np.sqrt(1 - corr**2) * draws[1] - corr * (gain - 1.05) / 0.175),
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
    compare(method, x, expected, axis=axis)


@pytest.mark.parametrize("path_length", [False, True])
def test_particle_size_model(instrument_sample, path_length, compare):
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
    compare(
        method,
        x,
        expected,
        axis=axis,
        scipy_reference="scipy.ndimage.gaussian_filter1d (reflect)",
    )


def _check_mixup_law(local_neighbors, record_property):
    # Identity targets reveal both partner identity and the shared mixing weight.
    data_seed = 921
    rng = np.random.default_rng(data_seed)
    x = rng.normal(size=(53, 11)) * np.geomspace(1, 4, 53)[:, None]
    if local_neighbors:
        x[1] = x[0]
    y = np.eye(len(x))
    indices = np.arange(len(x))
    if local_neighbors:
        ordered = np.argsort(cdist(x, x, metric="sqeuclidean"), axis=1, kind="stable")
        nearest = ordered[ordered != indices[:, None]].reshape(len(x), len(x) - 1)
    alpha = 1.8
    weights = []
    max_error_x = max_error_y = max_scaled_x = max_scaled_y = 0.0
    incorrect_partners = 0
    for seed in range(16):
        if local_neighbors:
            method = roles.LocalMixup(
                alpha=alpha, k_neighbors=local_neighbors, seed=seed
            )
        else:
            method = roles.Mixup(alpha=alpha, seed=seed)
        mixed_x, mixed_y = method.augment(x, y)
        assert mixed_x.shape == x.shape and mixed_y.shape == y.shape
        assert np.isfinite(mixed_x).all() and np.isfinite(mixed_y).all()
        own_weight = mixed_y[indices, indices]
        partner = np.argmax(mixed_y - own_weight[:, None] * y, axis=1)
        partner[own_weight == 1] = indices[own_weight == 1]
        assert np.all((0 <= own_weight) & (own_weight <= 1))
        if local_neighbors:
            incorrect_partners += np.count_nonzero(
                ~(nearest[:, :local_neighbors] == partner[:, None]).any(axis=1)
            )
        else:
            incorrect_partners += np.count_nonzero(np.sort(partner) != indices)
        w = own_weight[:, None]
        expected_x = w * x + (1 - w) * x[partner]
        expected_y = w * y + (1 - w) * y[partner]
        delta_x, delta_y = np.abs(mixed_x - expected_x), np.abs(mixed_y - expected_y)
        max_error_x, max_error_y = (
            max(max_error_x, delta_x.max()),
            max(max_error_y, delta_y.max()),
        )
        allowed_x = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(expected_x)
        allowed_y = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(expected_y)
        max_scaled_x = max(max_scaled_x, (delta_x / allowed_x).max())
        max_scaled_y = max(max_scaled_y, (delta_y / allowed_y).max())
        weights.extend(own_weight[partner != indices])
    assert len(weights) > 800
    # Compare against the theoretical symmetric beta law across 16 seeded draws.
    statistic = kstest(weights, "beta", args=(alpha, alpha)).statistic
    label = (
        f"{local_neighbors} nearest neighbors" if local_neighbors else "global partners"
    )
    reference = "Symmetric beta mixing law and affine conservation with SciPy KS"
    if local_neighbors:
        reference += " and SciPy Euclidean nearest neighbors"
    record_property(
        "n4m_case",
        _case(
            f"{label}, {len(weights)} non-self weights, seeds 0–15",
            x,
            reference,
            f"NumPy {np.__version__}, SciPy {scipy_version}",
            data_seed,
            [
                (
                    "max. absolute feature mixing error",
                    max_error_x,
                    ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(x).max(),
                ),
                (
                    "max. absolute target mixing error",
                    max_error_y,
                    ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE,
                ),
                ("max. feature fraction of elementwise tolerance", max_scaled_x, 1),
                ("max. target fraction of elementwise tolerance", max_scaled_y, 1),
                ("partner violations", incorrect_partners, 0),
                ("beta Kolmogorov–Smirnov statistic", statistic, 0.075),
            ],
        ),
    )
    assert incorrect_partners == 0
    assert max_scaled_x <= 1 and max_scaled_y <= 1
    assert statistic < 0.075


def test_mixup_paper_law(record_property):
    _check_mixup_law(local_neighbors=None, record_property=record_property)


@pytest.mark.parametrize("neighbors", [1, 2, 5])
def test_local_mixup_neighbor_law(neighbors, record_property):
    _check_mixup_law(local_neighbors=neighbors, record_property=record_property)
