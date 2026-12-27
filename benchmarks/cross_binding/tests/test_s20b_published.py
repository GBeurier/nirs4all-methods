# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live comparisons for the reviewed stock preprocessing and splitter profiles."""

import itertools
import pickle

import numpy as np
import pytest

from benchmarks.cross_binding.published_references import (
    alignment,
    runtime,
    s20b,
    sources,
)
from benchmarks.cross_binding.published_references.splitters import training_count
from benchmarks.cross_binding.published_references.transfer import native_transfer

roles = pytest.importorskip("n4m.roles")


def check(native, reference):
    agreement = runtime.compare(native, reference)
    print(agreement)
    assert agreement.within_budget, agreement


@pytest.mark.parametrize("width", [5, 6, 30])
def test_dtw_warp(width):
    pytest.importorskip("dtaidistance")
    # These grids have strictly separated channel values; only the diagonal
    # visits every column without adding a cross-channel cost.
    reference = 2.0 * np.arange(width)
    spectra = reference + np.random.default_rng(width).uniform(-0.2, 0.2, (4, width))
    if width == 5:
        # Unique path with repeated source and target indices; one target
        # averages the two leading source values.
        reference = np.array([0.0, 3.0, 3.2, 8.0, 9.0])
        spectra = np.array([[0.1, 0.2, 3.1, 8.1, 9.1]])
    check(
        alignment.native_alignment("DynamicTimeWarpingAlignment", reference, spectra),
        s20b.dtw_warp(reference, spectra),
    )


@pytest.mark.parametrize("profile", ["gaussian", "laplace", "uniform"])
def test_beads_baseline(profile):
    pytest.importorskip("pybaselines")
    from benchmarks.cross_binding.conditioning_budget import QUALIFIER
    from benchmarks.cross_binding.qualification_validation import qualified_edge
    from benchmarks.cross_binding.spectral_live_evidence import (
        BEADS,
        BEADS_PARAMS,
        beads_input,
        native_beads,
    )

    x = beads_input(profile)
    reference, kappa = s20b.beads_baseline_with_condition(x, **BEADS_PARAMS)
    np.testing.assert_array_equal(reference, s20b.beads_baseline(x, **BEADS_PARAMS))
    native = {
        "role": "native",
        "output": {"values": x - native_beads(x, BEADS_PARAMS)},
        "conditioning_inputs": {"input_max_abs": float(np.abs(x).max())},
    }
    stock = {
        "role": "reference",
        "reference_role": "primary",
        "output": {"values": reference, "normal_system_kappa_2": kappa},
    }
    result = qualified_edge({"status": "pass"}, native, stock, method=BEADS)
    evidence = result["validation"]
    print(evidence)
    assert evidence["kappa"] == kappa > 1e9
    assert evidence["kappa_source"] == "reference_normal_matrix"
    assert evidence["within_budget"] is (profile == "laplace")
    # 4 kappa u exceeds the relative allowance cap on every fixture.
    assert evidence["allowance_capped"] is True
    if profile == "uniform":
        from parity.scripts.beads_precision_diagnostic import baseline_control

        assert result["status"] == "fail"
        proof = baseline_control(x, native["output"]["values"], reference)
        print(proof)
        assert proof["reference_less_accurate"], proof
        assert proof["state"] == "faulty", proof
        return
    assert result["status"] == "pass"
    assert evidence["qualifier"] == (None if profile == "laplace" else QUALIFIER)


@pytest.mark.parametrize(
    ("shape", "count"),
    [((18, 8), 3), ((8, 18), 2), ((24, 12), 4)],
)
def test_integer_svd(shape, count):
    from sklearn.decomposition import TruncatedSVD

    rng = np.random.default_rng(42 + shape[0])
    x, query = rng.normal(size=shape), rng.normal(size=(5, shape[1]))
    stock = TruncatedSVD(n_components=count, algorithm="arpack", random_state=20)
    model = roles.FlexibleSVD(n_components=count, sign_orientation="right").fit(x)
    expected = stock.fit(x).transform(query)
    native = model.transform(query)
    check(native, expected)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).transform(query), native
    )

    left = roles.FlexibleSVD(n_components=count).fit(x).transform(x)
    right = model.transform(x)
    for scores in left.T:
        assert scores[np.argmax(np.abs(scores))] > 0
    for loading in model.transform(np.eye(shape[1])).T:
        assert loading[np.argmax(np.abs(loading))] > 0
    check(np.abs(left), np.abs(right))


@pytest.mark.parametrize(("seed", "count"), list(itertools.product([9, 10], [1, 2, 3])))
def test_grouped_epo(seed, count):
    pytest.importorskip("chemotools")
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(12), 4)
    nuisance = np.sin(np.linspace(0, 3, 30))
    x = rng.normal(size=(48, 30)) + 3 * np.outer(rng.uniform(-1, 1, 48), nuisance)
    query = rng.normal(size=(6, 30)) + 1
    model = roles.EPO(scale=True, n_components=count, differences="groups")
    check(
        model.fit(x, groups=groups).transform(query),
        s20b.grouped_epo(x, groups, query, count),
    )


@pytest.mark.parametrize(
    ("seed", "count"), list(itertools.product([9, 10, 11], [1, 2]))
)
def test_centered_osc(seed, count):
    OPLS = pytest.importorskip("pyopls").OPLS

    rng = np.random.default_rng(seed)
    x = rng.normal(size=(16, 8))
    y = x[:, :3].sum(axis=1) + rng.normal(0, 0.1, len(x))
    # Exactly centered common inputs make both unscaled APIs return scores in
    # the same coordinates without adapting either output.
    x, y = np.concatenate((x, -x)), np.concatenate((y, -y))
    query = rng.normal(size=(6, 8))
    check(
        roles.OSC(n_components=count, scale=False).fit(x, y).transform(query),
        OPLS(n_components=count, scale=False).fit(x, y).transform(query),
    )


AXIS_PAIRS = list(itertools.permutations(["nm", "um", "cm-1"], 2))


@pytest.mark.parametrize(
    ("source", "target", "density"),
    [
        *((a, b, False) for a, b in AXIS_PAIRS),
        ("nm", "um", True),
        ("um", "nm", True),
    ],
)
def test_axis_conversion(source, target, density):
    u = pytest.importorskip("astropy.units")

    units = {"nm": u.nm, "um": u.um, "cm-1": u.cm**-1}
    axis = np.array([1010.0, 1600.0, 1341.0, 2102.0])
    if source == "um":
        axis /= 1000
    x = np.arange(1.0, 9.0).reshape((2, 4))
    converted = (axis * units[source]).to_value(
        units[target], equivalencies=u.spectral()
    )
    order = np.argsort(converted)
    expected = x
    if density:
        flux = u.W / u.m**2
        expected = (x * flux / units[source]).to_value(flux / units[target])
    model = roles.AxisUnitConversion(
        source_unit=source, target_unit=target, spectral_density=density
    )
    model.fit(x, axis=axis)
    check(model.fit_result_["axis"].ravel(), converted[order])
    check(model.transform(x), expected[:, order])


@pytest.mark.parametrize("kind", ["linear", "nearest", "cubic"])
@pytest.mark.parametrize("axis_unit", ["nm", "um", "cm-1"])
def test_resampler(kind, axis_unit):
    from scipy.interpolate import interp1d

    axis = np.array([1000.0, 1095.0, 1309.0, 1441.0, 1720.0])
    target = np.array([1021.0, 1100.0, 1319.0, 1610.0])
    if axis_unit == "um":
        axis, target = axis / 1000, target / 1000
    x = np.random.default_rng(517).normal(size=(4, axis.size))
    model = roles.Resampler(
        method=kind, target_wavelengths=target.tolist(), axis_unit=axis_unit
    )
    check(
        model.fit(x, axis=axis).transform(x),
        interp1d(axis, x, axis=1, kind=kind)(target),
    )


@pytest.mark.parametrize("kind", ["linear", "nearest", "cubic", "quadratic", "zero"])
@pytest.mark.parametrize("crop", [False, True])
def test_resampler_descending_axis(kind, crop):
    """FT-NIR files run from 10000 to 4000 cm-1; interp1d sorts the axis."""
    from scipy.interpolate import interp1d

    rng = np.random.default_rng(518)
    axis = np.sort(rng.uniform(4000.0, 10000.0, 60))[::-1]
    target = np.linspace(8900.0, 4600.0, 37)
    x = rng.normal(size=(4, axis.size))
    model = roles.Resampler(
        method=kind, target_wavelengths=target.tolist(), axis_unit="cm-1",
        use_crop=crop, crop_min=4500.0, crop_max=9000.0,
    ).fit(x, axis=axis)
    kept = (axis >= 4500.0) & (axis <= 9000.0) if crop else np.ones(axis.size, bool)
    got = model.transform(x)
    check(got, interp1d(axis[kept], x[:, kept], axis=1, kind=kind)(target))
    assert np.array_equal(model.fit_result_["axis"].ravel(), target)
    assert np.array_equal(model.fit_result_["fit_axis"].ravel(), axis[kept])
    replay = roles.Resampler.from_n4me(model.to_n4me())
    assert np.array_equal(replay.transform(x), got)


def test_scipy_bounds_and_nearest_midpoint():
    from scipy.interpolate import interp1d

    axis = np.array([1000.0, 1100.0, 1300.0])
    x = np.array([[1.0, 3.0, 5.0]])
    query = np.array([1050.0, 1200.0])
    model = roles.Resampler(
        method="nearest", target_wavelengths=query.tolist(), bounds_error=True
    )
    check(
        model.fit(x, axis=axis).transform(x), interp1d(axis, x, kind="nearest")(query)
    )
    out = np.array([950.0, 1400.0])
    model = roles.Resampler(target_wavelengths=out.tolist(), fill_value=-1)
    check(
        model.fit(x, axis=axis).transform(x),
        interp1d(axis, x, bounds_error=False, fill_value=-1)(out),
    )


@pytest.mark.parametrize(("low", "high"), [(0, 1), (-3, 6), (-2, -1)])
def test_normalize_range(low, high):
    from sklearn.preprocessing import MinMaxScaler

    x = np.array([[1.0, 5.0, -7.0], [3.0, 5.0, -6.0], [2.0, 5.0, -4.0]])
    query = np.array([[0.0, 6.0, -8.0], [4.0, 3.0, -1.0]])
    check(
        roles.Normalize(feature_min=low, feature_max=high).fit(x).transform(query),
        MinMaxScaler(feature_range=(low, high), clip=False).fit(x).transform(query),
    )


@pytest.mark.parametrize("seed", [12, 49, 77])
@pytest.mark.parametrize("forward", [True, False])
def test_absorbance(seed, forward):
    pytest.importorskip("chemotools")
    x = np.random.default_rng(seed).uniform(0.002, 0.99, size=(5, 8))
    unit, target = "transmittance", "absorbance"
    role = roles.ToAbsorbance
    if not forward:
        unit, target = target, unit
        role = roles.FromAbsorbance
    check(
        role(is_percent=False).fit(x).transform(x),
        s20b.absorbance_conversion(x, unit, target),
    )


def test_absorbance_unfloored_compatibility():
    pytest.importorskip("chemotools")
    x = np.array([[1e-14, 0.0, -0.01, 2.0]])
    with np.errstate(divide="ignore", invalid="ignore"), pytest.warns(UserWarning):
        expected = s20b.absorbance_conversion(x, "transmittance", "absorbance")
    native = roles.ToAbsorbance(epsilon=0).fit(x).transform(x)
    finite = np.isfinite(expected)
    check(native[finite], expected[finite])
    np.testing.assert_array_equal(np.isposinf(native), np.isposinf(expected))
    np.testing.assert_array_equal(np.isnan(native), np.isnan(expected))
    floored = roles.ToAbsorbance().fit(x).transform(x)
    print("Default floor:", floored, "stock:", expected)
    assert floored[0, 0] == 10.0 and expected[0, 0] == 14.0


@pytest.fixture(scope="module")
def specproc():
    if not runtime.r_package_available("specProc", "jsonlite"):
        pytest.skip("R packages specProc and jsonlite are required")


@pytest.mark.usefixtures("specproc")
@pytest.mark.parametrize(
    ("op", "width", "radius"),
    [
        ("ds", 8, None),
        ("ds", 30, None),
        ("ds", 40, None),
        ("pds", 20, 0),
        ("pds", 20, 1),
        ("pds", 20, 2),
        ("pds", 20, 3),
        ("slope_bias", 1, None),
    ],
)
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_transfer(op, width, radius, noise):
    rng = np.random.default_rng(20261203 + width)
    x, q = rng.normal(size=(32, width)), rng.laplace(size=(5, width))
    if op == "ds":
        target = x @ rng.normal(size=(width, width))
        role, options = "DirectStandardization", {"fit_intercept": True, "ridge": 0}
    elif op == "pds":
        target = x * rng.normal(size=width) + 0.4 * np.roll(x, 1, axis=1)
        role, options = (
            "PiecewiseDirectStandardization",
            {
                "fit_intercept": True,
                "ridge": 0,
                "window_size": 2 * radius + 1,
            },
        )
    else:
        target = 1.4 * x
        role, options = "SlopeBiasCorrection", {}
    target += rng.normal(size=width) + noise * rng.normal(size=x.shape)
    if op == "slope_bias":
        native = roles.SlopeBiasCorrection().fit(x, target).transform(q)
    else:
        native = native_transfer(role, x, target, q, **options)
    external = s20b.specproc_transfer(op, x, target, q, radius=radius)
    print(external.versions)
    stock = external.outputs["corrected"]
    if op == "pds" and radius == 3:
        pytest.importorskip("mpmath")
        from benchmarks.campaign.pds_precision import control, prediction_jacobian
        from benchmarks.campaign.rounding_controls import paired_control

        # Full-rank SIMPLS in specProc can lose accuracy during deflation.
        truth = control(x, target, 80, query=q, radius=radius)
        np.testing.assert_array_equal(truth, control(x, target, 50, query=q, radius=radius))
        check(native, truth)
        proof = paired_control(
            np.vstack((x, target, q)), truth, prediction_jacobian(x, target, q, radius),
            native, stock,
        )
        print(runtime.compare(native, stock), proof)
        assert proof["state"] in {"pass", "faulty"}, proof
        if proof["state"] == "faulty":
            assert proof["reference_less_accurate"]
            return
    check(native, stock)


def test_pds_jacobian_includes_calibration_and_held_out_rows():
    pytest.importorskip("mpmath")
    from benchmarks.campaign.pds_precision import control, prediction_jacobian

    rng = np.random.default_rng(5353)
    data = rng.normal(size=(22, 4))
    delta = rng.normal(size=data.shape) * 1e-5
    x, y, query = np.split(data, [10, 20])
    derivative = prediction_jacobian(x, y, query, 1) @ delta.ravel()
    predictions = []
    for perturbed in (data + delta, data - delta):
        a, b, q = np.split(perturbed, [10, 20])
        predictions.append(control(a, b, 50, query=q))
    expected = (predictions[0] - predictions[1]) / 2
    np.testing.assert_allclose(derivative, expected.ravel(), atol=3e-13, rtol=1e-8)


@pytest.mark.usefixtures("specproc")
def test_ds_stock_rank_cutoff():
    # Calibration columns are exactly orthogonal and centered. Only the
    # second direction falls between the native and stock rank cutoffs.
    x = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1e-10], [0.0, -1e-10]])
    y = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    q = np.array([[0.5, 1e-10]])
    native = native_transfer(
        "DirectStandardization", x, y, q, fit_intercept=True, ridge=0
    )
    expected = s20b.specproc_transfer("ds", x, y, q).outputs["corrected"]
    np.testing.assert_allclose(
        native, [[0.5, 1.0]], rtol=runtime.RTOL, atol=runtime.ATOL
    )
    np.testing.assert_allclose(
        expected, [[0.5, 0.0]], rtol=runtime.RTOL, atol=runtime.ATOL
    )
    print(runtime.compare(native, expected))


@pytest.mark.parametrize(("rows", "width"), [(40, 8), (20, 20), (9, 60)])
@pytest.mark.parametrize("test_size", [0.25, 0.5])
def test_spxy(rows, width, test_size):
    if (
        not runtime.octave_available()
        or not (sources.directory() / "ios/spxy.m").is_file()
    ):
        pytest.skip("GNU Octave and the pinned IOS spxy.m source are required")
    rng = np.random.default_rng(5819 + rows)
    x, y = rng.normal(size=(rows, width)), rng.normal(size=(rows, 2))
    got = next(iter(roles.SPXY(test_size=test_size).split(x, y)))
    expected = s20b.spxy(x, y, training_count(rows, test_size))
    for native, reference in zip(got, expected, strict=True):
        check(native, reference)
