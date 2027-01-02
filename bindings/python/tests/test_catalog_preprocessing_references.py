# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent reference calculations for scoped preprocessing profiles."""

import json
import platform
import subprocess
from itertools import pairwise, product

import numpy as np
import pytest
from n4m import roles
from numpy.lib.stride_tricks import sliding_window_view
from scipy import __version__ as scipy_version
from scipy.ndimage import convolve1d, gaussian_filter1d, uniform_filter1d
from scipy.signal import correlate, savgol_filter
from scipy.stats import median_abs_deviation


@pytest.fixture(params=[(8, 11), (12, 14)])
def heldout(request):
    rows, cols = request.param
    rng = np.random.default_rng(411)
    train = rng.normal(size=(rows, cols)) + np.linspace(-2, 2, cols)
    x = rng.normal(size=(4, cols)) * np.arange(1, 5)[:, None] + train.mean(axis=0)
    return train, x


ABSOLUTE_TOLERANCE = 2e-12
RELATIVE_TOLERANCE = 2e-11


@pytest.fixture
def record_comparison(request, record_property):
    def record(
        metrics, shape, reference, versions, *, language="Python", seed=None, label=None
    ):
        case = {
            "label": label or request.node.name.removeprefix("test_"),
            "shape": list(shape),
            "reference": {"name": reference, "language": language, "version": versions},
            "metrics": [
                {"name": name, "value": float(value), "tolerance": float(tolerance)}
                for name, value, tolerance in metrics
            ],
        }
        if seed is not None:
            case["seed"] = seed
        record_property("n4m_case", json.dumps(case, allow_nan=False))

    return record


@pytest.fixture
def check(request, record_comparison):
    default_seed = (
        411
        if "heldout" in request.fixturenames
        else (815 if "filter_spectra" in request.fixturenames else None)
    )

    def compare(
        actual,
        expected,
        *,
        input_shape=None,
        seed=default_seed,
        label=None,
        scipy=None,
        r_reference=None,
        reference="Independent NumPy reference calculation",
    ):
        actual = np.asarray(actual)
        expected = np.asarray(expected)
        assert actual.shape == expected.shape
        assert np.isfinite(actual).all() and np.isfinite(expected).all()
        delta = np.abs(actual - expected)
        allowed = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * np.abs(expected)
        metrics = [
            ("max. absolute transformed spectrum error", delta.max(), allowed.max()),
            ("max. fraction of elementwise tolerance", (delta / allowed).max(), 1),
        ]
        if r_reference:
            symbol, versions = r_reference
            record_comparison(
                metrics,
                input_shape or actual.shape,
                symbol,
                versions,
                language="R",
                seed=seed,
                label=label,
            )
        else:
            versions = f"NumPy {np.__version__}"
            if scipy:
                reference += f" with {scipy}"
                versions += f", SciPy {scipy_version}"
            record_comparison(
                metrics,
                input_shape or actual.shape,
                reference,
                versions,
                seed=seed,
                label=label,
            )
        np.testing.assert_allclose(
            actual, expected, rtol=RELATIVE_TOLERANCE, atol=ABSOLUTE_TOLERANCE
        )

    return compare


def test_paired_local_centering_numpy(heldout, check):
    source, x = heldout
    target = source * np.linspace(0.7, 1.4, x.shape[1]) + 0.3
    target += np.sin(source)
    model = roles.LocalCentering().fit(source, X_target=target)
    check(model.transform(x), x + target.mean(axis=0) - source.mean(axis=0))


@pytest.mark.parametrize(
    "with_mean,with_std,ddof",
    [
        (True, True, 0),
        (True, True, 1),
        (True, False, 0),
        (False, True, 1),
    ],
)
def test_snv_numpy(heldout, with_mean, with_std, ddof, check):
    train, x = heldout
    expected = x - x.mean(axis=1, keepdims=True) if with_mean else x.copy()
    if with_std:
        expected /= x.std(axis=1, ddof=ddof, keepdims=True)
    model = roles.SNV(with_mean=with_mean, with_std=with_std, ddof=ddof).fit(train)
    check(model.transform(x), expected)


def _prospectr_transform(train, x, tmp_path, expression):
    from benchmarks.parity_timing.registry import R_ENV, R_PACKAGE_VERSIONS, RSCRIPT

    if (
        R_PACKAGE_VERSIONS.get("base") != "4.3.3"
        or R_PACKAGE_VERSIONS.get("prospectr") != "0.2.8"
    ):
        pytest.skip("This profile requires R 4.3.3 and prospectr 0.2.8")
    calibration = tmp_path / "training.txt"
    inputs = tmp_path / "input.txt"
    outputs = tmp_path / "output.txt"
    np.savetxt(calibration, train)
    np.savetxt(inputs, x)
    subprocess.run(
        [
            RSCRIPT,
            "--vanilla",
            "-e",
            (
                "paths <- commandArgs(TRUE); train <- as.matrix(read.table(paths[1])); "
                "x <- as.matrix(read.table(paths[2])); "
                f"write.table({expression}, paths[3], row.names=FALSE, col.names=FALSE)"
            ),
            str(calibration),
            str(inputs),
            str(outputs),
        ],
        env=R_ENV,
        timeout=30,
        check=True,
        capture_output=True,
        text=True,
    )
    return np.loadtxt(outputs, ndmin=2), (
        expression.split("(", 1)[0],
        f"R {R_PACKAGE_VERSIONS['base']}, prospectr {R_PACKAGE_VERSIONS['prospectr']}",
    )


def test_snv_r_prospectr(heldout, tmp_path, check):
    train, x = heldout
    expected, r_reference = _prospectr_transform(
        train, x, tmp_path, "prospectr::standardNormalVariate(x)"
    )
    check(roles.SNV(ddof=1).fit(train).transform(x), expected, r_reference=r_reference)


def test_msc_r_prospectr(heldout, tmp_path, check):
    train, noise = heldout
    reference = train.mean(axis=0)
    x = np.array([0.6, 1.25, 2.4, -0.8])[:, None] * reference + 0.05 * noise
    x += np.array([2.0, -1.0, 3.0, 0.0])[:, None]
    expected, r_reference = _prospectr_transform(
        train, x, tmp_path, "prospectr::msc(x, ref_spectrum=colMeans(train))"
    )
    check(roles.MSC().fit(train).transform(x), expected, r_reference=r_reference)


@pytest.mark.parametrize(
    "window,degree,derivative,spacing", [(5, 2, 1, 0.5), (7, 3, 0, 1.0)]
)
def test_savitzky_golay_r_prospectr_interior(
    heldout, tmp_path, window, degree, derivative, spacing, check
):
    train, x = heldout
    expected, r_reference = _prospectr_transform(
        train,
        x,
        tmp_path,
        f"prospectr::savitzkyGolay(x, m={derivative}, p={degree}, w={window}, delta.wav={spacing})",
    )
    model = roles.SavitzkyGolay(
        window_length=window,
        polyorder=degree,
        deriv=derivative,
        delta=spacing,
        mode="interp",
    )
    half = window // 2
    check(
        model.fit(train).transform(x)[:, half:-half],
        expected,
        r_reference=r_reference,
        input_shape=x.shape,
    )


@pytest.mark.parametrize("ddof", [0, 1])
def test_weighted_snv_numpy(heldout, ddof, check):
    train, x = heldout
    weights = np.linspace(0, 1, x.shape[1]) ** 2
    centered = x - np.average(x, axis=1, weights=weights)[:, None]
    variance = np.average(centered**2, axis=1, weights=weights)
    variance *= x.shape[1] / (x.shape[1] - ddof)
    model = roles.WeightedSNV(weights=weights, ddof=ddof).fit(train)
    check(model.transform(x), centered / np.sqrt(variance[:, None]))


@pytest.mark.parametrize("window,pad", [(3, "reflect"), (7, "edge"), (5, "constant")])
def test_local_snv_numpy(heldout, window, pad, check):
    train, x = heldout
    pad_width = ((0, 0), (window // 2, window // 2))
    kwargs = {"constant_values": -0.75} if pad == "constant" else {}
    windows = sliding_window_view(
        np.pad(x, pad_width, mode=pad, **kwargs), window, axis=1
    )
    shifted = windows - x[..., None]
    scale = shifted.std(axis=-1)
    model = roles.LSNV(window=window, pad_mode=pad, constant_value=-0.75).fit(train)
    check(model.transform(x), -shifted.mean(axis=-1) / np.where(scale == 0, 1, scale))


@pytest.mark.parametrize("center,scale", list(product([False, True], repeat=2)))
def test_robust_snv_scipy(heldout, center, scale, check):
    train, x = heldout
    x[1, 3] = 100
    x[2] = 2
    expected = x - np.median(x, axis=1, keepdims=True) if center else x
    if scale:
        mad = (
            median_abs_deviation(x, axis=1) if center else np.median(np.abs(x), axis=1)
        )
        expected = expected / np.where(mad == 0, 1, 1.37 * mad)[:, None]
    model = roles.RNV(with_center=center, with_scale=scale, k=1.37).fit(train)
    check(
        model.transform(x),
        expected,
        scipy="scipy.stats.median_abs_deviation" if center and scale else None,
    )


@pytest.mark.parametrize("width,ddof", [(4, 0), (5, 1)])
def test_piecewise_snv_numpy(heldout, width, ddof, check):
    train, x = heldout
    sections = np.split(x, np.arange(width, x.shape[1], width), axis=1)
    result = []
    for section in sections:
        centered = section - section.mean(axis=1, keepdims=True)
        local_ddof = ddof if section.shape[1] > ddof else 0
        scale = np.maximum(section.std(axis=1, ddof=local_ddof, keepdims=True), 1e-6)
        result.append(centered / scale)
    model = roles.PiecewiseSNV(window_size=width, ddof=ddof).fit(train)
    check(model.transform(x), np.concatenate(result, axis=1))


@pytest.mark.parametrize("localized", [False, True])
def test_msc_windows_numpy(heldout, localized, check):
    train, noise = heldout
    reference = train.mean(axis=0)
    x = 1.9 * reference + noise * 0.03 + np.arange(len(noise))[:, None]
    width = 4
    cols = x.shape[1]
    constructor = roles.LocalizedMSC if localized else roles.PiecewiseMSC
    expected = np.empty_like(x)
    for channel in range(cols):
        if localized:
            lo, hi = max(0, channel - width // 2), min(cols, channel + width // 2 + 1)
        else:
            lo = channel // width * width
            hi = min(cols, lo + width)
        design = np.column_stack((reference[lo:hi], np.ones(hi - lo)))
        slope, offset = np.linalg.lstsq(design, x[:, lo:hi].T, rcond=None)[0]
        expected[:, channel] = (x[:, channel] - offset) / slope
    model = constructor(window_size=width).fit(train)
    check(model.transform(x), expected)


def test_correlation_weighted_snv_numpy(heldout, check):
    train, x = heldout
    train[:, 0] = 2.0
    eps = 0.15
    correlations = np.corrcoef(train[:, 1:].T, train.mean(axis=1))[:-1, -1]
    weights = np.maximum(np.r_[0, np.abs(correlations)], eps)
    centered = x - np.average(x, weights=weights, axis=1)[:, None]
    variance = np.average(centered**2, weights=weights, axis=1)
    model = roles.CorrelationWeightedSNV(eps=eps).fit(train)
    check(model.transform(x), centered / np.sqrt(np.maximum(variance, eps))[:, None])


def _check_correlation_alignment_scipy(check):
    rng = np.random.default_rng(662)
    reference = rng.normal(size=18) + 2.3
    data = rng.normal(size=(5, 18)) + 0.8
    width = reference.size
    expected = np.empty_like(data)
    for start in range(0, len(reference), width):
        segment = slice(start, start + width)
        target = reference[segment]
        for i, row in enumerate(data):
            padded = np.pad(row[segment], 2, mode="edge")
            scores = correlate(
                padded, target - target.mean(), mode="valid", method="direct"
            )
            assert np.ptp(scores) > 0
            offset = np.argmax(scores)
            expected[i, segment] = padded[offset : offset + target.size]
    config = roles.CrossCorrelationAlignment(reference=reference, max_shift=2)
    check(
        config.fit(reference[None, :]).transform(data),
        expected,
        scipy="scipy.signal.correlate",
        seed=662,
    )


def test_global_correlation_alignment_scipy(check):
    _check_correlation_alignment_scipy(check)


def test_interval_correlation_alignment_scipy(check):
    """icoshift 3.0 interval rule: zero-padded raw cross-product, first maximum, edge repetition."""
    rng = np.random.default_rng(662)
    reference = rng.normal(size=18) + 2.3
    data = rng.normal(size=(5, 18)) + 0.8
    max_shift = 2
    expected = np.empty_like(data)
    for start in range(0, len(reference), 7):
        segment = slice(start, min(start + 7, len(reference)))
        target = reference[segment]
        size = target.size
        for i, row in enumerate(data):
            full = correlate(row[segment], target, mode="full", method="direct")
            # full[size - 1 + k] = sum_j row[j + k] * target[j] over the overlap (shift k).
            scores = full[size - 1 - max_shift : size + max_shift]
            shift = int(np.argmax(scores)) - max_shift
            index = np.clip(np.arange(size) + shift, 0, size - 1)
            expected[i, segment] = row[segment][index]
    config = roles.IcoshiftAlignment(
        reference=reference, interval_size=7, max_shift=max_shift
    )
    check(
        config.fit(reference[None, :]).transform(data),
        expected,
        scipy="scipy.signal.correlate",
        seed=662,
    )


def _record_signal_comparison(
    record_comparison, values, result, expected_type, confidence, label=None
):
    class_error = int(result["signal_type"] != expected_type)
    confidence_error = abs(result["confidence"] - confidence)
    record_comparison(
        [
            ("class mismatches", class_error, 0),
            ("absolute confidence error", confidence_error, 1e-12),
        ],
        np.shape(values),
        "Closed-form score and threshold equations",
        f"Python {platform.python_version()}, NumPy {np.__version__}",
        label=label,
    )


@pytest.mark.parametrize(
    "values,threshold,expected_type,confidence",
    [
        ([[0.2, 0.4, 0.5], [0.2, 0.4, np.nan]], 0.6, 0, 1.0 / 2.5),
        ([[0.2, 0.4, 0.5], [0.2, 0.4, np.nan]], 0.3, 2, 1.0 / 2.5),
        ([[20, 40, 50], [20, 40, 50]], 0.6, 3, 1.0 / 1.6),
        ([[-0.1, 0.6, 1.5], [0.0, np.nan, 1.4]], 0.95, 1, 1.0),
        ([[-2, 1, 1], [-3, 0, 3]], 0.95, 9, 0.9),
        ([[np.nan, np.nan]], 0.7, 0, 0.0),
    ],
)
def test_signal_detector_scoring_contract(
    values, threshold, expected_type, confidence, record_comparison
):
    result = roles.SignalTypeDetector(confidence_threshold=threshold).run(values)
    _record_signal_comparison(
        record_comparison, values, result, expected_type, confidence
    )
    assert result["signal_type"] == expected_type
    assert result["confidence"] == pytest.approx(confidence, abs=1e-12, rel=0)


def test_signal_detector_water_band_cues(record_comparison):
    axis = 1400 + 5.0 * np.arange(21)
    peak, dip = np.full((2, len(axis)), 0.4), np.full((2, len(axis)), 0.4)
    peak[:, 10], dip[:, 10] = 0.5, 0.2
    method = roles.SignalTypeDetector(confidence_threshold=0.3)
    peak_result = method.run(peak, axis=axis)
    dip_result = method.run(dip, axis=axis)
    _record_signal_comparison(
        record_comparison, peak, peak_result, 2, 0.98 / 2.52, "Water-band peak"
    )
    _record_signal_comparison(
        record_comparison, dip, dip_result, 2, 1.04 / 1.66, "Water-band dip"
    )
    assert peak_result["signal_type"] == dip_result["signal_type"] == 2
    assert peak_result["confidence"] == pytest.approx(0.98 / 2.52, abs=1e-12, rel=0)
    assert dip_result["confidence"] == pytest.approx(1.04 / 1.66, abs=1e-12, rel=0)


def _monotone_paths(width):
    """Enumerate all admissible start-to-end paths for a small square grid."""
    pending = [((0, 0),)]
    while pending:
        path = pending.pop()
        i, j = path[-1]
        if i == j == width - 1:
            yield np.array(path)
        else:
            for di, dj in ((1, 0), (0, 1), (1, 1)):
                if i + di < width and j + dj < width:
                    pending.append((*path, (i + di, j + dj)))


@pytest.mark.parametrize("width", [5, 6])
def test_dtw_exhaustive_absolute_distance(width, check):
    rng = np.random.default_rng(744)
    reference = rng.normal(size=width)
    data = rng.normal(size=(4, width))
    expected = []
    paths = list(_monotone_paths(width))
    # Enumerating all paths gives the global optimum independently of the
    # dynamic programming recurrence or its tie handling.
    for row in data:
        costs = [
            np.abs(reference[path[:, 0]] - row[path[:, 1]]).sum() for path in paths
        ]
        best, second = np.argsort(costs)[:2]
        assert costs[second] - costs[best] > 1e-10
        i, j = paths[best].T
        expected.append(np.bincount(i, weights=row[j]) / np.bincount(i))
    model = roles.DynamicTimeWarpingAlignment(reference=reference).fit([reference])
    check(
        model.transform(data),
        expected,
        reference="Exhaustive monotone paths with NumPy L1 distance",
        seed=744,
    )


@pytest.mark.parametrize("n_segments,width,slack", [(2, 6, 2), (3, 5, 1), (4, 4, 1)])
def test_cow_exhaustive_correlation(n_segments, width, slack, check):
    """Every cow.m warping: shared boundary points, boundary i within slack * min(i, N - i)."""
    rng = np.random.default_rng(410)
    n = n_segments * width + 1
    reference = rng.normal(size=n)
    data = rng.normal(size=(4, n))
    targets = [reference[k * width : (k + 1) * width + 1] for k in range(n_segments)]
    interior = [
        range(
            k * width - slack * min(k, n_segments - k),
            k * width + slack * min(k, n_segments - k) + 1,
        )
        for k in range(1, n_segments)
    ]
    candidates = [
        np.r_[0, inner, n - 1]
        for inner in product(*interior)
        if all(
            abs(stop - start - width) <= slack
            for start, stop in pairwise(np.r_[0, inner, n - 1])
        )
    ]
    expected = []
    for row in data:

        def interpolated(row, boundaries):
            return [
                np.interp(
                    np.linspace(start, stop, width + 1),
                    np.arange(start, stop + 1),
                    row[start : stop + 1],
                )
                for start, stop in pairwise(boundaries)
            ]

        warped = [interpolated(row, cuts) for cuts in candidates]
        scores = [
            sum(np.corrcoef(ref, seg)[0, 1] for ref, seg in zip(targets, option))
            for option in warped
        ]
        best, second = np.argsort(scores)[-2:][::-1]
        assert scores[best] - scores[second] > 1e-10
        option = warped[best]
        expected.append(np.concatenate([option[0], *[seg[1:] for seg in option[1:]]]))
    model = roles.CorrelationOptimizedWarping(
        reference=reference, interval_size=width, max_shift=slack
    )
    check(
        model.fit([reference]).transform(data),
        expected,
        reference="Exhaustive cow.m warpings with NumPy interpolation and Pearson correlation",
        seed=410,
    )


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("components, intercept", [(1, False), (2, True)])
def test_saps_leading_pca_ridge_numpy(rotate, components, intercept, check):
    # The strongest diagonal direction is orthogonal to the old e1 start.
    source = np.array(list(product([-1.0, 1.0], repeat=4))) * [0.5, 4.0, 2.0, 0.25]
    rng = np.random.default_rng(814)
    if rotate:
        source = source @ np.linalg.qr(rng.normal(size=(4, 4)))[0]
    source = source + [1.0, -0.5, 2.0, 0.25]
    target = np.sin(source) + source @ rng.normal(size=(4, 4))
    heldout = rng.normal(size=(5, 4))
    center = source.mean(axis=0)
    _, _, directions = np.linalg.svd(source - center, full_matrices=False)
    score_weight, ridge = 2.4, 1.7

    def augment(data):
        scores = (data - center) @ directions[:components].T
        return np.hstack([data, score_weight * scores])

    # The penalty leaves the intercept free.
    design = augment(source)
    x_mean = intercept * design.mean(axis=0)
    y_mean = intercept * target.mean(axis=0)
    penalty = np.sqrt(ridge) * np.eye(design.shape[1])
    coef = np.linalg.lstsq(
        np.vstack((design - x_mean, penalty)),
        np.vstack((target - y_mean, np.zeros((len(penalty), 4)))),
        rcond=None,
    )[0]
    method = roles.ScoreAugmentedProjectionStandardization(
        n_components=components,
        score_weight=score_weight,
        fit_intercept=intercept,
        ridge=ridge,
    ).fit(source, X_target=target)
    check(
        method.transform(heldout),
        (augment(heldout) - x_mean) @ coef + y_mean,
        reference="NumPy SVD and augmented ridge least squares",
        seed=814,
    )


@pytest.mark.parametrize("features, trim_quantile", [(3, 0.75), (4, 0.8)])
def test_robust_direct_standardization_rejects_planted_outliers(
    features, trim_quantile, check
):
    rng = np.random.default_rng(413)
    source = rng.normal(size=(32, features))
    mapping = rng.normal(size=(features, features))
    bias = rng.normal(size=features)
    target = source @ mapping + bias
    corrupted = np.array([3, 11, 23, 28])
    target[corrupted] += np.array([36, -22, 43, -30])[:, None]
    heldout = rng.normal(size=(5, features))
    design = np.column_stack((source, np.ones(len(source))))
    initial = np.linalg.lstsq(design, target, rcond=None)[0]
    residuals = np.linalg.norm(design @ initial - target, axis=1)
    cutoff = np.quantile(residuals, trim_quantile, method="linear")
    keep = residuals <= cutoff
    assert not keep[corrupted].any()
    assert np.linalg.matrix_rank(design[keep]) == design.shape[1]

    method = roles.RobustDirectStandardization(
        trim_quantile=trim_quantile,
        max_iter=2,
        ridge=0.0,
        fit_intercept=True,
    ).fit(source, X_target=target)
    check(
        method.transform(heldout),
        heldout @ mapping + bias,
        reference="Planted affine map and NumPy least-squares trim witness",
        seed=413,
    )


@pytest.mark.parametrize("base", [0.0, 10.0, 0.5])
@pytest.mark.parametrize("auto_offset", [False, True])
def test_log_transform_numpy(base, auto_offset, check):
    train = np.array([[-2.25, 0.0, 1.0], [1.25, 3.0, -0.5]])
    query = np.array([[-4.0, -2.251, -1.75], [-0.5, 0.25, 4.25], [2.5, 3.0, 0.0]])
    offset, replacement = 0.5, 0.125
    fitted_offset = replacement - train.min() if auto_offset else offset
    shifted = query + fitted_offset
    expected = np.log(np.where(shifted > 0, shifted, replacement))
    if base:
        expected /= np.log(base)
    method = roles.LogTransform(
        base=base, offset=offset, auto_offset=auto_offset, min_value=replacement
    ).fit(train)
    check(method.transform(query), expected)


@pytest.mark.parametrize(
    "shape,kernel_size,alphas,scales",
    [
        ((4, 13), 3, (0.0, 0.1, 0.55), (0.75, 2.0)),
        ((7, 5), 9, (1.3, 0.09, 2.0), (3.0, 1.0, 0.4)),
        ((4, 1), 5, (0.0, 1.0), (1.5,)),
    ],
)
def test_fck_static_spatial_kernel_bank(shape, kernel_size, alphas, scales, check):
    x = np.random.default_rng(349).normal(size=shape)
    x[0] = 2.5
    x[1] = np.linspace(-1, 2, shape[1])
    x[2] = 0.0
    x[2, 0] = 1.0

    # A positive-offset half-kernel determines all weights by symmetry.
    # The fractional branch is antisymmetric and therefore already centered.
    offsets = np.arange(1, kernel_size // 2 + 1)
    bands = []
    for order, scale in product(alphas, scales):
        distances = offsets * scale
        envelope = np.exp(-(distances**2) / 18)
        if order < 0.1:
            kernel = np.r_[envelope[::-1], 1.0, envelope]
        else:
            positive = envelope * (distances + 1e-8) ** order
            kernel = np.r_[-positive[::-1], 0.0, positive]
        weights = kernel / (np.linalg.norm(kernel, ord=1) + 1e-8)
        bands.append(convolve1d(x, weights, axis=1, mode="nearest"))

    model = roles.FCKStaticTransformer(
        kernel_size=kernel_size, alphas=alphas, sigmas=scales
    )
    check(
        model.fit_transform(x),
        np.concatenate(bands, axis=1),
        reference="Explicit symmetric/antisymmetric fractional kernels",
        scipy="scipy.ndimage.convolve1d",
        input_shape=x.shape,
        seed=349,
    )


@pytest.fixture(params=[(3, 11), (5, 16)])
def filter_spectra(request):
    x = np.random.default_rng(815).normal(size=request.param)
    x[0] = np.linspace(-1, 2, x.shape[1]) ** 3
    x[1] = 0.0
    x[1, 0] = 2.0
    return x


@pytest.mark.parametrize("order,delta", [(1, 1), (2, 0.375), (4, 1.7)])
def test_derivate_numpy(filter_spectra, order, delta, check):
    x = filter_spectra
    expected = np.diff(x, n=order, axis=1) / delta**order
    check(
        roles.Derivate(order=order, delta=delta).fit_transform(x),
        expected,
        input_shape=x.shape,
    )


@pytest.mark.parametrize("edge_order,delta", [(1, 0.5), (2, 1.7)])
def test_first_derivative_numpy(filter_spectra, edge_order, delta, check):
    x = filter_spectra
    expected = np.gradient(x, delta, axis=1, edge_order=edge_order)
    model = roles.FirstDerivative(edge_order=edge_order, delta=delta)
    check(model.fit_transform(x), expected)


@pytest.mark.parametrize("edge_order,delta", [(1, 0.5), (2, 1.7)])
def test_second_derivative_numpy(filter_spectra, edge_order, delta, check):
    x = filter_spectra
    gradient = np.gradient(x, delta, axis=1, edge_order=edge_order)
    expected = np.gradient(gradient, delta, axis=1, edge_order=edge_order)
    model = roles.SecondDerivative(edge_order=edge_order, delta=delta)
    check(model.fit_transform(x), expected)


def test_norris_williams_requires_a_neighbour_at_each_channel():
    from n4m import N4MError

    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        roles.NorrisWilliams().fit_transform(np.ones((1, 7)))


@pytest.mark.parametrize("order", [1, 2])
def test_norris_williams_centered_gap(order):
    x = np.arange(21.0)[None, :] ** 2
    means = np.array([x[0, max(0, i - 2) : i + 3].mean() for i in range(21)])
    expected = means.copy()
    for _ in range(order):
        # Each residue class is a grid spaced five channels apart.
        for start in range(5):
            expected[start::5] = np.gradient(expected[start::5], 5.0)
    actual = roles.NorrisWilliams(derivative_order=order).fit_transform(x)
    np.testing.assert_array_equal(actual[0], expected)


@pytest.mark.parametrize(
    "segment,gap,derivative_order,delta",
    [(1, 1, 1, 1.0), (3, 2, 1, 0.6), (5, 3, 2, 1.3)],
)
def test_norris_williams_scipy(
    filter_spectra, segment, gap, derivative_order, delta, check
):
    weights = np.zeros(2 * gap + 1)
    weights[[0, -1]] = np.array([1.0, -1.0]) / (2 * gap * delta)
    expected = filter_spectra
    for _ in range(derivative_order):
        averaged = uniform_filter1d(expected, size=segment, axis=1, mode="nearest")
        expected = convolve1d(averaged, weights, axis=1, mode="nearest")
    model = roles.NorrisWilliams(
        formulation="smooth_then_difference",
        segment=segment, gap=gap, derivative_order=derivative_order, delta=delta
    )
    check(
        model.fit_transform(filter_spectra),
        expected,
        scipy="scipy.ndimage.uniform_filter1d and convolve1d",
    )


@pytest.mark.parametrize(
    "window_length,polyorder,deriv,delta,mode",
    [
        (5, 2, 0, 1.0, "mirror"),
        (7, 3, 2, 0.5, "interp"),
        (4, 2, 1, 1.7, "constant"),
        (5, 2, 1, 1.3, "nearest"),
        (6, 3, 0, 1.0, "wrap"),
    ],
)
def test_savitzky_golay_scipy(
    filter_spectra, window_length, polyorder, deriv, delta, mode, check
):
    params = {
        "window_length": window_length,
        "polyorder": polyorder,
        "deriv": deriv,
        "delta": delta,
        "mode": mode,
        "cval": -0.25,
    }
    expected = savgol_filter(filter_spectra, axis=1, **params)
    check(
        roles.SavitzkyGolay(**params).fit_transform(filter_spectra),
        expected,
        scipy="scipy.signal.savgol_filter",
    )


@pytest.mark.parametrize(
    "sigma,order,mode,truncate",
    [
        (0.6, 0, "reflect", 4.0),
        (1.3, 1, "nearest", 2.5),
        (1.7, 2, "constant", 3.0),
        (2.1, 3, "mirror", 4.0),
        (0.9, 0, "wrap", 2.0),
    ],
)
def test_gaussian_filter_scipy(filter_spectra, sigma, order, mode, truncate, check):
    params = {
        "sigma": sigma,
        "order": order,
        "mode": mode,
        "truncate": truncate,
        "cval": -0.5,
    }
    expected = gaussian_filter1d(filter_spectra, axis=1, **params)
    check(
        roles.Gaussian(**params).fit_transform(filter_spectra),
        expected,
        scipy="scipy.ndimage.gaussian_filter1d",
    )


def test_baseline_center_numpy(heldout, check):
    train, x = heldout
    model = roles.BaselineCenter().fit(train)
    expected = x - train.mean(axis=0)
    check(model.transform(x), expected, label="Unshifted held-out spectra")
    check(
        model.transform(x + 5.0), expected + 5.0, label="Held-out spectra shifted by +5"
    )


@pytest.mark.parametrize("bounds", [(-1.0, 1.0), (0.0, 1.0), (-3.0, 6.0)])
def test_normalize_sklearn(heldout, bounds, check):
    from sklearn.preprocessing import MinMaxScaler, normalize

    train, x = heldout
    if bounds == (-1.0, 1.0):
        _, norms = normalize(train, axis=0, return_norm=True)
        expected = x / norms
    else:
        expected = MinMaxScaler(feature_range=bounds).fit(train).transform(x)
    model = roles.Normalize(feature_min=bounds[0], feature_max=bounds[1]).fit(train)
    check(model.transform(x), expected)


def test_simple_scale_sklearn(heldout, check):
    from sklearn.preprocessing import MinMaxScaler

    train, x = heldout
    expected = MinMaxScaler().fit(train).transform(x)
    model = roles.SimpleScale().fit(train)
    check(model.transform(x), expected)


@pytest.mark.parametrize("method", ["sum", "abs_sum", "trapz"])
def test_area_normalization_scipy_numpy(heldout, method, check):
    from scipy.integrate import trapezoid

    train, x = heldout
    cancellation = np.zeros(x.shape[1])
    cancellation[1:3] = [1.0, -1.0]
    x = np.vstack((x, np.zeros(x.shape[1]), cancellation))
    if method == "trapz":
        areas = trapezoid(x, axis=1)
    else:
        areas = (np.abs(x) if method == "abs_sum" else x).sum(axis=1)
    expected = x / np.where(np.abs(areas) < 1e-10, 1.0, areas)[:, None]
    check(
        roles.AreaNormalization(method=method).fit(train).transform(x),
        expected,
        scipy="scipy.integrate.trapezoid" if method == "trapz" else None,
    )


def test_msc_scipy_numpy(heldout, check):
    from scipy.linalg import lstsq

    train, x = heldout
    reference = train.mean(axis=0)
    design = np.column_stack((np.ones(reference.size), reference))
    x = np.array([0.6, 1.25, 2.4, -0.8])[:, None] * reference + 0.05 * x
    x += np.array([2.0, -1.0, 3.0, 0.0])[:, None]
    offset, slope = lstsq(design, x.T, lapack_driver="gelsd")[0]
    expected = (x - offset[:, None]) / slope[:, None]
    check(
        roles.MSC().fit(train).transform(x),
        expected,
        scipy="scipy.linalg.lstsq (gelsd)",
    )


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_emsc_scipy_numpy(heldout, degree, check):
    from scipy.linalg import lstsq

    train, x = heldout
    reference = train.mean(axis=0)
    wavelengths = np.arange(reference.size, dtype=np.float64)
    # The EMSC model of Martens and Stark: constant plus powers 1..degree of the channel index.
    drift = np.polynomial.polynomial.polyvander(wavelengths, degree)
    design = np.column_stack((reference, drift))
    slope = np.array([0.6, 1.25, 2.4, -0.8])
    drift_weights = np.outer(
        np.arange(1, 5), (0.2 / wavelengths[-1]) ** np.arange(0, degree + 1)
    )
    x = slope[:, None] * reference + drift_weights @ drift.T + 0.05 * x
    fitted = lstsq(design, x.T, lapack_driver="gelsd")[0]
    expected = (x - (drift @ fitted[1:]).T) / fitted[0][:, None]
    check(
        roles.EMSC(degree=degree).fit(train).transform(x),
        expected,
        scipy="scipy.linalg.lstsq (gelsd)",
    )
