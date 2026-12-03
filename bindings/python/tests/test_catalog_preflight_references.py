# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent NumPy and SciPy witnesses through the caller-buffer C ABI."""

import ctypes as ct
import json
from itertools import permutations

import numpy as np
import pytest
from n4m import Context
from n4m._ffi import lib
from n4m._matrix import numpy_to_view
from n4m._types import Status
from numpy.lib.stride_tricks import sliding_window_view
from scipy import __version__ as scipy_version
from scipy.signal import savgol_coeffs
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency, f_oneway


def _double(x):
    return x.ctypes.data_as(ct.POINTER(ct.c_double))


def _int64(x):
    return x.ctypes.data_as(ct.POINTER(ct.c_int64))


def _int32(x):
    return x.ctypes.data_as(ct.POINTER(ct.c_int32))


def _mask(x):
    return x.ctypes.data_as(ct.POINTER(ct.c_uint8))


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.fixture
def measure(request, record_property):
    def compare(
        shape, reference, *, exact=(), numeric=(), scipy=False, seed=None, label=None
    ):
        metrics = []
        for name, actual, expected in exact:
            actual, expected = (
                np.asarray(actual),
                np.broadcast_to(expected, np.shape(actual)),
            )
            metrics.append(
                {
                    "name": f"{name} mismatches",
                    "value": int(np.count_nonzero(actual != expected)),
                    "tolerance": 0,
                }
            )
        for name, actual, expected, *tolerance in numeric:
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape, name
            assert not np.isinf(actual).any() and not np.isinf(expected).any(), name
            rtol, atol = tolerance or (2e-12, 2e-12)
            finite = np.isfinite(actual) & np.isfinite(expected)
            metrics.append(
                {
                    "name": f"{name} availability mismatches",
                    "value": int(
                        np.count_nonzero(np.isnan(actual) != np.isnan(expected))
                    ),
                    "tolerance": 0,
                }
            )
            if finite.any():
                delta = np.abs(actual[finite] - expected[finite])
                allowed = atol + rtol * np.abs(expected[finite])
                positive = allowed > 0
                metrics.append(
                    {
                        "name": f"{name} max. absolute error",
                        "value": float(delta.max()),
                        "tolerance": float(allowed.max()),
                    }
                )
                if positive.any():
                    metrics.append(
                        {
                            "name": f"{name} max. fraction of elementwise tolerance",
                            "value": float((delta[positive] / allowed[positive]).max()),
                            "tolerance": 1,
                        }
                    )
                if not positive.all():
                    metrics.append(
                        {
                            "name": f"{name} exact-zero mismatches",
                            "value": int(np.count_nonzero(delta[~positive])),
                            "tolerance": 0,
                        }
                    )
        case_name = request.node.name.removeprefix("test_")
        versions = f"NumPy {np.__version__}"
        if scipy:
            versions += f", SciPy {scipy_version}"
        case = {
            "label": f"{case_name} / {label}" if label else case_name,
            "shape": list(shape),
            "reference": {"name": reference, "language": "Python", "version": versions},
            "metrics": metrics,
        }
        if seed is not None:
            case["seed"] = seed
        record_property("n4m_case", json.dumps(case, allow_nan=False))
        for name, actual, expected in exact:
            np.testing.assert_array_equal(actual, expected, err_msg=name)
        for name, actual, expected, *tolerance in numeric:
            rtol, atol = tolerance or (2e-12, 2e-12)
            np.testing.assert_allclose(
                actual, expected, rtol=rtol, atol=atol, err_msg=name
            )

    return compare


@pytest.mark.parametrize("shape", [(17, 7), (9, 18)])
def test_preflight_pca_numpy(shape, measure):
    rng = np.random.default_rng(413)
    x = rng.normal(size=shape) * np.linspace(3, 0.6, shape[1]) + 0.2
    centered = x - x.mean(axis=0)
    _, singular, directions = np.linalg.svd(centered, full_matrices=False)
    spectrum = singular**2 / (len(x) - 1)
    k = 3
    expected_moments = np.array([spectrum.sum(), np.sum(spectrum**2)])
    scores, loadings = np.empty((len(x), k)), np.empty((k, x.shape[1]))
    energies, moments = np.empty(k), np.empty(2)
    unresolved, resolution = np.empty(k, dtype=np.uint8), ct.c_double()
    with Context() as ctx:
        args = (
            ctx.handle,
            ct.byref(numpy_to_view(x)),
            k,
            ct.byref(numpy_to_view(scores)),
            ct.byref(numpy_to_view(loadings)),
            _double(energies),
            _double(moments),
        )
        assert (
            lib.n4m_preflight_pca_compute_resolved(
                *args, ct.byref(resolution), _mask(unresolved)
            )
            == Status.OK
        )
        for resolve in (True, False):
            if not resolve:
                assert lib.n4m_preflight_pca_compute(*args) == Status.OK
            signs = np.sign(np.sum(loadings * directions[:k], axis=1))
            measure(
                shape,
                "NumPy centered SVD",
                seed=413,
                label="Resolved ABI" if resolve else "Base ABI",
                exact=[("unresolved component flags", unresolved, 0)]
                if resolve
                else (),
                numeric=[
                    ("eigenvalues", energies, spectrum[:k]),
                    ("full spectral moments", moments, expected_moments),
                    (
                        "loading subspace projector",
                        loadings.T @ loadings,
                        directions[:k].T @ directions[:k],
                    ),
                    (
                        "scores aligned by component sign",
                        scores,
                        (centered @ directions[:k].T) * signs,
                    ),
                ]
                + (
                    [
                        (
                            "resolution threshold",
                            resolution.value,
                            16 * max(shape) * np.finfo(float).eps * spectrum[0],
                            2e-12,
                            0,
                        )
                    ]
                    if resolve
                    else []
                ),
            )
            _close(scores, centered @ loadings.T)


@pytest.mark.parametrize("masked", [False, True])
def test_preflight_repeatability_numpy(masked, measure):
    rng = np.random.default_rng(951)
    reps = 3
    id_codes = np.array([-12, 0, 7, 37, 61], dtype=np.int64)
    groups = np.repeat(id_codes, reps)
    cube = rng.normal(size=(len(id_codes), reps, 4))
    cube += np.arange(len(id_codes))[:, None, None] * [0.4, 1.3, 0.0, -0.5]
    x = cube.reshape(-1, cube.shape[-1])
    valid = np.ones_like(x, dtype=np.uint8)
    if masked:
        valid[2, 1] = 0
    expected_sd, expected_icc = [], []
    for channel, values in enumerate(x.T):
        units = [
            values[(groups == code) & (valid[:, channel] != 0)] for code in id_codes
        ]
        ss_within = sum(np.sum((unit - unit.mean()) ** 2) for unit in units)
        ms_within = ss_within / sum(len(unit) - 1 for unit in units)
        expected_sd.append(np.sqrt(ms_within))
        if masked and channel == 1:
            expected_icc.append(np.nan)
        else:
            ms_between = reps * np.var([unit.mean() for unit in units], ddof=1)
            expected_icc.append(
                (ms_between - ms_within) / (ms_between + (reps - 1) * ms_within)
            )
    sd, icc = np.empty(4), np.empty(4)
    counts, band_status = np.empty(4, dtype=np.int64), np.empty(4, dtype=np.int32)
    with Context() as ctx:
        assert (
            lib.n4m_preflight_repeatability_compute(
                ctx.handle,
                ct.byref(numpy_to_view(x)),
                _int64(groups),
                _mask(valid),
                _double(sd),
                _double(icc),
                _int64(counts),
                _int32(band_status),
            )
            == Status.OK
        )
    measure(
        x.shape,
        "NumPy one-way ANOVA and pooled within-unit variance",
        seed=951,
        exact=[
            ("per-band unit counts", counts, len(id_codes)),
            ("per-band status", band_status, [0, 2 if masked else 0, 0, 0]),
        ],
        numeric=[
            ("within-unit standard deviations", sd, expected_sd),
            ("ICC", icc, expected_icc),
        ],
    )


def test_preflight_summary_numpy(measure):
    values = np.array([2.0, -6.0, 9.0, 17.0, np.nan, -1.0, 2.0, 10.0, 4.0])
    valid = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1], dtype=np.uint8)
    measured = values[valid.astype(bool)]
    expected = [
        len(measured),
        measured.min(),
        measured.max(),
        measured.mean(),
        measured.std(ddof=1),
        *np.quantile(measured, [0.25, 0.5, 0.75], method="linear"),
    ]
    actual = np.empty(8)
    with Context() as ctx:
        assert (
            lib.n4m_preflight_summary_compute(
                ctx.handle,
                _double(values),
                _mask(valid),
                len(values),
                _double(actual),
            )
            == Status.OK
        )
    measure(
        values.shape,
        "NumPy masked summary and linear quantiles",
        numeric=[("summary vector", actual, expected)],
    )


@pytest.mark.parametrize("categorical", [False, True])
def test_preflight_neighbors_and_local_contrast_scipy(categorical, measure):
    x = np.array([[0, 0], [1, 0], [0, 2], [1, 3], [3, 0], [-1, 0], [3, 4]], dtype=float)
    groups = np.array([10, 10, 12, 12, 12, 15, 15], dtype=np.int64)
    targets = np.array([0, 1, 0, 1, 2, 1, 2], dtype=float)
    distances = cdist(x, x)
    admissible = groups[:, None] != groups
    order = np.argsort(np.where(admissible, distances, np.inf), axis=1, kind="stable")[
        :, :5
    ]
    available = np.take_along_axis(admissible, order, axis=1)
    expected_idx = np.where(available, order, -1)
    expected_distance = np.where(
        available, np.take_along_axis(distances, order, axis=1), np.nan
    )
    output_idx = np.full(order.shape, -1, dtype=np.int64)
    output_distance = np.empty(order.shape)
    actual = np.empty(4)
    with Context() as ctx:
        view = numpy_to_view(x)
        assert (
            lib.n4m_preflight_nearest_neighbors(
                ctx.handle,
                ct.byref(view),
                ct.byref(view),
                _int64(groups),
                _int64(groups),
                order.shape[1],
                _int64(output_idx),
                _double(output_distance),
            )
            == Status.OK
        )
        assert (
            lib.n4m_preflight_local_contrast(
                ctx.handle,
                _double(targets),
                _int64(output_idx),
                _int64(groups),
                len(x),
                order.shape[1],
                int(categorical),
                _double(actual),
            )
            == Status.OK
        )
    if categorical:
        matches = targets[:, None] == targets
        observed = np.sum(
            available & (targets[:, None] == targets[order]), axis=1
        ) / available.sum(axis=1)
        baseline = np.sum(admissible & matches, axis=1) / admissible.sum(axis=1)
        expected = [
            1 - (1 - observed.mean()) / (1 - baseline.mean()),
            1,
            observed.mean(),
            baseline.mean(),
        ]
    else:
        disagreement = np.where(available, (targets[:, None] - targets[order]) ** 2, 0)
        observed = np.mean(disagreement.sum(axis=1) / available.sum(axis=1))
        expected = [1 - observed / (2 * targets.var(ddof=1)), 1, np.nan, np.nan]
    measure(
        x.shape,
        "SciPy Euclidean distances and NumPy local contrast",
        scipy=True,
        exact=[("nearest-neighbor row indices", output_idx, expected_idx)],
        numeric=[
            ("neighbor distances", output_distance, expected_distance),
            ("local contrast", actual, expected),
        ],
    )


@pytest.mark.parametrize("width,degree", [(5, 2), (7, 3)])
def test_preflight_noise_scipy(width, degree, measure):
    x = np.random.default_rng(414).normal(size=(6, 12)) + np.arange(12) * 0.04
    valid = np.ones_like(x, dtype=np.uint8)
    valid[0, 6] = valid[3, 8] = 0
    weights = savgol_coeffs(width, degree, use="dot")
    residual_kernel = np.eye(width)[width // 2] - weights
    gain = np.linalg.norm(residual_kernel)
    windows = sliding_window_view(x, width, axis=1)
    valid_windows = sliding_window_view(valid, width, axis=1).all(axis=2)
    residual = np.where(valid_windows, windows @ residual_kernel, np.nan)
    expected = np.pad(
        np.sqrt(np.nanmean(residual**2, axis=0)) / gain,
        width // 2,
        constant_values=np.nan,
    )
    count = np.pad(valid_windows.sum(axis=0), width // 2)
    actual, counts, global_noise = (
        np.empty(x.shape[1]),
        np.empty(x.shape[1], dtype=np.int64),
        np.empty(2),
    )
    with Context() as ctx:
        assert (
            lib.n4m_preflight_noise_proxy_compute(
                ctx.handle,
                ct.byref(numpy_to_view(x)),
                _mask(valid),
                width,
                degree,
                _double(actual),
                _int64(counts),
                _double(global_noise),
            )
            == Status.OK
        )
    measure(
        x.shape,
        "SciPy Savitzky–Golay residual kernel and masked NumPy RMS",
        scipy=True,
        seed=414,
        exact=[("per-band valid window counts", counts, count)],
        numeric=[
            ("noise by band", actual, expected),
            (
                "global noise and residual gain",
                global_noise,
                [np.sqrt(np.nanmean(residual**2)) / gain, gain],
            ),
        ],
    )


def test_preflight_grouped_snv_numpy(measure):
    x = np.array(
        [
            [1.0, -3.0, 0, 1],
            [1.0, 1, 1, 1],
            [-1.0, 2, 3, 5],
            [-8.0, 7, 5, 1],
            [2.0, 3, 4, 9],
        ]
    )
    group = np.array([0, 2, 2, 0, 1], dtype=np.int64)
    scale = x.std(axis=1, keepdims=True)
    normalized = (x - x.mean(axis=1, keepdims=True)) / np.where(scale > 0, scale, 1)
    expected = np.stack([normalized[group == i].mean(axis=0) for i in range(3)])
    actual = np.empty_like(expected)
    bounds = np.empty(len(expected))
    with Context() as ctx:
        assert (
            lib.n4m_preflight_snv_compute(
                ctx.handle,
                ct.byref(numpy_to_view(x)),
                _int64(group),
                len(expected),
                ct.byref(numpy_to_view(actual)),
                _double(bounds),
            )
            == Status.OK
        )
    measure(
        x.shape,
        "NumPy row SNV and group means",
        numeric=[("group mean SNV spectra", actual, expected)],
    )
    assert np.all((bounds >= 0) & (bounds < 1e-12))


def test_preflight_tolerance_pairs_scipy(measure):
    query = np.array([[0.0, 1, 3], [3.0, 0, -1], [2.0, 2, 3]])
    reference = np.array([[0.0, 1, 2], [3.0, 1, -2], [1.0, 2, 3], [5.0, 2, 5]])
    q_groups = np.array([0, 1, 0], dtype=np.int64)
    r_groups = np.array([2, 1, 2, 3], dtype=np.int64)
    eligible = q_groups[:, None] != r_groups
    distances = cdist(query, reference) / np.sqrt(query.shape[1])
    tolerance = 0.9
    keep = eligible & (distances <= tolerance)
    expected_idx = np.argwhere(keep)
    idx = np.empty(expected_idx.shape, dtype=np.int64)
    out = np.empty(len(idx))
    q_flags, r_flags = (
        np.empty(len(query), dtype=np.uint8),
        np.empty(len(reference), dtype=np.uint8),
    )
    counts = np.empty(2, dtype=np.int64)
    with Context() as ctx:
        assert (
            lib.n4m_preflight_pairs_within_tolerance(
                ctx.handle,
                ct.byref(numpy_to_view(query)),
                ct.byref(numpy_to_view(reference)),
                _int64(q_groups),
                _int64(r_groups),
                tolerance,
                len(idx),
                _int64(idx),
                _double(out),
                _mask(q_flags),
                _mask(r_flags),
                _int64(counts),
            )
            == Status.OK
        )
    measure(
        query.shape,
        "SciPy Euclidean RMS distances and NumPy tolerance predicate",
        scipy=True,
        exact=[
            ("ordered eligible pairs", idx, expected_idx),
            ("pair counts", counts, [keep.sum(), eligible.sum()]),
            ("query match flags", q_flags, keep.any(axis=1)),
            ("reference match flags", r_flags, keep.any(axis=0)),
        ],
        numeric=[("matched pair RMS distances", out, distances[keep])],
    )


def _association(groups, targets, categorical):
    levels = np.unique(groups)
    classes = np.unique(targets)
    cells = [targets[groups == level] for level in levels]
    if categorical:
        counts = np.array(
            [[np.count_nonzero(cell == val) for val in classes] for cell in cells]
        )
        result = chi2_contingency(counts, correction=False)
        return (
            result.statistic / (len(targets) * (min(counts.shape) - 1)),
            result.statistic,
            result.dof,
            np.nan,
        )
    grand_mean = targets.mean()
    between = sum(len(cell) * (cell.mean() - grand_mean) ** 2 for cell in cells)
    return (
        between / np.sum((targets - grand_mean) ** 2),
        f_oneway(*cells).statistic,
        len(cells) - 1,
        len(targets) - len(cells),
    )


@pytest.fixture(params=[False, True])
def factor_problem(request):
    categorical = request.param
    groups = np.array([14, 14, 14, 9, 9, 9, -1, -1], dtype=np.int64)
    targets = np.array([1.0, 2.0, 3, 3, 4, 6, 4, 9])
    if categorical:
        targets = np.array([0.0, 0, 1, 0, 0, 1, 2, 2])
    return groups, targets, categorical


def _distinct_permutations(values):
    return set(permutations(values))


def test_preflight_factor_association_scipy(factor_problem, measure):
    groups, targets, categorical = factor_problem
    observed, statistic, df1, df2 = _association(groups, targets, categorical)
    effect = np.sqrt(observed) if categorical else observed
    seed, samples = 59, 31
    rng = np.random.default_rng(seed)
    permuted = np.array(
        [
            _association(groups, rng.permutation(targets), categorical)[0]
            for _ in range(samples)
        ]
    )
    exceed = np.count_nonzero(permuted >= observed - np.sqrt(np.finfo(float).eps))
    arrangements = min(
        len(_distinct_permutations(groups)), len(_distinct_permutations(targets))
    )
    expected = [
        effect,
        statistic,
        df1,
        df2,
        len(np.unique(groups)),
        len(np.unique(targets)),
        np.log10(arrangements),
        (exceed + 1) / (samples + 1),
    ]
    out, counts = np.empty(8), np.empty(2, dtype=np.int64)
    with Context() as ctx:
        assert (
            lib.n4m_preflight_factor_association(
                ctx.handle,
                _int64(groups),
                _double(targets),
                len(groups),
                int(categorical),
                samples,
                seed,
                _double(out),
                _int64(counts),
            )
            == Status.OK
        )
    measure(
        (len(groups), 1),
        "SciPy ANOVA or contingency test and NumPy PCG64 permutations",
        scipy=True,
        seed=seed,
        exact=[("Monte Carlo permutation counts", counts, [exceed, samples])],
        numeric=[("association statistics and probability", out, expected)],
    )


def test_exact_factor_association_scipy(factor_problem, measure):
    groups, targets, categorical = factor_problem
    level_orders, value_orders = (
        _distinct_permutations(groups),
        _distinct_permutations(targets),
    )
    if len(level_orders) <= len(value_orders):
        scores = [
            _association(np.asarray(levels), targets, categorical)[0]
            for levels in level_orders
        ]
    else:
        scores = [
            _association(groups, np.asarray(values), categorical)[0]
            for values in value_orders
        ]
    scores = np.asarray(scores)
    observed = _association(groups, targets, categorical)[0]
    tolerance = np.sqrt(np.finfo(float).eps)
    expected = [
        len(scores),
        np.mean(scores >= observed - tolerance),
        np.mean(scores >= scores.max() - tolerance),
        scores.max(),
    ]
    actual = np.empty(4)
    with Context() as ctx:
        call = lib.n4m_stats_factor_association_exact
        args = (
            ctx.handle,
            _int64(groups),
            _double(targets),
            len(groups),
            int(categorical),
        )
        assert call(*args, len(scores), _double(actual)) == Status.OK
        measure(
            (len(groups), 1),
            "Exact distinct permutations with SciPy ANOVA or contingency test",
            scipy=True,
            exact=[("enumerated arrangements", actual[0], expected[0])],
            numeric=[("exact p-value and attainable effect", actual[1:], expected[1:])],
        )
        assert call(*args, len(scores) - 1, _double(actual)) == Status.ERR_UNSUPPORTED
