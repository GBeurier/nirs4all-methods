# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live reference comparisons for regression scores and PCA diagnostics."""

import json
from importlib.metadata import version

import numpy as np
import pytest
from n4m.metrics.scoring import nirs_metrics
from n4m.outlier_detection import hotelling_t2, q_residuals
from scipy.stats import f, norm
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def _receipt(record_property, label, seed, shape, reference, packages, metrics, *, route=None):
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": label,
                "route": route,
                "seed": seed,
                "shape": list(shape),
                "reference": {
                    "name": reference,
                    "language": "Python",
                    "version": ", ".join(
                        f"{package} {version(package)}" for package in packages
                    ),
                },
                "metrics": [
                    {"name": name, "value": float(value), "tolerance": tol}
                    for name, value, tol in metrics
                ],
            }
        ),
    )


@pytest.mark.parametrize(
    ("seed", "rows", "errors"),
    [(614, 11, "biased"), (615, 38, "heteroscedastic"), (616, 23, "perfect")],
)
def test_regression_metrics_live_sklearn_numpy(seed, rows, errors, record_property):
    rng = np.random.default_rng(seed)
    truth = rng.lognormal(mean=1.2, sigma=0.5, size=rows)
    if errors == "biased":
        prediction = truth + rng.normal(0.7, 0.9, rows)
    elif errors == "heteroscedastic":
        prediction = truth + rng.normal(size=rows) * truth
    else:
        prediction = truth.copy()
    rmse = root_mean_squared_error(truth, prediction)
    residual = prediction - truth
    sep = residual.std(ddof=1)
    q1, q3 = np.quantile(truth, [0.25, 0.75])
    expected = np.array(
        [
            rmse,
            mean_absolute_error(truth, prediction),
            residual.mean(),
            sep,
            truth.std(ddof=1) / sep if sep else np.inf,
            (q3 - q1) / rmse if rmse else np.inf,
            r2_score(truth, prediction),
            rmse / truth.mean(),
        ]
    )
    actual = nirs_metrics(truth, prediction)
    names = ("RMSE", "MAE", "bias", "SEP", "RPD", "RPIQ", "R²", "NRMSE")
    measures = [
        (f"{name} absolute error", abs(actual[i] - expected[i]), 1e-12)
        for i, name in enumerate(names)
        if np.isfinite(expected[i]) and np.isfinite(actual[i])
    ]
    measures.append(
        (
            "metric finiteness or infinity sign mismatches",
            np.count_nonzero(
                (np.isfinite(actual) != np.isfinite(expected))
                | (np.isinf(expected) & (actual != expected))
            ),
            0,
        )
    )
    _receipt(
        record_property,
        errors,
        seed,
        truth.shape,
        "scikit-learn regression metrics and NumPy moments",
        ("numpy", "scikit-learn"),
        measures,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "alpha"),
    [(715, 26, 7, 2, 0.05), (826, 13, 19, 3, 0.1), (937, 32, 4, 1, 0.01)],
)
def test_hotelling_live_numpy_scipy(
    seed, rows, columns, components, alpha, record_property
):
    rng = np.random.default_rng(seed)
    spectra = rng.normal(size=(rows, columns)) * np.linspace(0.5, 3, columns)
    u, _, _ = np.linalg.svd(spectra - spectra.mean(axis=0), full_matrices=False)
    score = (rows - 1) * np.sum(u[:, :components] ** 2, axis=1)
    limit = components * (rows**2 - 1) / (rows * (rows - components))
    limit *= f.isf(alpha, components, rows - components)
    actual_score, actual_limit = hotelling_t2(spectra, components, alpha)
    measures = [
        ("max. absolute T² error", np.max(np.abs(actual_score - score)), 1e-10),
        ("absolute upper control limit error", abs(actual_limit - limit), 1e-10),
    ]
    _receipt(
        record_property,
        f"Hotelling T², alpha={alpha}",
        seed,
        spectra.shape,
        "NumPy SVD and scipy.stats.f.isf",
        ("numpy", "scipy"),
        measures,
    )
    np.testing.assert_allclose(actual_score, score, atol=1e-10, rtol=0)
    assert abs(actual_limit - limit) <= 1e-10


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "alpha"),
    [(712, 35, 7, 2, 0.1), (824, 12, 16, 3, 0.12), (936, 32, 4, 1, 0.05)],
)
def test_q_residuals_live_numpy_scipy(
    seed, rows, columns, components, alpha, record_property
):
    rng = np.random.default_rng(seed)
    spectra = rng.normal(size=(rows, columns)) * np.linspace(0.5, 3, columns)
    centered = spectra - spectra.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:components]
    score = np.sum((centered - centered @ basis.T @ basis) ** 2, axis=1)
    eig = singular[components:] ** 2 / (rows - 1)
    theta1, theta2, theta3 = (np.sum(eig**k) for k in (1, 2, 3))
    h0 = 1 - 2 * theta1 * theta3 / (3 * theta2**2)
    base = 1 + h0 * (
        norm.isf(alpha) * np.sqrt(2 * theta2) / theta1 + (h0 - 1) * theta2 / theta1**2
    )
    assert base > 0
    limit = theta1 * base ** (1 / h0)
    actual_score, actual_limit = q_residuals(spectra, components, alpha)
    limit_tolerance = 1e-12 + 1e-10 * abs(limit)
    measures = [
        ("max. absolute Q residual error", np.max(np.abs(actual_score - score)), 1e-9),
        ("absolute upper control limit error", abs(actual_limit - limit), limit_tolerance),
    ]
    _receipt(
        record_property,
        f"Q residuals, alpha={alpha}",
        seed,
        spectra.shape,
        "NumPy SVD and Jackson–Mudholkar formula with scipy.stats.norm.isf",
        ("numpy", "scipy"),
        measures,
    )
    np.testing.assert_allclose(actual_score, score, atol=1e-9, rtol=0)
    assert abs(actual_limit - limit) <= limit_tolerance


def _hex_floats(values):
    from struct import unpack

    return np.array([unpack(">d", bytes.fromhex(value))[0] for value in values])


@pytest.mark.parametrize(
    ("seed", "sizes", "features", "shift"),
    [(342, [7, 11], 1, 0.3), (518, [8, 11, 6], 4, 1.0), (619, [6, 9], 7, 2.0)],
)
def test_energy_distance_live_scipy_c_abi(
    seed, sizes, features, shift, record_property
):
    import ctypes as ct

    from n4m._ffi import lib
    from n4m._matrix import numpy_to_view
    from pls4all import Context

    from parity.generators.domain_shift_v1 import energy_case

    rng = np.random.default_rng(seed)
    codes = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    spectra = rng.normal(size=(codes.size, features)) + shift * codes[:, None]
    permutations = 149
    expected = energy_case("live", spectra, codes, len(sizes), permutations, seed)
    group_count = len(sizes)
    output = np.empty((3, group_count * group_count))
    statistic = np.empty(5)
    counts = np.empty(3, dtype=np.int64)
    double = ct.POINTER(ct.c_double)

    with Context() as ctx:
        status = lib.n4m_stats_energy_distance(
            ctx.handle,
            ct.byref(numpy_to_view(spectra)),
            codes.ctypes.data_as(ct.POINTER(ct.c_int64)),
            group_count,
            permutations,
            seed,
            output[0].ctypes.data_as(double),
            output[1].ctypes.data_as(double),
            output[2].ctypes.data_as(double),
            statistic.ctypes.data_as(double),
            counts.ctypes.data_as(ct.POINTER(ct.c_int64)),
        )
    assert status == 0
    comparisons = [
        ("group pairwise energy", output[0], _hex_floats(expected["energy_hex"])),
        (
            "group mean distances",
            output[2],
            _hex_floats(expected["mean_distances_hex"]),
        ),
        ("test statistic", statistic[:1], _hex_floats(expected["statistic_hex"])),
        (
            "log distinct assignments",
            statistic[2:3],
            _hex_floats(expected["log10_distinct_hex"]),
        ),
        ("permutation p-value", statistic[3:4], _hex_floats(expected["p_value_hex"])),
    ]
    error_counts = np.count_nonzero(
        counts[:2] != [expected["n_at_least_observed"], permutations]
    )
    measurements = [
        (f"{name} max. absolute error", np.max(np.abs(actual - reference)), 1e-11)
        for name, actual, reference in comparisons
    ]
    measurements.append(("permutation count mismatches", error_counts, 0))
    _receipt(
        record_property,
        f"Native C ABI with group sizes {sizes}",
        seed,
        spectra.shape,
        "SciPy cdist with independent energy statistic and NumPy permutations",
        ("numpy", "scipy"),
        measurements,
        route="native_c_abi",
    )
    assert error_counts == 0
    for name, actual, reference in comparisons:
        np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=0, err_msg=name)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "folds"),
    [(742, 30, 7, 3, 5), (949, 15, 20, 2, 4), (236, 36, 3, 3, 6)],
)
def test_pca_monitor_live_numpy_c_abi(
    seed, rows, columns, components, folds, record_property
):
    import ctypes as ct
    from fractions import Fraction

    from n4m._ffi import lib
    from n4m._matrix import numpy_to_view
    from pls4all import Context

    from parity.generators.domain_shift_v1 import monitor_case

    rng = np.random.default_rng(seed)
    train = rng.normal(size=(rows, columns)) * np.linspace(0.5, 2, columns)
    probe = rng.normal(size=(10, columns)) + np.linspace(0.1, 1.0, columns)
    alpha = Fraction(1, 10)
    expected = monitor_case("live", train, probe, components, folds, alpha)
    outputs = [np.empty(n) for n in (components, rows, rows, len(probe), len(probe))]
    effective = ct.c_int32()
    counts = np.empty(6, dtype=np.int64)
    summary = np.empty(13)
    double = ct.POINTER(ct.c_double)

    with Context() as ctx:
        status = lib.n4m_stats_pca_monitor(
            ctx.handle,
            ct.byref(numpy_to_view(train)),
            ct.byref(numpy_to_view(probe)),
            components,
            folds,
            float(alpha),
            *(array.ctypes.data_as(double) for array in outputs),
            ct.byref(effective),
            counts.ctypes.data_as(ct.POINTER(ct.c_int64)),
            summary.ctypes.data_as(double),
        )
    assert status == 0
    fields = (
        "eigenvalues",
        "reference_t2",
        "reference_q",
        "monitored_t2",
        "monitored_q",
        "out",
    )
    comparisons = [
        (field, actual, _hex_floats(expected[field + "_hex"]))
        for field, actual in zip(fields, [*outputs, summary[:5]], strict=True)
    ]
    error_counts = np.count_nonzero(counts != expected["counts"])
    measurements = [
        (f"{name} max. absolute error", np.max(np.abs(actual - reference)), 1e-10)
        for name, actual, reference in comparisons
    ]
    measurements.extend(
        [
            ("exceedance and near-tie count mismatches", error_counts, 0),
            (
                "effective PCA rank error",
                abs(effective.value - expected["effective_k"]),
                0,
            ),
        ]
    )
    _receipt(
        record_property,
        f"Native C ABI with {folds} calibration folds",
        seed,
        train.shape,
        "NumPy SVD and Fraction exact centering",
        ("numpy",),
        measurements,
        route="native_c_abi",
    )
    assert error_counts == 0
    assert effective.value == expected["effective_k"]
    for name, actual, reference in comparisons:
        np.testing.assert_allclose(actual, reference, atol=1e-10, rtol=0, err_msg=name)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "scheme"),
    [
        (145, 18, 3, "unrestricted"),
        (246, 30, 7, "stratified"),
        (367, 24, 4, "freedman_lane"),
    ],
)
def test_permanova_live_numpy_c_abi(seed, rows, columns, scheme, record_property):
    import ctypes as ct

    from n4m._ffi import lib
    from n4m._matrix import numpy_to_view
    from pls4all import Context

    from parity.generators.permanova_v1 import (
        PERMUTATIONS,
        decompose,
        freedman_lane,
        log10_distinct,
        permanova_counts,
    )

    rng = np.random.default_rng(seed)
    term = np.arange(rows, dtype=np.int64) % 3
    strata = np.repeat(np.arange(3, dtype=np.int64), rows // 3)
    spectra = rng.normal(size=(rows, columns)) + 0.3 * term[:, None]
    spectra += np.linspace(-1, 1, columns) * strata[:, None]
    permutation_counts = np.empty(2, dtype=np.int64)
    scale = ct.c_int32()
    double = ct.POINTER(ct.c_double)
    integer = ct.POINTER(ct.c_int64)
    suite = ct.byref(numpy_to_view(spectra))
    if scheme == "freedman_lane":
        out = np.empty(14)
        expected = freedman_lane(spectra, term, [strata], seed)
        wanted_b = expected["b"]
        with Context() as ctx:
            status = lib.n4m_stats_permanova_freedman_lane(
                ctx.handle,
                suite,
                term.ctypes.data_as(integer),
                strata.ctypes.data_as(integer),
                1,
                PERMUTATIONS,
                seed,
                out.ctypes.data_as(double),
                permutation_counts.ctypes.data_as(integer),
                ct.byref(scale),
            )
        assert status == 0
        ss_fields = ("ss_total", "ss_reduced", "ss_term", "ss_residual")
        rank_errors = abs(out[9] - expected["rank_reduced"])
        p_index = 11
        distinct_error = abs(out[10] - log10_distinct(np.arange(rows), np.zeros(rows)))
    else:
        out = np.empty(15)
        restricted = scheme == "stratified"
        grouping = strata if restricted else np.zeros(rows, dtype=np.int64)
        expected = decompose(spectra, term, grouping)
        wanted_b = permanova_counts(spectra, term, grouping, seed)
        with Context() as ctx:
            status = lib.n4m_stats_permanova(
                ctx.handle,
                suite,
                term.ctypes.data_as(integer),
                grouping.ctypes.data_as(integer) if restricted else None,
                PERMUTATIONS,
                seed,
                out.ctypes.data_as(double),
                permutation_counts.ctypes.data_as(integer),
                ct.byref(scale),
            )
        assert status == 0
        ss_fields = ("ss_total", "ss_strata", "ss_term", "ss_residual")
        rank_errors = abs(out[9] - len(set(term))) + abs(out[10] - len(set(grouping)))
        p_index = 12
        distinct_error = abs(out[11] - log10_distinct(term, grouping))
    sum_squares = np.ldexp(out[:4], scale.value)
    reference_ss = np.array([expected[field] for field in ss_fields])
    ss_error = np.max(np.abs(sum_squares - reference_ss))
    f_error = abs(out[6] - expected["pseudo_f"])
    p_error = abs(out[p_index] - (1 + wanted_b) / (1 + PERMUTATIONS))
    rank_errors += abs(out[7] - expected["df_term"]) + abs(
        out[8] - expected["df_residual"]
    )
    count_error = np.count_nonzero(permutation_counts != [wanted_b, PERMUTATIONS])
    measures = [
        ("max. absolute sum-of-squares error", ss_error, 1e-10),
        ("absolute pseudo-F error", f_error, 1e-10),
        ("absolute p-value error", p_error, 1e-12),
        ("log distinct assignments error", distinct_error, 1e-12),
        ("degrees of freedom and rank errors", rank_errors, 0),
        ("permutation count mismatches", count_error, 0),
    ]
    _receipt(
        record_property,
        f"Native C ABI with {scheme} permutations",
        seed,
        spectra.shape,
        "NumPy least squares and PCG64 permutations",
        ("numpy",),
        measures,
        route="native_c_abi",
    )
    for name, error, tolerance in measures:
        assert error <= tolerance, name


@pytest.mark.parametrize(
    ("seed", "sizes", "features"),
    [(387, [6, 9], 3), (478, [5, 6, 8], 7), (586, [21, 13, 9], 4)],
)
def test_permdisp_live_numpy_scipy_c_abi(seed, sizes, features, record_property):
    import ctypes as ct

    from n4m._ffi import lib
    from n4m._matrix import numpy_to_view
    from pls4all import Context

    from parity.generators.permanova_v1 import PERMUTATIONS, permdisp_reference

    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    spectra = rng.normal(size=(groups.size, features)) * (0.5 + groups[:, None] * 0.5)
    spectra += groups[:, None]
    expected = permdisp_reference(spectra, groups, seed)
    out = np.empty(8)
    distance = np.empty(groups.size)
    means = np.empty(groups.size)
    counts = np.empty(2, dtype=np.int64)
    exponent = ct.c_int32()
    double = ct.POINTER(ct.c_double)
    integer = ct.POINTER(ct.c_int64)
    with Context() as ctx:
        status = lib.n4m_stats_permdisp(
            ctx.handle,
            ct.byref(numpy_to_view(spectra)),
            groups.ctypes.data_as(integer),
            PERMUTATIONS,
            seed,
            distance.ctypes.data_as(double),
            means.ctypes.data_as(double),
            out.ctypes.data_as(double),
            counts.ctypes.data_as(integer),
            ct.byref(exponent),
        )
    assert status == 0
    dst_error = np.max(
        np.abs(np.ldexp(distance, exponent.value) - expected["distances"])
    )
    mean_error = np.max(
        np.abs(
            np.ldexp(means[: len(sizes)], exponent.value)
            - expected["group_mean_distances"]
        )
    )
    measures = [
        ("max. absolute centroid distance error", dst_error, 1e-11),
        ("max. absolute group mean distance error", mean_error, 1e-11),
        ("absolute F error", abs(out[0] - expected["f"]), 1e-10),
        (
            "absolute p-value error",
            abs(out[5] - (1 + expected["b"]) / (1 + PERMUTATIONS)),
            1e-12,
        ),
        (
            "log distinct assignments error",
            abs(out[4] - expected["log10_distinct"]),
            1e-12,
        ),
        (
            "degrees of freedom and group count mismatches",
            np.count_nonzero(
                out[1:4] != [expected["df1"], expected["df2"], len(sizes)]
            ),
            0,
        ),
        (
            "permutation count mismatches",
            np.count_nonzero(counts != [expected["b"], PERMUTATIONS]),
            0,
        ),
    ]
    _receipt(
        record_property,
        f"Native C ABI with group sizes {sizes}",
        seed,
        spectra.shape,
        "NumPy centroid distances and residual permutation; SciPy f_oneway",
        ("numpy", "scipy"),
        measures,
        route="native_c_abi",
    )
    for name, error, tolerance in measures:
        assert error <= tolerance, name


def test_hdbscan_live_pinned_c_abi(record_property):
    import os
    import subprocess
    import sys

    references = os.environ.get("N4M_HDBSCAN_REFERENCE_DIR")
    if not references:
        pytest.skip(
            "install parity/environments/hdbscan-references.lock in a separate target"
        )
    prior = os.environ.get("PYTHONPATH")
    python_path = os.pathsep.join(value for value in (references, prior) if value)
    child = subprocess.run(
        [sys.executable, "-m", "parity.live_hdbscan_reference"],
        env={**os.environ, "PYTHONPATH": python_path},
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    receipts = json.loads(child.stdout)
    assert len(receipts) == 8
    for case in receipts:
        record_property("n4m_case", json.dumps(case))
    for case in receipts:
        for metric in case["metrics"]:
            assert metric["value"] <= metric["tolerance"], (case["label"], metric)
