# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Native partition, association, and score diagnostics."""

from __future__ import annotations

import ctypes as ct
from operator import index
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from n4m._context import Context
from n4m._errors import check
from n4m._ffi import lib
from n4m._parameter_validation import _int32_parameter
from n4m._types import Dtype, MatrixView

_F64 = ct.POINTER(ct.c_double)
_I64 = ct.POINTER(ct.c_int64)


class ClusterOverlap(NamedTuple):
    jaccard: NDArray[np.float64]
    intersections: NDArray[np.int64]
    sizes_a: NDArray[np.int64]
    sizes_b: NDArray[np.int64]


class RegressionScores(NamedTuple):
    rmse: float
    mae: float
    r2_significand: float
    r2_exponent: int


class CorrelationTest(NamedTuple):
    coefficient: float
    distinct_x: int
    distinct_y: int
    log10_permutation_bound: float
    p_value: float
    exceedances: int
    permutations_executed: int


class ExactAssociation(NamedTuple):
    arrangements: int
    p_value: float
    min_p_value: float
    max_statistic: float


def _f64_vector(values: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(values)
    if array.ndim != 1 or np.iscomplexobj(array):
        raise ValueError("Expected a real numeric vector")
    return np.require(array, dtype=np.float64, requirements=["C", "A"])


def _i64_vector(values: ArrayLike) -> NDArray[np.int64]:
    array = np.asarray(values)
    if array.ndim != 1 or (array.size and array.dtype.kind not in "iu"):
        raise ValueError("Expected a vector of integer labels")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError("Labels exceed the signed 64-bit range")
    return np.require(array, dtype=np.int64, requirements=["C", "A"])


def _matrix(values: ArrayLike) -> tuple[NDArray[np.float64], MatrixView]:
    array = np.asarray(values)
    if array.ndim != 2 or np.iscomplexobj(array):
        raise ValueError("Expected a real numeric matrix")
    array = np.asarray(array, dtype=np.float64)
    if not array.flags.aligned or any(
        stride <= 0 or stride % 8 for stride in array.strides
    ):
        array = np.array(array, dtype=np.float64, order="C", copy=True)
    rows, cols = array.shape
    row_stride, col_stride = array.strides
    return array, MatrixView(
        array.ctypes.data,
        rows,
        cols,
        max(1, row_stride // 8),
        max(1, col_stride // 8),
        Dtype.F64,
        0,
    )


def _integer(name: str, value: int, maximum: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    value = index(value)
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")
    return value


def _same_size(a: NDArray, b: NDArray) -> None:
    if a.size != b.size:
        raise ValueError("Inputs must cover the same observations")


def _bool(name: str, value: bool) -> int:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean")
    return int(value)


def adjusted_rand_index(labels_a: ArrayLike, labels_b: ArrayLike) -> float:
    """Compare two partitions using the adjusted Rand index.

    Signed labels identify classes, including negative labels.
    """
    a, b = _i64_vector(labels_a), _i64_vector(labels_b)
    _same_size(a, b)
    out = ct.c_double()
    with Context() as ctx:
        status = lib.n4m_preflight_adjusted_rand_index(
            ctx.handle,
            a.ctypes.data_as(_I64),
            b.ctypes.data_as(_I64),
            a.size,
            ct.byref(out),
        )
        check(status, "adjusted Rand index")
    return out.value


def cluster_jaccard_matrix(
    labels_a: ArrayLike,
    labels_b: ArrayLike,
    n_clusters_a: int,
    n_clusters_b: int,
) -> ClusterOverlap:
    """Compare declared clusters in two partitions without counting unassigned labels."""
    a, b = _i64_vector(labels_a), _i64_vector(labels_b)
    _same_size(a, b)
    n_a = _integer("n_clusters_a", n_clusters_a, 2**63 - 1)
    n_b = _integer("n_clusters_b", n_clusters_b, 2**63 - 1)
    if n_a * n_b > 100_000_000:
        raise ValueError(
            "Cluster overlap exceeds the native limit of 100 million cells"
        )
    scores = np.empty((n_a, n_b), dtype=np.float64)
    counts = np.empty((n_a, n_b), dtype=np.int64)
    sizes_a, sizes_b = np.empty(n_a, dtype=np.int64), np.empty(n_b, dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_cluster_jaccard_matrix(
            ctx.handle,
            a.ctypes.data_as(_I64),
            b.ctypes.data_as(_I64),
            a.size,
            n_a,
            n_b,
            scores.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
            sizes_a.ctypes.data_as(_I64),
            sizes_b.ctypes.data_as(_I64),
        )
        check(status, "cluster Jaccard matrix")
    return ClusterOverlap(scores, counts, sizes_a, sizes_b)


def group_means(
    x: ArrayLike,
    groups: ArrayLike,
    n_groups: int,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return column means and row counts for integer groups in ascending order."""
    array, view = _matrix(x)
    codes = _i64_vector(groups)
    n = _integer("n_groups", n_groups, array.shape[0])
    if array.shape[0] != codes.size:
        raise ValueError("Expected one group label per matrix row")
    means = np.empty((n, array.shape[1]), dtype=np.float64)
    counts = np.empty(n, dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_stats_group_means(
            ctx.handle,
            ct.byref(view),
            codes.ctypes.data_as(_I64),
            n,
            means.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
        )
        check(status, "group means")
    return means, counts


def regression_scores(y_true: ArrayLike, y_pred: ArrayLike) -> RegressionScores:
    """Compute RMSE, MAE and R² represented as significand times 2**exponent."""
    actual, forecast = _f64_vector(y_true), _f64_vector(y_pred)
    _same_size(actual, forecast)
    out = np.empty(4, dtype=np.float64)
    with Context() as ctx:
        status = lib.n4m_stats_regression_scores(
            ctx.handle,
            actual.ctypes.data_as(_F64),
            forecast.ctypes.data_as(_F64),
            actual.size,
            out.ctypes.data_as(_F64),
        )
        check(status, "regression scores")
    return RegressionScores(float(out[0]), float(out[1]), float(out[2]), int(out[3]))


def linear_sum_assignment(
    cost: ArrayLike,
    *,
    maximize: bool = False,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return optimal row and column indices for a rectangular assignment."""
    array, view = _matrix(cost)
    count = min(array.shape)
    rows, cols = np.empty(count, dtype=np.int64), np.empty(count, dtype=np.int64)
    assigned = ct.c_int64()
    maximize_flag = _bool("maximize", maximize)
    with Context() as ctx:
        status = lib.n4m_linear_sum_assignment(
            ctx.handle,
            ct.byref(view),
            maximize_flag,
            rows.ctypes.data_as(_I64),
            cols.ctypes.data_as(_I64),
            ct.byref(assigned),
        )
        check(status, "linear sum assignment")
    return rows[: assigned.value], cols[: assigned.value]


def _adjust_p_values(values: ArrayLike, method: str) -> NDArray[np.float64]:
    p = _f64_vector(values)
    out = np.empty_like(p)
    adjust = {
        "bh": lib.n4m_stats_bh_adjust,
        "holm": lib.n4m_preflight_holm_adjust,
    }[method]
    with Context() as ctx:
        status = adjust(
            ctx.handle, p.ctypes.data_as(_F64), p.size, out.ctypes.data_as(_F64)
        )
        check(status, f"{method} adjusted p-values")
    return out


def bh_adjust(p_values: ArrayLike) -> NDArray[np.float64]:
    """Apply Benjamini–Hochberg adjustment to one family of p-values."""
    return _adjust_p_values(p_values, "bh")


def holm_adjust(p_values: ArrayLike) -> NDArray[np.float64]:
    """Apply Holm adjustment to one family of p-values."""
    return _adjust_p_values(p_values, "holm")


def correlation_test(
    x: ArrayLike,
    y: ArrayLike,
    *,
    method: str = "pearson",
    permutations: int = 0,
    seed: int = 0,
) -> CorrelationTest:
    """Compute Pearson or Spearman correlation with optional seeded permutations."""
    a, b = _f64_vector(x), _f64_vector(y)
    _same_size(a, b)
    if method not in ("pearson", "spearman"):
        raise ValueError("method must be pearson or spearman")
    draws = _int32_parameter("permutations", permutations)
    seed = _integer("seed", seed, 2**64 - 1)
    values = np.empty(5, dtype=np.float64)
    counts = np.empty(2, dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_stats_correlation_test(
            ctx.handle,
            a.ctypes.data_as(_F64),
            b.ctypes.data_as(_F64),
            a.size,
            int(method == "spearman"),
            draws,
            seed,
            values.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
        )
        check(status, "correlation test")
    return CorrelationTest(
        float(values[0]),
        int(values[1]),
        int(values[2]),
        float(values[3]),
        float(values[4]),
        int(counts[0]),
        int(counts[1]),
    )


def factor_association_exact(
    factor_codes: ArrayLike,
    target: ArrayLike,
    *,
    categorical: bool = False,
    max_arrangements: int = 10_000_000,
) -> ExactAssociation:
    """Compute the exact permutation test of eta-squared or Cramér's V-squared."""
    groups, values = _i64_vector(factor_codes), _f64_vector(target)
    _same_size(groups, values)
    maximum = _integer("max_arrangements", max_arrangements, 10_000_000)
    categorical_flag = _bool("categorical", categorical)
    out = np.empty(4, dtype=np.float64)
    with Context() as ctx:
        status = lib.n4m_stats_factor_association_exact(
            ctx.handle,
            groups.ctypes.data_as(_I64),
            values.ctypes.data_as(_F64),
            groups.size,
            categorical_flag,
            maximum,
            out.ctypes.data_as(_F64),
        )
        check(status, "exact factor association")
    return ExactAssociation(int(out[0]), float(out[1]), float(out[2]), float(out[3]))


class EnergyDistance(NamedTuple):
    energy: NDArray[np.float64]
    energy_bounds: NDArray[np.float64]
    mean_distances: NDArray[np.float64]
    statistic: float
    statistic_bound: float
    log10_permutation_bound: float
    p_value: float
    conservative_p_value: float
    exceedances: int
    permutations_executed: int
    undecidable: int


class Permanova(NamedTuple):
    ss_total: float
    ss_covariates: float
    ss_term: float
    ss_residual: float
    r_squared: float
    partial_r_squared: float
    pseudo_f: float
    df_term: int
    df_residual: int
    n_strata: int | None
    n_term_levels: int | None
    reduced_rank: int | None
    log10_permutation_bound: float
    p_value: float
    resolution_ratio: float
    numerically_unresolved: bool | None
    exceedances: int
    permutations_executed: int
    ss_exponent: int


class Permdisp(NamedTuple):
    distances: NDArray[np.float64]
    group_mean_distances: NDArray[np.float64]
    f: float
    df_between: int
    df_within: int
    log10_permutation_bound: float
    p_value: float
    resolution_ratio: float
    numerically_unresolved: bool | None
    exceedances: int
    permutations_executed: int
    distance_exponent: int


class PcaMonitor(NamedTuple):
    eigenvalues: NDArray[np.float64]
    reference_t2: NDArray[np.float64]
    reference_q: NDArray[np.float64]
    monitored_t2: NDArray[np.float64]
    monitored_q: NDArray[np.float64]
    effective_components: int
    above_counts: NDArray[np.int64]
    undetermined_counts: NDArray[np.int64]
    t2_limit: float
    q_limit: float
    reference_variance: float
    monitored_variance: float
    centroid_distance: float
    centroid_in_subspace: float
    centroid_residual: float
    centroid_t2: float
    retained_fraction: float
    tolerance: float
    condition_number: float
    q_tolerance_scale: float
    eigenvalue_resolution: float


class VarianceComponents(NamedTuple):
    between: NDArray[np.float64]
    within: NDArray[np.float64]
    icc: NDArray[np.float64]
    log_likelihood: NDArray[np.float64]
    groups: NDArray[np.int64]
    observations: NDArray[np.int64]
    candidates: NDArray[np.int64]
    iterations: NDArray[np.int64]
    status: NDArray[np.int32]


class VarianceComponentIntervals(NamedTuple):
    within_sd: NDArray[np.float64]
    balanced_icc: NDArray[np.float64]
    bootstrap_within_sd: NDArray[np.float64]
    bootstrap_icc: NDArray[np.float64]
    bootstrap_valid: NDArray[np.int64]


def _row_codes(values: ArrayLike, rows: int) -> NDArray[np.int64]:
    codes = _i64_vector(values)
    if codes.size != rows:
        raise ValueError("Expected one integer label per matrix row")
    return codes


def _permutations(draws: int, seed: int) -> tuple[int, int]:
    return _integer("permutations", draws, 2**31 - 1), _integer("seed", seed, 2**64 - 1)


def _native_check(ctx: Context, status: int, operation: str) -> None:
    if status:
        pointer = lib.n4m_context_last_error(ctx.handle)
        detail = (
            ct.string_at(pointer).decode("utf-8", errors="replace") if pointer else ""
        )
        check(status, f"{operation}: {detail}" if detail else operation)


def energy_distance(
    x: ArrayLike,
    groups: ArrayLike,
    n_groups: int,
    *,
    permutations: int = 0,
    seed: int = 0,
) -> EnergyDistance:
    """Compare Euclidean distributions using the energy V-statistic and optional permutations."""
    array, view = _matrix(x)
    codes = _row_codes(groups, len(array))
    n = _integer("n_groups", n_groups, min(len(array), 2**31 - 1))
    # The native result is caller-owned and has the same 10 million cell cap.
    if n < 2 or n * n > 10_000_000:
        raise ValueError(
            "Expected at least two groups and at most 10 million group pairs"
        )
    draws, seed = _permutations(permutations, seed)
    energy, bounds, distances = (np.empty((n, n)) for _ in range(3))
    summary = np.empty(5)
    counts = np.empty(3, dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_stats_energy_distance(
            ctx.handle,
            ct.byref(view),
            codes.ctypes.data_as(_I64),
            n,
            draws,
            seed,
            energy.ctypes.data_as(_F64),
            bounds.ctypes.data_as(_F64),
            distances.ctypes.data_as(_F64),
            summary.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
        )
        _native_check(ctx, status, "energy distance")
    return EnergyDistance(
        energy, bounds, distances, *map(float, summary), *map(int, counts)
    )


def permanova(
    x: ArrayLike,
    groups: ArrayLike,
    *,
    strata: ArrayLike | None = None,
    conditions: ArrayLike | None = None,
    permutations: int = 0,
    seed: int = 0,
) -> Permanova:
    """Test a categorical term with Euclidean PERMANOVA.

    Supply strata for permutations within strata, or a row-by-factor matrix
    of conditions for residual permutations using the Freedman–Lane procedure.
    Multiply the reported sums of squares by 2**ss_exponent for their true units.
    """
    array, view = _matrix(x)
    codes = _row_codes(groups, len(array))
    draws, seed = _permutations(permutations, seed)
    counts = np.empty(2, dtype=np.int64)
    exponent = ct.c_int32()
    extra = None
    if conditions is not None:
        if strata is not None:
            raise ValueError("Supply either strata or conditions")
        factors = np.asarray(conditions)
        if factors.ndim != 2 or factors.shape[0] != len(array):
            raise ValueError("conditions must have one row per observation")
        extra = _i64_vector(factors.ravel())
        n_factors = _int32_parameter("number of conditions", factors.shape[1])
    elif strata is not None:
        extra = _row_codes(strata, len(array))
    extra_ptr = None if extra is None or not extra.size else extra.ctypes.data_as(_I64)
    summary = np.empty(15 if conditions is None else 14)
    with Context() as ctx:
        args = (ctx.handle, ct.byref(view), codes.ctypes.data_as(_I64), extra_ptr)
        outputs = (
            summary.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
            ct.byref(exponent),
        )
        if conditions is None:
            status = lib.n4m_stats_permanova(*args, draws, seed, *outputs)
        else:
            status = lib.n4m_stats_permanova_freedman_lane(
                *args, n_factors, draws, seed, *outputs
            )
        _native_check(ctx, status, "PERMANOVA")
    a = summary.tolist()
    dimensions = (
        (int(a[10]), int(a[9]), None) if conditions is None else (None, None, int(a[9]))
    )
    return Permanova(
        *a[:7],
        int(a[7]),
        int(a[8]),
        *dimensions,
        *a[-4:-1],
        None if np.isnan(a[-1]) else bool(a[-1]),
        *map(int, counts),
        exponent.value,
    )


def permdisp(
    x: ArrayLike,
    groups: ArrayLike,
    *,
    permutations: int = 0,
    seed: int = 0,
) -> Permdisp:
    """Compare Euclidean dispersions around centroids via ANOVA and residual permutations.

    The distances have no small-sample correction. With unequal group sizes and many columns,
    use ``n4m.roles.Permdisp``, which corrects them.

    Distances share the scale factor 2**distance_exponent.
    """
    array, view = _matrix(x)
    codes = _row_codes(groups, len(array))
    draws, seed = _permutations(permutations, seed)
    distances, group_means = np.empty(len(array)), np.empty(len(array))
    summary = np.empty(8)
    counts = np.empty(2, dtype=np.int64)
    exponent = ct.c_int32()
    with Context() as ctx:
        status = lib.n4m_stats_permdisp(
            ctx.handle,
            ct.byref(view),
            codes.ctypes.data_as(_I64),
            draws,
            seed,
            distances.ctypes.data_as(_F64),
            group_means.ctypes.data_as(_F64),
            summary.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
            ct.byref(exponent),
        )
        _native_check(ctx, status, "PERMDISP")
    f, df1, df2, n_groups, log_bound, p, resolution, unresolved = summary.tolist()
    return Permdisp(
        distances,
        group_means[: int(n_groups)].copy(),
        f,
        int(df1),
        int(df2),
        log_bound,
        p,
        resolution,
        None if np.isnan(unresolved) else bool(unresolved),
        *map(int, counts),
        exponent.value,
    )


def pca_monitor(
    reference: ArrayLike,
    monitored: ArrayLike,
    max_components: int,
    n_folds: int,
    *,
    alpha: float = 0.05,
) -> PcaMonitor:
    """Fit reference PCA and monitor new rows using out-of-fold T² and Q limits.

    The counts are ordered T², Q, then either. Numerically undetermined rows
    are reported separately from rows above the tolerance bands.
    """
    train, train_view = _matrix(reference)
    query, query_view = _matrix(monitored)
    k = _integer("max_components", max_components, min(train.shape[1], 2**31 - 1))
    folds = _int32_parameter("n_folds", n_folds)
    eigenvalues = np.empty(k)
    t2, q = np.empty(len(train)), np.empty(len(train))
    new_t2, new_q = np.empty(len(query)), np.empty(len(query))
    effective = ct.c_int32()
    counts = np.empty(6, dtype=np.int64)
    summary = np.empty(13)
    with Context() as ctx:
        status = lib.n4m_stats_pca_monitor(
            ctx.handle,
            ct.byref(train_view),
            ct.byref(query_view),
            k,
            folds,
            alpha,
            eigenvalues.ctypes.data_as(_F64),
            t2.ctypes.data_as(_F64),
            q.ctypes.data_as(_F64),
            new_t2.ctypes.data_as(_F64),
            new_q.ctypes.data_as(_F64),
            ct.byref(effective),
            counts.ctypes.data_as(_I64),
            summary.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "PCA monitoring")
    return PcaMonitor(
        eigenvalues,
        t2,
        q,
        new_t2,
        new_q,
        effective.value,
        counts[:3],
        counts[3:],
        *map(float, summary),
    )


def _valid_mask(
    mask: ArrayLike | None, shape: tuple[int, ...]
) -> NDArray[np.uint8] | None:
    if mask is None:
        return None
    values = np.asarray(mask)
    if values.shape != shape or values.dtype.kind != "b":
        raise ValueError("Expected a boolean validity mask with the input matrix shape")
    return np.ascontiguousarray(values, dtype=np.uint8)


def variance_components(
    x: ArrayLike,
    groups: ArrayLike,
    *,
    valid_mask: ArrayLike | None = None,
) -> VarianceComponents:
    """Estimate one-way random-effects variance components and ICC by REML.

    Status per feature: 0 interior, 1 insufficient, 2 zero between-group
    variance, 3 undefined zero total variance, 4 zero within-group variance,
    5 failed to converge. Undefined floating results contain NaN.
    """
    array, view = _matrix(x)
    codes = _row_codes(groups, len(array))
    mask = _valid_mask(valid_mask, array.shape)
    out = np.empty((array.shape[1], 8))
    statuses = np.empty(array.shape[1], dtype=np.int32)
    with Context() as ctx:
        status = lib.n4m_stats_variance_components_reml(
            ctx.handle,
            ct.byref(view),
            codes.ctypes.data_as(_I64),
            None if mask is None else mask.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            out.ctypes.data_as(_F64),
            statuses.ctypes.data_as(ct.POINTER(ct.c_int32)),
        )
        _native_check(ctx, status, "variance components")
    return VarianceComponents(*out.T[:4], *out.T[4:].astype(np.int64), statuses)


def variance_component_intervals(
    x: ArrayLike,
    groups: ArrayLike,
    *,
    valid_mask: ArrayLike | None = None,
    clusters: ArrayLike | None = None,
    confidence: float = 0.95,
    bootstrap: int = 0,
    seed: int = 0,
) -> VarianceComponentIntervals:
    """Return within-group SD and balanced ANOVA ICC intervals per feature.

    Optional percentile bootstrap intervals resample complete groups, or
    caller-provided clusters of groups, and report valid replicate counts.
    """
    array, view = _matrix(x)
    codes = _row_codes(groups, len(array))
    cluster_codes = None if clusters is None else _row_codes(clusters, len(array))
    mask = _valid_mask(valid_mask, array.shape)
    draws = _integer("bootstrap", bootstrap, 2**31 - 1)
    seed = _integer("seed", seed, 2**64 - 1)
    intervals = np.empty((array.shape[1], 8))
    counts = np.empty(array.shape[1], dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_stats_variance_components_intervals(
            ctx.handle,
            ct.byref(view),
            codes.ctypes.data_as(_I64),
            None if cluster_codes is None else cluster_codes.ctypes.data_as(_I64),
            None if mask is None else mask.ctypes.data_as(ct.POINTER(ct.c_uint8)),
            confidence,
            draws,
            seed,
            intervals.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
        )
        _native_check(ctx, status, "variance component intervals")
    return VarianceComponentIntervals(
        intervals[:, :2],
        intervals[:, 2:4],
        intervals[:, 4:6],
        intervals[:, 6:],
        counts,
    )


class HdbscanTree(NamedTuple):
    parent: NDArray[np.int64]
    size: NDArray[np.int64]
    label: NDArray[np.int64]
    lambda_birth: NDArray[np.float64]
    lambda_death: NDArray[np.float64]
    stability: NDArray[np.float64]


class Hdbscan(NamedTuple):
    labels: NDArray[np.int64]
    membership: NDArray[np.float64]
    outlier_scores: NDArray[np.float64]
    persistence: NDArray[np.float64]
    tree: HdbscanTree


def hdbscan(
    x: ArrayLike,
    min_cluster_size: int,
    min_samples: int,
    *,
    selection: str = "eom",
    allow_single_cluster: bool = False,
) -> Hdbscan:
    """Cluster Euclidean observations and return membership, GLOSH and the condensed tree.

    Label -1 identifies noise. Membership is a relative strength. Infinite
    density may give infinite tree lambdas and undefined (NaN) GLOSH scores.
    """
    array, view = _matrix(x)
    n = len(array)
    cluster_size = _integer("min_cluster_size", min_cluster_size, 2**63 - 1)
    samples = _integer("min_samples", min_samples, n)
    single = _bool("allow_single_cluster", allow_single_cluster)
    if selection not in ("eom", "leaf"):
        raise ValueError("selection must be eom or leaf")
    if n < 2 or cluster_size < 2 or samples < 1:
        raise ValueError(
            "Expected two observations, cluster size ≥ 2 and min_samples ≥ 1"
        )
    labels, parent, size, tree_label = (np.empty(n, dtype=np.int64) for _ in range(4))
    membership, scores, persistence, birth, death, stability = (
        np.empty(n) for _ in range(6)
    )
    clusters, nodes = ct.c_int64(), ct.c_int64()
    with Context() as ctx:
        status = lib.n4m_cluster_hdbscan(
            ctx.handle,
            ct.byref(view),
            cluster_size,
            samples,
            int(selection == "leaf"),
            single,
            labels.ctypes.data_as(_I64),
            membership.ctypes.data_as(_F64),
            scores.ctypes.data_as(_F64),
            ct.byref(clusters),
            persistence.ctypes.data_as(_F64),
            ct.byref(nodes),
            parent.ctypes.data_as(_I64),
            size.ctypes.data_as(_I64),
            tree_label.ctypes.data_as(_I64),
            birth.ctypes.data_as(_F64),
            death.ctypes.data_as(_F64),
            stability.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "HDBSCAN")
    tree = HdbscanTree(
        *(
            values[: nodes.value].copy()
            for values in (
                parent,
                size,
                tree_label,
                birth,
                death,
                stability,
            )
        )
    )
    return Hdbscan(
        labels, membership, scores, persistence[: clusters.value].copy(), tree
    )


__all__ = [
    "ClusterOverlap",
    "CorrelationTest",
    "EnergyDistance",
    "ExactAssociation",
    "Hdbscan",
    "HdbscanTree",
    "PcaMonitor",
    "Permanova",
    "Permdisp",
    "RegressionScores",
    "VarianceComponentIntervals",
    "VarianceComponents",
    "adjusted_rand_index",
    "bh_adjust",
    "cluster_jaccard_matrix",
    "correlation_test",
    "energy_distance",
    "factor_association_exact",
    "group_means",
    "hdbscan",
    "holm_adjust",
    "linear_sum_assignment",
    "pca_monitor",
    "permanova",
    "permdisp",
    "regression_scores",
    "variance_component_intervals",
    "variance_components",
]
