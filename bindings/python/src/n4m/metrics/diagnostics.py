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


__all__ = [
    "ClusterOverlap",
    "CorrelationTest",
    "ExactAssociation",
    "RegressionScores",
    "adjusted_rand_index",
    "bh_adjust",
    "cluster_jaccard_matrix",
    "correlation_test",
    "factor_association_exact",
    "group_means",
    "holm_adjust",
    "linear_sum_assignment",
    "regression_scores",
]
