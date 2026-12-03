# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Native numerical probes used by preflight qualification."""

from __future__ import annotations

import ctypes as ct
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from n4m._context import Context
from n4m._ffi import lib
from n4m._parameter_validation import _int32_parameter
from n4m.metrics.diagnostics import (
    _F64,
    _I64,
    _bool,
    _f64_vector,
    _i64_vector,
    _integer,
    _matrix,
    _native_check,
    _permutations,
    _row_codes,
    _valid_mask,
)

_U8 = ct.POINTER(ct.c_uint8)
_I32 = ct.POINTER(ct.c_int32)


class Pca(NamedTuple):
    scores: NDArray[np.float64]
    loadings: NDArray[np.float64]
    eigenvalues: NDArray[np.float64]
    full_moments: NDArray[np.float64]
    resolution: float
    unresolved: NDArray[np.bool_]


class Repeatability(NamedTuple):
    pooled_sd: NDArray[np.float64]
    icc: NDArray[np.float64]
    complete_groups: NDArray[np.int64]
    status: NDArray[np.int32]


class Summary(NamedTuple):
    count: int
    minimum: float
    maximum: float
    mean: float
    sample_sd: float
    q25: float
    median: float
    q75: float


class NearestNeighbors(NamedTuple):
    indices: NDArray[np.int64]
    distances: NDArray[np.float64]


class LocalContrast(NamedTuple):
    contrast: float
    coverage: float
    observed_same_class: float
    expected_same_class: float


class NoiseProxy(NamedTuple):
    band_noise: NDArray[np.float64]
    band_counts: NDArray[np.int64]
    pooled: float
    gain: float


class Snv(NamedTuple):
    values: NDArray[np.float64]
    error_bounds: NDArray[np.float64]


class Pairs(NamedTuple):
    indices: NDArray[np.int64]
    distances: NDArray[np.float64]
    query_flags: NDArray[np.bool_]
    reference_flags: NDArray[np.bool_] | None
    total_pairs: int
    candidate_pairs: int


class FactorAssociation(NamedTuple):
    effect: float
    statistic: float
    df1: float
    df2: float
    factor_levels: int
    target_levels: int
    log10_permutation_bound: float
    p_value: float
    exceedances: int
    permutations_executed: int


def _optional_codes(groups: ArrayLike | None, rows: int) -> NDArray[np.int64] | None:
    return None if groups is None else _row_codes(groups, rows)


def pca(x: ArrayLike, n_components: int) -> Pca:
    """Return scores, component-by-feature loadings and the native resolution."""
    a, view = _matrix(x)
    k = _integer("n_components", n_components, min(*a.shape, 2**31 - 1))
    scores, score_view = _matrix(np.empty((len(a), k)))
    loadings, loading_view = _matrix(np.empty((k, a.shape[1])))
    eigenvalues = np.empty(k)
    moments = np.empty(2)
    resolution = ct.c_double()
    unresolved = np.empty(k, dtype=np.uint8)
    with Context() as ctx:
        status = lib.n4m_preflight_pca_compute_resolved(
            ctx.handle,
            ct.byref(view),
            k,
            ct.byref(score_view),
            ct.byref(loading_view),
            eigenvalues.ctypes.data_as(_F64),
            moments.ctypes.data_as(_F64),
            ct.byref(resolution),
            unresolved.ctypes.data_as(_U8),
        )
        _native_check(ctx, status, "preflight PCA")
    return Pca(
        scores,
        loadings,
        eigenvalues,
        moments,
        resolution.value,
        unresolved.astype(bool),
    )


def repeatability(
    x: ArrayLike,
    groups: ArrayLike,
    *,
    valid_mask: ArrayLike | None = None,
) -> Repeatability:
    """Return pooled within-group SD and balanced-design ICC(1,1) by feature."""
    a, view = _matrix(x)
    codes = _row_codes(groups, len(a))
    mask = _valid_mask(valid_mask, a.shape)
    p = a.shape[1]
    sd, icc = np.empty(p), np.empty(p)
    counts, band_status = np.empty(p, dtype=np.int64), np.empty(p, dtype=np.int32)
    with Context() as ctx:
        status = lib.n4m_preflight_repeatability_compute(
            ctx.handle,
            ct.byref(view),
            codes.ctypes.data_as(_I64),
            None if mask is None else mask.ctypes.data_as(_U8),
            sd.ctypes.data_as(_F64),
            icc.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
            band_status.ctypes.data_as(_I32),
        )
        _native_check(ctx, status, "preflight repeatability")
    return Repeatability(sd, icc, counts, band_status)


def summary(x: ArrayLike, *, valid_mask: ArrayLike | None = None) -> Summary:
    """Summarize selected values with sample SD and type-7 quartiles."""
    a = _f64_vector(x)
    mask = _valid_mask(valid_mask, a.shape)
    result = np.empty(8)
    with Context() as ctx:
        status = lib.n4m_preflight_summary_compute(
            ctx.handle,
            a.ctypes.data_as(_F64),
            None if mask is None else mask.ctypes.data_as(_U8),
            len(a),
            result.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "preflight summary")
    return Summary(int(result[0]), *map(float, result[1:]))


def nearest_neighbors(
    query: ArrayLike,
    reference: ArrayLike,
    k: int,
    *,
    query_groups: ArrayLike | None = None,
    reference_groups: ArrayLike | None = None,
) -> NearestNeighbors:
    """Return Euclidean nearest neighbors, with -1 and NaN for missing slots."""
    q, q_view = _matrix(query)
    r, r_view = _matrix(reference)
    q_groups = _optional_codes(query_groups, len(q))
    r_groups = _optional_codes(reference_groups, len(r))
    if (q_groups is None) != (r_groups is None):
        raise ValueError("Supply both group vectors to exclude shared group IDs")
    k = _integer("k", k, 2**31 - 1)
    indices = np.empty((len(q), k), dtype=np.int64)
    distances = np.empty(indices.shape)
    with Context() as ctx:
        status = lib.n4m_preflight_nearest_neighbors(
            ctx.handle,
            ct.byref(q_view),
            ct.byref(r_view),
            None if q_groups is None else q_groups.ctypes.data_as(_I64),
            None if r_groups is None else r_groups.ctypes.data_as(_I64),
            k,
            indices.ctypes.data_as(_I64),
            distances.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "preflight nearest neighbors")
    return NearestNeighbors(indices, distances)


def local_contrast(
    target: ArrayLike,
    neighbors: ArrayLike,
    *,
    groups: ArrayLike | None = None,
    categorical: bool = False,
) -> LocalContrast:
    """Compare local target resemblance against global or admissible pairs."""
    y = _f64_vector(target)
    table = np.asarray(neighbors)
    if table.ndim != 2 or len(table) != len(y):
        raise ValueError("Expected one row of neighbor indices per target")
    indices = _i64_vector(table.ravel())
    codes = _optional_codes(groups, len(y))
    k = _int32_parameter("neighbor count", table.shape[1])
    flag = _bool("categorical", categorical)
    result = np.empty(4)
    with Context() as ctx:
        status = lib.n4m_preflight_local_contrast(
            ctx.handle,
            y.ctypes.data_as(_F64),
            indices.ctypes.data_as(_I64),
            None if codes is None else codes.ctypes.data_as(_I64),
            len(y),
            k,
            flag,
            result.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "preflight local contrast")
    return LocalContrast(*map(float, result))


def noise_proxy(
    x: ArrayLike,
    window_length: int,
    polyorder: int,
    *,
    valid_mask: ArrayLike | None = None,
) -> NoiseProxy:
    """Estimate noise from gain-corrected Savitzky–Golay residuals."""
    a, view = _matrix(x)
    mask = _valid_mask(valid_mask, a.shape)
    window = _int32_parameter("window_length", window_length)
    degree = _int32_parameter("polyorder", polyorder)
    noise = np.empty(a.shape[1])
    counts = np.empty(a.shape[1], dtype=np.int64)
    result = np.empty(2)
    with Context() as ctx:
        status = lib.n4m_preflight_noise_proxy_compute(
            ctx.handle,
            ct.byref(view),
            None if mask is None else mask.ctypes.data_as(_U8),
            window,
            degree,
            noise.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
            result.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "preflight noise proxy")
    return NoiseProxy(noise, counts, float(result[0]), float(result[1]))


def snv(
    x: ArrayLike, *, groups: ArrayLike | None = None, n_groups: int | None = None
) -> Snv:
    """Apply population-SD SNV and optionally average within dense group codes."""
    a, view = _matrix(x)
    codes = _optional_codes(groups, len(a))
    if codes is None:
        if n_groups is not None:
            raise ValueError("n_groups requires groups")
        count = len(a)
    else:
        if n_groups is None:
            raise ValueError("groups requires n_groups")
        count = _integer("n_groups", n_groups, len(a))
    output, out_view = _matrix(np.empty((count, a.shape[1])))
    errors = np.empty(count)
    with Context() as ctx:
        status = lib.n4m_preflight_snv_compute(
            ctx.handle,
            ct.byref(view),
            None if codes is None else codes.ctypes.data_as(_I64),
            count,
            ct.byref(out_view),
            errors.ctypes.data_as(_F64),
        )
        _native_check(ctx, status, "preflight SNV")
    return Snv(output, errors)


def pairs_within_tolerance(
    query: ArrayLike,
    tolerance: float,
    *,
    reference: ArrayLike | None = None,
    query_groups: ArrayLike | None = None,
    reference_groups: ArrayLike | None = None,
    max_pairs: int = 0,
) -> Pairs:
    """Find row pairs within the RMS tolerance, with optional materialization.

    Counts and flags summarize all matches, including pairs beyond max_pairs.
    With no reference, each unordered pair of distinct query rows is visited once.
    """
    q, q_view = _matrix(query)
    q_groups = _optional_codes(query_groups, len(q))
    if reference is None:
        if reference_groups is not None:
            raise ValueError("reference_groups requires reference")
        r_view = r_groups = r_flags = None
        possible = len(q) * (len(q) - 1) // 2
    else:
        r, r_view = _matrix(reference)
        r_groups = _optional_codes(reference_groups, len(r))
        if (q_groups is None) != (r_groups is None):
            raise ValueError("Supply both group vectors to exclude shared group IDs")
        r_flags = np.empty(len(r), dtype=np.uint8)
        possible = len(q) * len(r)
    count = min(_integer("max_pairs", max_pairs, 2**63 - 1), possible)
    pairs = np.empty((count, 2), dtype=np.int64)
    distances = np.empty(count)
    q_flags = np.empty(len(q), dtype=np.uint8)
    counts = np.empty(2, dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_preflight_pairs_within_tolerance(
            ctx.handle,
            ct.byref(q_view),
            None if r_view is None else ct.byref(r_view),
            None if q_groups is None else q_groups.ctypes.data_as(_I64),
            None if r_groups is None else r_groups.ctypes.data_as(_I64),
            tolerance,
            count,
            pairs.ctypes.data_as(_I64),
            distances.ctypes.data_as(_F64),
            q_flags.ctypes.data_as(_U8),
            None if r_flags is None else r_flags.ctypes.data_as(_U8),
            counts.ctypes.data_as(_I64),
        )
        _native_check(ctx, status, "preflight pairs")
    total, candidates = map(int, counts)
    kept = min(count, total)
    return Pairs(
        pairs[:kept].copy(),
        distances[:kept].copy(),
        q_flags.astype(bool),
        None if r_flags is None else r_flags.astype(bool),
        total,
        candidates,
    )


def factor_association(
    target: ArrayLike,
    groups: ArrayLike,
    *,
    categorical: bool = False,
    permutations: int = 0,
    seed: int = 0,
) -> FactorAssociation:
    """Return eta-squared or Cramér's V and optional permutation statistics."""
    y = _f64_vector(target)
    codes = _row_codes(groups, len(y))
    flag = _bool("categorical", categorical)
    draws, seed = _permutations(permutations, seed)
    out = np.empty(8)
    counts = np.empty(2, dtype=np.int64)
    with Context() as ctx:
        status = lib.n4m_preflight_factor_association(
            ctx.handle,
            codes.ctypes.data_as(_I64),
            y.ctypes.data_as(_F64),
            len(y),
            flag,
            draws,
            seed,
            out.ctypes.data_as(_F64),
            counts.ctypes.data_as(_I64),
        )
        _native_check(ctx, status, "preflight factor association")
    a = out.tolist()
    return FactorAssociation(*a[:4], int(a[4]), int(a[5]), *a[6:], *map(int, counts))


__all__ = [
    "FactorAssociation",
    "LocalContrast",
    "NearestNeighbors",
    "NoiseProxy",
    "Pairs",
    "Pca",
    "Repeatability",
    "Snv",
    "Summary",
    "factor_association",
    "local_contrast",
    "nearest_neighbors",
    "noise_proxy",
    "pairs_within_tolerance",
    "pca",
    "repeatability",
    "snv",
    "summary",
]
