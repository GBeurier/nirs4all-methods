# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent qualification cases through the installed diagnostic C ABI."""

import ctypes as ct

import numpy as np
import pytest
from n4m import Context
from n4m._ffi import lib
from n4m._types import Dtype, MatrixView, Status
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    adjusted_rand_score,
    jaccard_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def doubles(array):
    return array.ctypes.data_as(ct.POINTER(ct.c_double))


def integers(array):
    return array.ctypes.data_as(ct.POINTER(ct.c_int64))


def test_adjusted_rand_against_sklearn_with_noise_and_extreme_ids():
    a = np.array([-(2**63), -(2**63), 9, 9], dtype=np.int64)
    b = np.array([-1, 2**63 - 1, -1, 2**63 - 1], dtype=np.int64)
    # Relabel for the oracle. The class relation is independent of integer magnitude.
    expected = adjusted_rand_score([0, 0, 1, 1], [0, 1, 0, 1])
    output = ct.c_double()
    with Context() as context:
        call = lib.n4m_preflight_adjusted_rand_index
        assert (
            call(context.handle, integers(a), integers(b), len(a), ct.byref(output))
            == Status.OK
        )
        assert output.value == expected == -0.5
        assert (
            call(context.handle, integers(a), integers(a), 1, ct.byref(output))
            == Status.OK
        )
        assert np.isnan(output.value)
        assert (
            call(context.handle, integers(a), integers(b), -1, ct.byref(output))
            == Status.ERR_INVALID_ARGUMENT
        )


def test_cluster_jaccard_matches_set_overlap_with_empty_and_unassigned_labels():
    a = np.array([0, 0, 1, 1, -1, -3], dtype=np.int64)
    b = np.array([0, 1, 1, -1, 1, -2], dtype=np.int64)
    sets = [[set(np.flatnonzero(labels == k)) for k in range(3)] for labels in (a, b)]
    expected = np.array(
        [
            [
                jaccard_score(np.isin(np.arange(len(a)), list(left)), np.isin(np.arange(len(a)), list(right)))
                if left | right else np.nan
                for right in sets[1]
            ]
            for left in sets[0]
        ]
    )
    counts = np.empty((3, 3), dtype=np.int64)
    scores = np.empty((3, 3))
    sizes_a = np.empty(3, dtype=np.int64)
    sizes_b = np.empty(3, dtype=np.int64)
    with Context() as context:
        call = lib.n4m_cluster_jaccard_matrix
        args = (
            context.handle,
            integers(a),
            integers(b),
            len(a),
            3,
            3,
            doubles(scores),
            integers(counts),
            integers(sizes_a),
            integers(sizes_b),
        )
        assert call(*args) == Status.OK
        assert_array_equal(
            counts, [[len(left & right) for right in sets[1]] for left in sets[0]]
        )
        assert_array_equal(sizes_a, [len(cluster) for cluster in sets[0]])
        assert_array_equal(sizes_b, [len(cluster) for cluster in sets[1]])
        assert_allclose(scores, expected, rtol=0, atol=0)
        a[0] = 3
        assert call(*args) == Status.ERR_INVALID_ARGUMENT


@pytest.mark.parametrize("shape", [(72, 5), (21, 21), (11, 48)])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_group_means_against_numpy_by_group(shape, scale):
    rng = np.random.default_rng(413)
    x = scale * (rng.standard_t(4, size=shape) + 2.0)
    groups = rng.permutation(np.arange(len(x), dtype=np.int64) % 4)
    expected = np.stack([x[groups == g].mean(axis=0) for g in range(4)])
    result = np.empty_like(expected)
    counts = np.empty(4, dtype=np.int64)
    n, p = shape
    view = MatrixView(x.ctypes.data, n, p, p, 1, Dtype.F64, 0)
    with Context() as context:
        status = lib.n4m_stats_group_means(context.handle, ct.byref(view), integers(groups),
                                           len(counts), doubles(result), integers(counts))
    assert status == Status.OK
    assert_array_equal(counts, np.bincount(groups))
    assert_allclose(result, expected, rtol=2e-13, atol=8e-15 * scale)


@pytest.mark.parametrize("count", [3, 64, 257])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_regression_scores_against_sklearn(count, scale):
    rng = np.random.default_rng(1258)
    actual = scale * (2.5 + rng.uniform(-0.75, 0.75, size=count))
    forecast = actual + scale * 0.05 * rng.normal(size=count)
    expected = [np.sqrt(mean_squared_error(actual, forecast)), mean_absolute_error(actual, forecast),
                r2_score(actual, forecast, force_finite=False)]
    result = np.empty(4)
    with Context() as context:
        status = lib.n4m_stats_regression_scores(context.handle, doubles(actual), doubles(forecast),
                                                  count, doubles(result))
    assert status == Status.OK
    assert result[3] == 0
    assert_allclose(result[:3], expected, rtol=2e-13, atol=0.)


@pytest.mark.parametrize("maximize", [False, True])
def test_rectangular_assignment_matches_scipy_and_refuses_infeasible_cost(maximize):
    forbidden = -np.inf if maximize else np.inf
    padding = np.zeros((2, 6))
    cost = padding[:, ::2]
    cost[:] = [[5, 1, forbidden], [0, 9, 2]]
    view = MatrixView(cost.ctypes.data, 2, 3, 6, 2, Dtype.F64, 0)
    rows = np.empty(2, dtype=np.int64)
    columns = np.empty(2, dtype=np.int64)
    assigned = ct.c_int64()
    with Context() as context:
        call = lib.n4m_linear_sum_assignment
        args = (
            context.handle,
            ct.byref(view),
            int(maximize),
            integers(rows),
            integers(columns),
            ct.byref(assigned),
        )
        assert call(*args) == Status.OK
        ref_rows, ref_columns = linear_sum_assignment(cost, maximize=maximize)
        assert assigned.value == len(ref_rows)
        assert_array_equal(rows, ref_rows)
        assert_array_equal(columns, ref_columns)

        cost[0] = forbidden
        with pytest.raises(ValueError, match="infeasible"):
            linear_sum_assignment(cost, maximize=maximize)
        assert call(*args) == Status.ERR_NUMERICAL_FAILURE


def test_bh_adjust_closed_form_checks_ties_order_and_subnormal_domain():
    p = np.array([0.04, 0.01, 0.03, 0.01, 1.0, 0.0])
    adjusted = np.empty_like(p)
    with Context() as context:
        call = lib.n4m_stats_bh_adjust
        assert call(context.handle, doubles(p), len(p), doubles(adjusted)) == Status.OK
        # Ascending p ranks give suffix minima [0, .02, .02, .045, .048, 1].
        assert_allclose(adjusted, [0.048, 0.02, 0.045, 0.02, 1, 0], rtol=0, atol=1e-16)
        p[0] = np.nextafter(0.0, 1.0)
        assert (
            call(context.handle, doubles(p), len(p), doubles(adjusted))
            == Status.ERR_UNSUPPORTED
        )
        p[0] = -0.01
        assert (
            call(context.handle, doubles(p), len(p), doubles(adjusted))
            == Status.ERR_INVALID_ARGUMENT
        )


@pytest.mark.parametrize(("method", "oracle"), [(0, pearsonr), (1, spearmanr)])
def test_correlation_matches_scipy_ties_and_replays_seeded_permutations(method, oracle):
    x = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    y = np.array([3.0, 1.0, 4.0, 1.0, 5.0, 5.0])
    seed = 193
    draws = 31
    rng = np.random.default_rng(seed)
    observed = oracle(x, y).statistic
    cutoff = abs(observed) - np.sqrt(np.finfo(np.float64).eps)
    exceed = sum(
        abs(oracle(x, rng.permutation(y)).statistic) >= cutoff for _ in range(draws)
    )
    out = np.empty(5)
    counts = np.empty(2, dtype=np.int64)
    with Context() as context:
        call = lib.n4m_stats_correlation_test
        args = (
            context.handle,
            doubles(x),
            doubles(y),
            len(x),
            method,
            draws,
            seed,
            doubles(out),
            integers(counts),
        )
        assert call(*args) == Status.OK
        assert_allclose(
            out,
            [observed, 3, 4, np.log10(90), (1 + exceed) / (1 + draws)],
            rtol=0,
            atol=1e-14,
        )
        assert_array_equal(counts, [exceed, draws])
        x[0] = np.nan
        assert call(*args) == Status.ERR_INVALID_ARGUMENT


@pytest.mark.parametrize(
    ("target", "categorical", "maximum"),
    [
        ([0.0, 1.0, 2.0, 3.0], 0, 0.8),
        ([0.0, 0.0, 1.0, 1.0], 1, 1.0),
    ],
)
def test_exact_factor_association_checks_known_permutation_spaces(
    target, categorical, maximum
):
    groups = np.array([0, 0, 1, 1], dtype=np.int64)
    y = np.array(target)
    result = np.empty(4)
    with Context() as context:
        call = lib.n4m_stats_factor_association_exact
        args = (context.handle, integers(groups), doubles(y), len(groups), categorical)
        assert call(*args, 6, doubles(result)) == Status.OK
        # Of the six allocations of two positions per group, only the observed
        # allocation and its label swap attain maximum separation.
        assert_allclose(result, [6, 1 / 3, 1 / 3, maximum], rtol=0, atol=1e-14)
        assert call(*args, 5, doubles(result)) == Status.ERR_UNSUPPORTED


def test_holm_step_down_restores_order_and_rejects_out_of_domain_p_values():
    # In sorted order the scaled p-values are 0.02, 0.03, 0.06, 0.04.
    # The cumulative maximum floors the last entry at 0.06.
    data = np.array([0.01, 0.04, 0.03, 0.005])
    output = np.empty_like(data)
    with Context() as context:
        call = lib.n4m_preflight_holm_adjust
        assert (
            call(context.handle, doubles(data), len(data), doubles(output)) == Status.OK
        )
        assert_allclose(output, [0.03, 0.06, 0.06, 0.02], rtol=0, atol=1e-15)
        data = np.array([0.7, 0.8])
        assert (
            call(context.handle, doubles(data), len(data), doubles(output)) == Status.OK
        )
        assert_array_equal(output[:2], 1)
        data[0] = 1.1
        assert (
            call(context.handle, doubles(data), len(data), doubles(output))
            == Status.ERR_INVALID_ARGUMENT
        )
