# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent qualification cases for the Python diagnostic binding."""

import ctypes as ct
import json
from pathlib import Path

import numpy as np
import pytest
import scipy
import sklearn
from _reference_measurements import absolute_error, exact_mismatch, record_reference
from n4m import Context, N4MError
from n4m._ffi import lib
from n4m._types import Status
from n4m.metrics import diagnostics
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

_BINDING_FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "parity/fixtures/diagnostic_statistics_v1.json"
    ).read_bytes()
)


def integers(array):
    return array.ctypes.data_as(ct.POINTER(ct.c_int64))


def test_adjusted_rand_against_sklearn_with_noise_and_extreme_ids(record_property):
    a = np.array([-(2**63), -(2**63), 9, 9], dtype=np.int64)
    b = np.array([-1, 2**63 - 1, -1, 2**63 - 1], dtype=np.int64)
    # Relabel for the oracle. The class relation is independent of integer magnitude.
    expected = adjusted_rand_score([0, 0, 1, 1], [0, 1, 0, 1])
    actual = diagnostics.adjusted_rand_index(a, b)
    assert actual == expected == -0.5
    record_reference(
        record_property,
        "Crossing partitions with extreme labels",
        a,
        "scikit-learn adjusted_rand_score on dense relabeling",
        sklearn.__version__,
        absolute_error("Adjusted Rand index absolute error", actual, expected, 0),
    )
    errors = [
        abs(
            diagnostics.adjusted_rand_index(case["a"], case["b"])
            - case["adjusted_rand"]
        )
        for case in _BINDING_FIXTURE["partitions"]
    ]
    assert max(errors) == 0
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.adjusted_rand_index {max(errors):.17g}")
    assert np.isnan(diagnostics.adjusted_rand_index(a[:1], a[:1]))
    with pytest.raises(ValueError, match="same observations"):
        diagnostics.adjusted_rand_index(a, b[:1])
    with Context() as context:
        assert (
            lib.n4m_preflight_adjusted_rand_index(
                context.handle,
                integers(a),
                integers(b),
                -1,
                ct.byref(ct.c_double()),
            )
            == Status.ERR_INVALID_ARGUMENT
        )


def test_cluster_jaccard_matches_set_overlap_with_empty_and_unassigned_labels(
    record_property,
):
    a = np.array([0, 0, 1, 1, -1, -3], dtype=np.int64)
    b = np.array([0, 1, 1, -1, 1, -2], dtype=np.int64)
    sets = [[set(np.flatnonzero(labels == k)) for k in range(3)] for labels in (a, b)]
    expected = np.array(
        [
            [
                jaccard_score(
                    np.isin(np.arange(len(a)), list(left)),
                    np.isin(np.arange(len(a)), list(right)),
                )
                if left | right
                else np.nan
                for right in sets[1]
            ]
            for left in sets[0]
        ]
    )
    scores, counts, sizes_a, sizes_b = diagnostics.cluster_jaccard_matrix(a, b, 3, 3)
    expected_counts = [[len(left & right) for right in sets[1]] for left in sets[0]]
    expected_sizes_a, expected_sizes_b = (
        [len(cluster) for cluster in partition] for partition in sets
    )
    assert_array_equal(counts, expected_counts)
    assert_array_equal(sizes_a, expected_sizes_a)
    assert_array_equal(sizes_b, expected_sizes_b)
    assert_allclose(scores, expected, rtol=0, atol=0)
    defined = np.isfinite(expected)
    record_reference(
        record_property,
        "Three-bin partitions with empty bins and unassigned labels",
        np.column_stack((a, b)),
        "scikit-learn jaccard_score and Python sets",
        sklearn.__version__,
        [
            *absolute_error(
                "Defined Jaccard absolute error", scores[defined], expected[defined], 0
            ),
            exact_mismatch("Undefined cell mismatches", np.isnan(scores), ~defined),
            exact_mismatch("Intersection count mismatches", counts, expected_counts),
            exact_mismatch("Left bin size mismatches", sizes_a, expected_sizes_a),
            exact_mismatch("Right bin size mismatches", sizes_b, expected_sizes_b),
        ],
    )
    a[0] = 3
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        diagnostics.cluster_jaccard_matrix(a, b, 3, 3)

    case = _BINDING_FIXTURE["cluster_overlap"]
    actual = diagnostics.cluster_jaccard_matrix(
        case["labels_a"], case["labels_b"], len(case["sizes_a"]), len(case["sizes_b"])
    )
    defined = np.array(case["defined"])
    assert_array_equal(np.isnan(actual.jaccard), ~defined)
    assert_array_equal(actual.intersections, case["intersections"])
    assert_array_equal(actual.sizes_a, case["sizes_a"])
    assert_array_equal(actual.sizes_b, case["sizes_b"])
    expected = np.array(case["jaccard"])
    assert_array_equal(actual.jaccard[defined], expected[defined])
    delta = np.max(np.abs(actual.jaccard[defined] - expected[defined]))
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.cluster_jaccard_matrix {delta:.17g}")


@pytest.mark.parametrize("shape", [(72, 5), (21, 21), (11, 48)])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_group_means_against_numpy_by_group(shape, scale, record_property):
    rng = np.random.default_rng(413)
    x = scale * (rng.standard_t(4, size=shape) + 2.0)
    groups = rng.permutation(np.arange(len(x), dtype=np.int64) % 4)
    expected = np.stack([x[groups == g].mean(axis=0) for g in range(4)])
    result, counts = diagnostics.group_means(x, groups, 4)
    expected_counts = np.bincount(groups)
    assert_array_equal(counts, expected_counts)
    assert_allclose(result, expected, rtol=2e-13, atol=8e-15 * scale)
    record_reference(
        record_property,
        f"Shuffled Student-t groups at scale {scale:g}",
        x,
        "NumPy ndarray.mean and bincount",
        np.__version__,
        [
            *absolute_error(
                "Group mean absolute error",
                result,
                expected,
                8e-15 * scale + 2e-13 * np.abs(expected),
            ),
            exact_mismatch("Group count mismatches", counts, expected_counts),
        ],
        seed=413,
    )

    if shape == (72, 5) and scale == 1.0:
        case = _BINDING_FIXTURE["group_means"]
        means, counts = diagnostics.group_means(
            case["x"], case["groups"], len(case["counts"])
        )
        assert_array_equal(counts, case["counts"])
        assert_array_equal(means, case["means"])
        delta = np.max(np.abs(means - case["means"]))
        print(f"N4M_DIAGNOSTIC_DELTA diagnostics.group_means {delta:.17g}")


@pytest.mark.parametrize("count", [3, 64, 257])
@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_regression_scores_against_sklearn(count, scale, record_property):
    rng = np.random.default_rng(1258)
    actual = scale * (2.5 + rng.uniform(-0.75, 0.75, size=count))
    forecast = actual + scale * 0.05 * rng.normal(size=count)
    expected = [
        np.sqrt(mean_squared_error(actual, forecast)),
        mean_absolute_error(actual, forecast),
        r2_score(actual, forecast, force_finite=False),
    ]
    result = diagnostics.regression_scores(actual, forecast)
    assert result[3] == 0
    assert_allclose(result[:3], expected, rtol=2e-13, atol=0.0)
    record_reference(
        record_property,
        f"Continuous prediction errors at scale {scale:g}",
        np.column_stack((actual, forecast)),
        "scikit-learn regression metrics",
        sklearn.__version__,
        [
            *absolute_error(
                "RMSE absolute error", result[0], expected[0], 2e-13 * abs(expected[0])
            ),
            *absolute_error(
                "MAE absolute error", result[1], expected[1], 2e-13 * abs(expected[1])
            ),
            *absolute_error(
                "R² absolute error", result[2], expected[2], 2e-13 * abs(expected[2])
            ),
            exact_mismatch("R² exponent mismatches", result[3], 0),
        ],
        seed=1258,
    )

    if count == 3 and scale == 1.0:
        case = _BINDING_FIXTURE["regression_scores"]
        values = diagnostics.regression_scores(case["actual"], case["forecast"])
        delta = np.max(np.abs(np.array(values) - case["expected"]))
        assert delta <= 1e-14
        large = 2.0 ** case["scaled_forecast_exponent"]
        scaled = diagnostics.regression_scores(
            [0, 2.0 ** case["scaled_y_exponent"]], [large, large]
        )
        assert_array_equal(scaled[2:], case["scaled_r2"])
        assert diagnostics.regression_scores([1, 1], [2, 2]).r2_significand == 0.0
        print(f"N4M_DIAGNOSTIC_DELTA diagnostics.regression_scores {delta:.17g}")


@pytest.mark.parametrize(
    ("actual", "forecast"),
    [([2.0, 2.0, 2.0], [2.0, 2.0, 2.0]), ([2.0, 2.0, 2.0], [2.0, 2.1, 2.0]),
     ([2e-12, 3e-12, 4e-12], [2.5e-12, 3e-12, 3.5e-12])],
)
@pytest.mark.parametrize("force_finite", [False, True])
def test_r2_constant_conventions_match_sklearn(actual, forecast, force_finite):
    from n4m.roles import RegressionScores

    profile = "finite" if force_finite else "ieee"
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = r2_score(actual, forecast, force_finite=force_finite)
    actual_score = RegressionScores(constant_target=profile).run(
        np.asarray(forecast)[:, None], actual
    )
    assert_allclose(actual_score["r2_significand"], expected, atol=1e-12, rtol=1e-10)
    assert actual_score["r2_exponent"] == 0


@pytest.mark.parametrize("maximize", [False, True])
def test_rectangular_assignment_matches_scipy_and_refuses_infeasible_cost(
    maximize, record_property
):
    forbidden = -np.inf if maximize else np.inf
    padding = np.zeros((2, 6))
    cost = padding[:, ::2]
    cost[:] = [[5, 1, forbidden], [0, 9, 2]]
    rows, columns = diagnostics.linear_sum_assignment(cost, maximize=maximize)
    ref_rows, ref_columns = linear_sum_assignment(cost, maximize=maximize)
    assert_array_equal(rows, ref_rows)
    assert_array_equal(columns, ref_columns)
    record_reference(
        record_property,
        f"Strided rectangular assignment, maximize={maximize}",
        cost,
        "SciPy linear_sum_assignment",
        scipy.__version__,
        [
            exact_mismatch("Assigned row mismatches", rows, ref_rows),
            exact_mismatch("Assigned column mismatches", columns, ref_columns),
        ],
    )

    cost[0] = forbidden
    with pytest.raises(ValueError, match="infeasible"):
        linear_sum_assignment(cost, maximize=maximize)
    with pytest.raises(N4MError, match="NUMERICAL_FAILURE"):
        diagnostics.linear_sum_assignment(cost, maximize=maximize)

    if not maximize:
        case = _BINDING_FIXTURE["assignment"]
        max_error = 0
        for direction, key in [(False, "min_columns"), (True, "max_columns")]:
            actual_rows, actual_cols = diagnostics.linear_sum_assignment(
                case["cost"], maximize=direction
            )
            assert_array_equal(actual_rows, case["rows"])
            assert_array_equal(actual_cols, case[key])
            max_error = max(
                max_error,
                np.max(np.abs(actual_rows - case["rows"])),
                np.max(np.abs(actual_cols - case[key])),
            )
        print(f"N4M_DIAGNOSTIC_DELTA diagnostics.linear_sum_assignment {max_error}")


def test_bh_adjust_closed_form_checks_ties_order_and_subnormal_domain():
    p = np.array(_BINDING_FIXTURE["p_values"])
    # Ascending p ranks give suffix minima [0, .02, .02, .045, .048, 1].
    actual = diagnostics.bh_adjust(p)
    expected = _BINDING_FIXTURE["bh_adjusted"]
    assert_allclose(actual, expected, rtol=0, atol=1e-16)
    print(
        f"N4M_DIAGNOSTIC_DELTA diagnostics.bh_adjust {np.max(np.abs(actual - expected)):.17g}"
    )
    p[0] = np.nextafter(0.0, 1.0)
    with pytest.raises(N4MError, match="UNSUPPORTED"):
        diagnostics.bh_adjust(p)
    p[0] = -0.01
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        diagnostics.bh_adjust(p)


@pytest.mark.parametrize(("method", "oracle"), [(0, pearsonr), (1, spearmanr)])
def test_correlation_matches_scipy_ties_and_replays_seeded_permutations(
    method, oracle, record_property
):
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
    options = {
        "method": ("pearson", "spearman")[method],
        "permutations": draws,
        "seed": seed,
    }
    result = diagnostics.correlation_test(x, y, **options)
    expected = [observed, 3, 4, np.log10(90), (1 + exceed) / (1 + draws)]
    assert_allclose(result[:5], expected, rtol=0, atol=1e-14)
    assert result[5:] == (exceed, draws)
    record_reference(
        record_property,
        f"Tied {options['method']} correlation with {draws} permutations",
        np.column_stack((x, y)),
        f"SciPy {oracle.__name__} and NumPy Generator.permutation",
        f"SciPy {scipy.__version__}, NumPy {np.__version__}",
        [
            *absolute_error(
                "Correlation coefficient absolute error", result[0], expected[0], 1e-14
            ),
            exact_mismatch(
                "Distinct value count mismatches",
                np.asarray(result[1:3]),
                expected[1:3],
            ),
            *absolute_error(
                "Log10 arrangement bound absolute error", result[3], expected[3], 1e-14
            ),
            *absolute_error(
                "Corrected probability absolute error", result[4], expected[4], 1e-14
            ),
            exact_mismatch(
                "Permutation count mismatches", np.asarray(result[5:]), [exceed, draws]
            ),
        ],
        seed=seed,
    )
    x[0] = np.nan
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        diagnostics.correlation_test(x, y, **options)

    if method == 0:
        case = _BINDING_FIXTURE["correlation_test"]
        max_error = 0.0
        for profile in case["cases"]:
            oracle = pearsonr if profile["method"] == "pearson" else spearmanr
            observed = oracle(case["x"], case["y"]).statistic
            rng = np.random.default_rng(int(profile["seed"]))
            cutoff = abs(observed) - np.sqrt(np.finfo(np.float64).eps)
            exceedances = sum(
                abs(oracle(case["x"], rng.permutation(case["y"])).statistic) >= cutoff
                for _ in range(case["draws"])
            )
            assert exceedances == profile["exceedances"]
            assert_allclose(observed, profile["coefficient"], rtol=0, atol=1e-14)
            values = diagnostics.correlation_test(
                case["x"],
                case["y"],
                method=profile["method"],
                permutations=case["draws"],
                seed=int(profile["seed"]),
            )
            expected = [
                profile["coefficient"],
                case["distinct_x"],
                case["distinct_y"],
                case["log10_distinct_permutations"],
                (1 + profile["exceedances"]) / (1 + case["draws"]),
                profile["exceedances"],
                case["draws"],
            ]
            error = np.max(np.abs(np.array(values) - expected))
            assert error <= 1e-14
            max_error = max(max_error, error)
        assert max_error <= 1e-14
        print(f"N4M_DIAGNOSTIC_DELTA diagnostics.correlation_test {max_error:.17g}")


def test_exact_factor_association_checks_known_permutation_spaces():
    fixture = _BINDING_FIXTURE["factor_association_exact"]
    groups = np.array(fixture["groups"], dtype=np.int64)
    max_error = 0.0
    for case in fixture["cases"]:
        target = np.array(case["target"], dtype=np.float64)
        categorical = case["categorical"]
        result = diagnostics.factor_association_exact(
            groups, target, categorical=categorical, max_arrangements=6
        )
        # The observed allocation and its label swap maximize separation.
        assert_allclose(result, case["expected"], rtol=0, atol=1e-14)
        max_error = max(max_error, np.max(np.abs(np.asarray(result) - case["expected"])))
        with pytest.raises(N4MError, match="UNSUPPORTED"):
            diagnostics.factor_association_exact(
                groups, target, categorical=categorical, max_arrangements=5
            )
    print(f"N4M_DIAGNOSTIC_DELTA diagnostics.factor_association_exact {max_error:.17g}")


def test_holm_step_down_restores_order_and_rejects_out_of_domain_p_values():
    # In sorted order the scaled p-values are 0.02, 0.03, 0.06, 0.04.
    # The cumulative maximum floors the last entry at 0.06.
    actual = diagnostics.holm_adjust(_BINDING_FIXTURE["p_values"])
    expected = _BINDING_FIXTURE["holm_adjusted"]
    assert_allclose(actual, expected, rtol=0, atol=1e-15)
    print(
        f"N4M_DIAGNOSTIC_DELTA diagnostics.holm_adjust {np.max(np.abs(actual - expected)):.17g}"
    )
    data = np.array([0.01, 0.04, 0.03, 0.005])
    assert_allclose(
        diagnostics.holm_adjust(data), [0.03, 0.06, 0.06, 0.02], rtol=0, atol=1e-15
    )
    data = np.array([0.7, 0.8])
    assert_array_equal(diagnostics.holm_adjust(data), [1, 1])
    data[0] = 1.1
    with pytest.raises(N4MError, match="INVALID_ARGUMENT"):
        diagnostics.holm_adjust(data)


def test_assignment_of_a_large_matrix():
    cost = np.random.default_rng(4).random((700, 600))
    rows, columns = diagnostics.linear_sum_assignment(cost)
    ref_rows, ref_columns = linear_sum_assignment(cost)
    np.testing.assert_array_equal(rows, ref_rows)
    np.testing.assert_array_equal(columns, ref_columns)
