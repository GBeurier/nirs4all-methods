# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Small, interpretable numerical witnesses through the public native roles."""

import numpy as np
import pytest
from n4m import N4MError, roles


def test_variance_threshold_keeps_only_columns_above_population_variance():
    train = np.array([[10.0, 0.0, 0.0], [10.0, 2.0, 4.0]])
    test = np.array([[11.0, 3.0, 7.0]])
    method = roles.VarianceFilter(threshold=1.0).fit(train)
    # Column variances are exactly 0, 1, 4; the threshold is strict.
    np.testing.assert_array_equal(method.selected_indices_, [2])
    np.testing.assert_array_equal(method.transform(test), [[7.0]])
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform(test[:, :2])


def test_local_centering_uses_paired_training_means():
    source = np.array([[1.0, 2.0], [5.0, 8.0]])
    target = np.array([[6.0, 0.0], [4.0, 12.0]])
    method = roles.LocalCentering().fit(source, X_target=target)
    np.testing.assert_array_equal(method.transform([[10.0, 20.0]]), [[12.0, 21.0]])


def test_weighted_snv_respects_nonuniform_weights():
    method = roles.WeightedSNV(weights=(1.0, 3.0)).fit([[9.0, 7.0]])
    np.testing.assert_allclose(
        method.transform([[1.0, 3.0]]),
        [[-np.sqrt(3), 1 / np.sqrt(3)]],
        rtol=1e-14,
        atol=1e-14,
    )


def test_vsn_retains_training_correlation_weights():
    train = np.array([[1.0, 2.0, 7.0], [2.0, 4.0, 7.0], [3.0, 6.0, 7.0]])
    method = roles.VariableSortingNormalization(eps=0.25).fit(train)
    # The first two columns are perfectly correlated with the row mean;
    # the constant column contributes the epsilon floor.
    values = np.array([[1.0, 5.0, 7.0]])
    weights = np.array([4.0, 4.0, 1.0]) / 9
    centered = values - np.average(values, axis=1, weights=weights)[:, None]
    expect = (
        centered / np.sqrt(np.average(centered**2, axis=1, weights=weights))[:, None]
    )
    np.testing.assert_allclose(method.transform(values), expect, rtol=1e-14, atol=1e-14)


def test_piecewise_snv_uses_independent_bands():
    method = roles.PiecewiseSNV(window_size=2).fit([[4.0, 5.0, 12.0, 11.0, 7.0]])
    # Each complete pair normalizes separately; the singleton tail centers to zero.
    np.testing.assert_array_equal(
        method.transform([[1.0, 3.0, 80.0, 60.0, 55.0]]),
        [[-1.0, 1.0, 1.0, -1.0, 0.0]],
    )


def test_piecewise_msc_inverts_distinct_affine_scatter_in_each_band():
    reference = np.array([1.0, 2.0, 4.0, 8.0])
    method = roles.PiecewiseMSC(window_size=2, reference=reference).fit([reference])
    # The first band has slope 2 and offset 3; the second has slope 4 and offset -6.
    np.testing.assert_allclose(
        method.transform([[5.0, 7.0, 10.0, 26.0]]), [reference], rtol=1e-14, atol=1e-14
    )


def test_localized_msc_inverts_global_affine_scatter_in_overlapping_windows():
    reference = np.array([1.0, 2.0, 4.0, 8.0, 10.0])
    method = roles.LocalizedMSC(window_size=3, reference=reference).fit([reference])
    np.testing.assert_allclose(
        method.transform([3 * reference + 2]), [reference], rtol=1e-14, atol=1e-14
    )


def test_slope_bias_applies_fitted_affine_correction():
    source = np.array([[1.0], [2.0], [4.0]])
    method = roles.SlopeBiasCorrection().fit(source, y=3 * source[:, 0] - 2)
    np.testing.assert_array_equal(method.transform([[9.0], [11.0]]), [[25.0], [31.0]])


def test_piecewise_direct_standardization_window_one_is_columnwise_affine():
    source = np.array([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    target = source * [2.0, -3.0] + [7.0, 1.0]
    method = roles.PiecewiseDirectStandardization(window_size=1).fit(
        source, X_target=target
    )
    test = np.array([[3.0, 5.0]])
    np.testing.assert_allclose(
        method.transform(test), [[13.0, -14.0]], rtol=1e-12, atol=1e-12
    )


def test_robust_direct_standardization_retains_an_exact_affine_map():
    source = np.array([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    mixing = np.array([[2.0, 3.0], [-1.0, 4.0]])
    target = source @ mixing + [7.0, 1.0]
    method = roles.RobustDirectStandardization(trim_quantile=1.0, max_iter=1)
    method.fit(source, X_target=target)
    np.testing.assert_allclose(
        method.transform([[3.0, 5.0]]), [[8.0, 30.0]], rtol=1e-12, atol=1e-12
    )


def test_saps_augments_the_axis_aligned_first_principal_component():
    source = np.array([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    target = source @ [[2.0, 3.0], [-1.0, 4.0]]
    # The covariance is diagonal and the first eigenvector is e1 up to sign.
    # Augmenting it by -2*x1 would produce the same ridge predictions.
    aug = np.column_stack((source, 2 * source[:, 0]))
    coef = np.linalg.solve(aug.T @ aug + np.eye(3), aug.T @ target)
    expected = np.array([[3.0, 5.0, 6.0]]) @ coef
    method = roles.ScoreAugmentedProjectionStandardization(
        n_components=1,
        score_weight=2.0,
        fit_intercept=False,
        ridge=1.0,
    ).fit(source, X_target=target)
    np.testing.assert_allclose(
        method.transform([[3.0, 5.0]]), expected, rtol=1e-12, atol=1e-12
    )


def test_icoshift_recovers_a_single_band_translation():
    reference = np.array([0.0, 0.0, 1.0, 4.0, 2.0, 0.0, 0.0])
    shifted = np.array([[0.0, 0.0, 0.0, 1.0, 4.0, 2.0, 0.0]])
    method = roles.IcoshiftAlignment(reference=reference, interval_size=7, max_shift=1)
    np.testing.assert_array_equal(
        method.fit([reference]).transform(shifted), [reference]
    )


def test_dtw_recovers_a_zero_cost_plateau_warp():
    reference = np.array([0.0, 2.0, 5.0, 9.0, 9.0])
    stretched = np.array([[0.0, 0.0, 2.0, 5.0, 9.0]])
    method = roles.DynamicTimeWarpingAlignment(reference=reference).fit([reference])
    np.testing.assert_array_equal(method.transform(stretched), [reference])


def test_cow_agrees_with_exhaustive_two_segment_warp():
    # cow.m layout: interval_size 4 on 9 points gives two segments of 4 intervals sharing
    # the boundary point 4, which slack 1 moves to 3, 4 or 5.
    reference = np.array([0.0, 1.0, 4.0, 2.0, 0.0, 0.0, 1.0, 3.0, 1.0])
    shifted = np.array([0.0, 0.0, 1.0, 4.0, 2.0, 0.0, 0.0, 3.0, 1.0])

    def warp(segment):
        return np.interp(
            np.linspace(0, len(segment) - 1, 5), np.arange(len(segment)), segment
        )

    scores = {}
    for cut in (3, 4, 5):
        sides = (warp(shifted[: cut + 1]), warp(shifted[cut:]))
        rho = sum(
            np.corrcoef(ref, side)[0, 1]
            for ref, side in zip((reference[:5], reference[4:]), sides, strict=True)
        )
        scores[cut] = rho, np.concatenate((sides[0], sides[1][1:]))
    best = max(scores, key=lambda cut: scores[cut][0])
    assert best == 5
    method = roles.CorrelationOptimizedWarping(
        reference=reference, interval_size=4, max_shift=1
    )
    method.fit([reference])
    np.testing.assert_allclose(
        method.transform([shifted]), [scores[best][1]], rtol=1e-14, atol=1e-14
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform([shifted[:8]])


def test_fused_sparse_pls_three_feature_fusion_has_closed_form():
    from itertools import product

    train = np.array(list(product((-1.0, 1.0), repeat=3)))
    target = 3.0 + 2.0 * train[:, 1]
    heldout = [[-3.0, 4.0, 7.0]]
    fused = roles.FusedSparsePLS(n_components=1, l1_lambda=0.0, fusion_lambda=1.0)
    # Isotropic training design gives initial coefficients [0, 2, 0].
    # Each fusion pass halves the middle coefficient towards its neighbor
    # mean of zero, with endpoints fixed. Four passes leave 2/16.
    np.testing.assert_allclose(
        fused.fit(train, target).predict(heldout), [3.5], rtol=1e-14, atol=1e-14
    )
    zero = roles.FusedSparsePLS(n_components=1, l1_lambda=1e6, fusion_lambda=1.0)
    np.testing.assert_allclose(
        zero.fit(train, target).predict(heldout), [3.0], rtol=1e-14, atol=1e-14
    )


def test_mir_pls_inverts_one_dimensional_calibration_with_regularization():
    target = np.arange(4.0)
    source = (2 * target + 4)[:, None]
    heldout = np.array([[11.0], [1.0]])
    # The reverse one-component fit has exact slope two. Its regularized
    # inverse is 2 / (4 + 1e-6) around the training feature and target means.
    expect = 1.5 + (heldout[:, 0] - 7) * 2 / (4 + 1e-6)
    model = roles.MIRPLS(n_components=1).fit(source, target)
    np.testing.assert_allclose(model.predict(heldout), expect, rtol=1e-14, atol=1e-14)


def test_sipls_replays_exhaustive_sklearn_interval_fixture():
    import json
    from pathlib import Path

    fixture = (
        Path(__file__).resolve().parents[3]
        / "parity/fixtures/synthetic_sipls_interval_combinations_v1.json"
    )
    case = json.loads(fixture.read_text(encoding="utf-8"))

    def matrix(row):
        return np.array(row["values"], dtype=np.float64).reshape(row["shape"])

    params = case["generator"]["params"]
    data = case["data"]
    train = matrix(data["X"])
    target = matrix(data["Y"])
    _check_sipls(train, target, params, case["expected"])


def _check_sipls(train, target, params, expected) -> float:
    import pls4all

    rows = np.arange(len(train))
    with (
        pls4all.Context() as context,
        pls4all.Config() as config,
        pls4all.ValidationPlan() as plan,
    ):
        config.algorithm = pls4all.Algorithm.PLS_REGRESSION
        config.solver = pls4all.Solver.NIPALS
        config.n_components = params["n_components"]
        plan.n_samples = len(train)
        for validation in np.array_split(rows, params["n_splits"]):
            plan.add_fold(np.setdiff1d(rows, validation).tolist(), validation.tolist())
        result = pls4all.sipls_select(
            context,
            config,
            train,
            target,
            plan,
            interval_width=params["interval_width"],
            combination_size=params["combination_size"],
        )
        try:
            expected_rmse = np.reshape(
                expected["rmse_by_combination"]["values"], (1, -1)
            )
            actual_rmse = result.matrix("rmse_by_combination")
            for field in (
                "intervals",
                "candidate_interval_indices",
                "selected_interval_indices",
                "selected_feature_indices",
            ):
                np.testing.assert_array_equal(
                    result.vector_int64(field), expected[field]["values"]
                )
            np.testing.assert_allclose(
                actual_rmse,
                expected_rmse,
                rtol=1e-8,
                atol=1e-8,
            )
            assert (
                result.scalar("best_combination_index")
                == expected["best_combination_index"]["values"][0]
            )
            return float(np.max(np.abs(actual_rmse - expected_rmse)))
        finally:
            result.close()


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "targets", "components", "folds", "width", "size"),
    [
        (101, 29, 13, 1, 1, 4, 3, 1),
        (202, 34, 17, 2, 2, 5, 4, 2),
        (303, 19, 26, 3, 3, 3, 5, 3),
    ],
    ids=("univariate-short-tail", "bivariate-two-interval", "wide-three-interval"),
)
def test_sipls_live_exhaustive_interval_oracle(
    seed, rows, columns, targets, components, folds, width, size, record_property
):
    import json
    from importlib.metadata import version

    from parity.python_generator.src.pls4all_parity.suites import (
        _sipls_selection_expected,
    )

    rng = np.random.default_rng(seed)
    train = rng.normal(size=(rows, columns))
    train *= np.linspace(0.5, 3.0, columns)
    train += np.linspace(-2.0, 4.0, columns)
    signal = np.column_stack([train[:, 0], train[:, width], train[:, -1]])[:, :targets]
    target = signal + 0.1 * rng.normal(size=(rows, targets))
    params = {
        "n_components": components,
        "n_splits": folds,
        "interval_width": width,
        "combination_size": size,
    }
    expected = _sipls_selection_expected(train, target, **params)
    delta = _check_sipls(train, target, params, expected)
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": f"{targets} targets, {size} intervals, {folds} folds",
                "seed": seed,
                "shape": [rows, columns],
                "reference": {
                    "name": "Exhaustive interval enumeration with scikit-learn PLSRegression",
                    "language": "Python",
                    "version": ", ".join(
                        f"{dep} {version(dep)}"
                        for dep in ("numpy", "scipy", "scikit-learn")
                    ),
                },
                "metrics": [
                    {
                        "name": "max. absolute RMSE error",
                        "value": delta,
                        "tolerance": 1e-8,
                    },
                    {"name": "index mismatches", "value": 0, "tolerance": 0},
                ],
            }
        ),
    )


def test_cow_zero_slack_disables_warping_in_two_segments():
    reference = np.array([0.0, 1.0, 4.0, 2.0, 0.0, 0.0, 1.0, 3.0])
    shifted = np.array([[0.0, 0.0, 1.0, 4.0, 2.0, 0.0, 0.0, 3.0]])
    method = roles.CorrelationOptimizedWarping(
        reference=reference, interval_size=4, max_shift=0
    )
    method.fit([reference])
    np.testing.assert_array_equal(method.transform(shifted), shifted)
