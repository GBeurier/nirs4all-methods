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


def test_correlation_weighted_snv_retains_training_weights():
    train = np.array([[1.0, 2.0, 7.0], [2.0, 4.0, 7.0], [3.0, 6.0, 7.0]])
    method = roles.CorrelationWeightedSNV(eps=0.25).fit(train)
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
    # inverse is 2 / (4 * (1 + 1e-6)) around the training feature and target means.
    expect = 1.5 + (heldout[:, 0] - 7) * 2 / (4 * (1 + 1e-6))
    model = roles.MIRPLS(n_components=1).fit(source, target)
    np.testing.assert_allclose(model.predict(heldout), expect, rtol=1e-14, atol=1e-14)



def test_cow_zero_slack_disables_warping_in_two_segments():
    reference = np.array([0.0, 1.0, 4.0, 2.0, 0.0, 0.0, 1.0, 3.0])
    shifted = np.array([[0.0, 0.0, 1.0, 4.0, 2.0, 0.0, 0.0, 3.0]])
    method = roles.CorrelationOptimizedWarping(
        reference=reference, interval_size=4, max_shift=0
    )
    method.fit([reference])
    np.testing.assert_array_equal(method.transform(shifted), shifted)


def test_scars_stability_and_fold_error_with_recorded_draws():
    """Check Zheng et al.'s stability rule and the restricted one-component path."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(24, 8))
    y = 4 + 3 * x[:, 1] - x[:, 5] + rng.normal(size=len(x)) / 5

    def slopes(train, columns):
        # One-component PLS1 regresses on the score X (X' y), with no need
        # to normalize the direction or iterate a latent-variable solver.
        design = x[train][:, columns]
        design = design - design.mean(axis=0)
        response = y[train] - y[train].mean()
        direction = design.T @ response
        score = design @ direction
        return direction * ((score @ response) / (score @ score))

    active = np.arange(x.shape[1])
    ratios = np.geomspace(1, 2 / x.shape[1], 3)
    draws = []
    stability = np.zeros((len(ratios), x.shape[1]))
    masks = np.zeros_like(stability)
    errors = []
    for loop, ratio in enumerate(ratios):
        samples = [rng.permutation(len(x)) for _ in range(6)]
        draws.extend(samples)
        coefs = np.stack([slopes(sample[:18], active) for sample in samples])
        stability[loop, active] = np.abs(coefs.mean(axis=0)) / coefs.std(axis=0, ddof=1)
        keep = np.argsort(-stability[loop])[: round(x.shape[1] * ratio)]
        weights = stability[loop, keep]
        picks = rng.choice(keep, size=x.shape[1], p=weights / weights.sum())
        draws.append(picks)
        active = np.unique(picks)
        masks[loop, active] = 1

        # Interleaved three-fold validation, with each subset held fixed.
        residual = np.empty_like(y)
        for fold in range(3):
            test = np.arange(len(x)) % 3 == fold
            query = x[test][:, active] - x[~test][:, active].mean(axis=0)
            residual[test] = y[test] - y[~test].mean() - query @ slopes(~test, active)
        errors.append(np.sqrt(np.mean(residual**2)))

    method = roles.SCARS(
        n_components=1, n_loops=3, n_monte_carlo=6, n_folds=3,
        sample_ratio=0.75, cv_order="original",
    )
    fit = method.fit(x, y, draws=draws)
    result = fit.fit_result_
    for field, expected in (
        ("stability_by_loop", stability),
        ("ratio_by_loop", ratios[None, :]),
        ("rmsecv_by_loop", [errors]),
    ):
        np.testing.assert_allclose(result[field], expected, atol=1e-12, rtol=1e-10)
    np.testing.assert_array_equal(result["subset_mask_by_loop"], masks)
    best = np.argmin(errors)
    assert result["best_loop"] == best
    np.testing.assert_array_equal(fit.selected_indices_, np.flatnonzero(masks[best]))

    # The third-ranked variable still has positive stability. At the final
    # step only the top two are eligible for adaptive resampling.
    rejected = np.argsort(-stability[-1])[2]
    assert stability[-1, rejected] > 0
    draws[-1][0] = rejected
    with pytest.raises(N4MError, match="outside the sampled set"):
        method.fit(x, y, draws=draws)


@pytest.mark.parametrize("rank", ["coefficient", "selectivity_ratio"])
def test_variable_select_one_component(rank):
    rng = np.random.default_rng(108)
    x = rng.normal(size=(30, 8))
    y = x[:, 2] - x[:, 6] + 0.1 * rng.normal(size=len(x))
    centered = x - x.mean(axis=0)
    target = y - y.mean()
    w = centered.T @ target
    t = centered @ w
    if rank == "coefficient":
        scores = abs(w * (t @ target) / (t @ t))
    else:
        fitted = np.outer(t, (t @ centered) / (t @ t))
        scores = (fitted**2).sum(axis=0) / ((centered - fitted)**2).sum(axis=0)
    model = roles.VariableSelect(rank_method=rank, n_components=1, top_k=3).fit(x, y)
    np.testing.assert_allclose(model.fit_result_["scores"].ravel(), scores, rtol=0, atol=1e-12)
    selected = np.sort(np.argsort(-scores)[:3])
    np.testing.assert_array_equal(np.sort(model.selected_indices_), selected)
    np.testing.assert_array_equal(model.transform(x), x[:, selected])
