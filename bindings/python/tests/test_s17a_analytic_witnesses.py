# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Analytic evidence for the declared S17a profiles."""

import numpy as np
import pytest
from n4m import roles


def test_pls_logistic_baseline_and_posterior_normalization():
    x = np.arange(-3, 4, dtype=float)[:, None]
    labels = [0, 0, 1, 0, 2, 1, 2]
    model = roles.PLSLogistic(n_components=1).fit(x, labels)
    scores = model.decision_function(x)
    np.testing.assert_array_equal(scores[:, 0], np.zeros(len(x)))
    np.testing.assert_allclose(model.predict_proba(x).sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_array_equal(model.predict(x), np.argmax(scores, axis=1))


def test_ridge_pls_rank_one_shrinks_the_slope():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = roles.RidgePLS(
        n_components=1, scale_x=False, scale_y=False, ridge_lambda=5.0
    )
    # x'x = 10 and x'y = 30. The shrunken slope is 2 and the intercept is 4.
    model.fit(x, 4 + 3 * x[:, 0])
    np.testing.assert_allclose(model.predict([[2.5], [-2.5]]), [9.0, -1.0], atol=1e-13)


def test_gpr_pls_origin_predicts_the_response_mean_for_odd_targets():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    model = roles.GPRPLS(n_components=1, length_scale=0.8, noise_level=0.1)
    model.fit(x, 7 + 4 * x[:, 0])
    np.testing.assert_allclose(model.predict([[0.0]]), [7.0], atol=1e-13)


def test_recursive_pls_uses_only_the_final_window():
    x = np.arange(6.0)[:, None]
    y = np.array([99.0, -99.0, 0.0, 11.0, 14.0, 17.0])
    model = roles.RecursivePLS(n_components=1, window_size=3).fit(x, y)
    np.testing.assert_allclose(model.predict([[6.0], [7.0]]), [20.0, 23.0], atol=1e-13)


def test_direct_standardization_origin_and_intercept():
    slave = np.arange(3.0)[:, None]
    master = 3 + 2 * slave
    fit = roles.DS().fit(slave, X_target=master)
    # Through the origin the cross product is 19 and the sum of squares is five.
    np.testing.assert_allclose(fit.transform([[3.0]]), [[3 * 19 / 5]], atol=1e-12)
    centered = roles.DS(fit_intercept=True).fit(slave, X_target=master)
    np.testing.assert_allclose(centered.transform([[3.0]]), [[9.0]], atol=1e-12)


def test_derivate_nonunit_spacing_quadratic():
    x = np.arange(6.0) * 0.25
    signal = np.array([3 * x**2 + 5 * x + 7])
    method = roles.Derivate(delta=0.25, order=2).fit(signal)
    np.testing.assert_array_equal(method.transform(signal), np.full((1, 4), 6.0))


def test_second_derivative_is_exact_for_a_quadratic_with_order_two_edges():
    x = np.arange(5.0) * 0.25
    signal = np.array([3 * x**2 + 5 * x + 7])
    method = roles.SecondDerivative(delta=0.25, edge_order=2).fit(signal)
    np.testing.assert_array_equal(method.transform(signal), np.full((1, 5), 6.0))


def test_spectral_encoding_full_rank_lvse_preserves_the_standardized_gram():
    x = np.array([[-2.0, -1.0], [-1.0, 1.0], [1.0, 5.0], [2.0, 7.0]])
    fit = roles.SpectralEncoding(width=2, rank=2, standardize=True).fit(x)
    standardized = (x - x.mean(axis=0)) / x.std(axis=0)
    scores = fit.transform(x)
    np.testing.assert_allclose(
        scores @ scores.T, standardized @ standardized.T, atol=1e-13
    )


def test_spectral_encoding_gcu_rank_one_codes_preserve_positive_ratios():
    x = np.arange(1.0, 6.0)[:, None] * np.array([[1.0, 2.0, 4.0]])
    fit = roles.SpectralEncoding(kind="gcu", rank=1, max_iter=500, tol=1e-9).fit(x)
    scores = fit.transform(x)[:, 0]
    assert scores[-1] > 0
    np.testing.assert_allclose(scores / scores[-1], [0, 0.25, 0.5, 0.75, 1], atol=1e-7)


def test_log_transform_learns_one_offset_and_guards_held_out_values():
    fit = roles.LogTransform(min_value=0.5).fit([[-2.0, 1.0], [1.0, 5.0]])
    np.testing.assert_allclose(
        fit.transform([[-5.0, 0.5]]), [[np.log(0.5), np.log(3)]], atol=1e-14
    )


def test_haar_wavelet_features_for_two_equal_coefficient_bands():
    x = [[1.0, 0.0, 1.0, 0.0]]
    fit = roles.WaveletFeatures(max_level=1).fit(x)
    expect = [1 / np.sqrt(2), 0.0, 1.0, np.log(2)] * 2
    np.testing.assert_allclose(fit.transform(x), [expect], atol=1e-13)


@pytest.mark.parametrize(
    "role, centered", [(roles.WaveletPCA, True), (roles.WaveletSVD, False)]
)
def test_orthonormal_wavelet_decomposition_preserves_the_sample_gram(role, centered):
    x = np.array(
        [
            [1.0, 2.0, 3.0, 7.0],
            [2.0, 3.0, 4.0, 6.0],
            [3.0, 2.0, 2.0, 9.0],
            [4.0, 3.0, 4.0, 4.0],
            [5.0, 4.0, 1.0, 8.0],
        ]
    )
    fit = role(max_level=2, n_components=4).fit(x)
    before = x - x.mean(axis=0) if centered else x
    scores = fit.transform(x)
    np.testing.assert_allclose(
        scores @ scores.T, before @ before.T, atol=1e-11, rtol=1e-12
    )


def test_boosting_pls_geometric_shrinkage_on_an_exact_rank_one_design():
    x = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    fit = roles.BoostingPLS(n_components=1, n_estimators=3, learning_rate=0.5)
    fit.fit(x, 7 + 4 * x[:, 0])
    np.testing.assert_allclose(fit.predict([[2.0], [-2.0]]), [14.0, 0.0], atol=1e-13)
