# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent linear-model and preprocessing witnesses through native roles."""

import numpy as np
import pytest
from n4m import N4MError, roles
from scipy.ndimage import gaussian_filter1d
from sklearn.linear_model import Ridge


@pytest.mark.parametrize("shape", [(24, 6), (8, 24)])
def test_ridge_predicts_like_sklearn_on_tall_and_wide_designs(shape):
    rng = np.random.default_rng(2027)
    train = rng.normal(size=shape) + 2.0
    y = 5.0 + train[:, 1] - train[:, 2] + rng.normal(size=shape[0])
    query = rng.normal(size=(5, shape[1]))
    actual = roles.Ridge(alpha=0.75, scale_x=False).fit(train, y)
    expected = Ridge(alpha=0.75, solver="svd").fit(train, y)
    np.testing.assert_allclose(
        actual.predict(query), expected.predict(query), rtol=2e-10, atol=2e-10
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        actual.predict(query[:, :-1])


def test_standardization_recovers_multivariate_affine_instrument_map():
    source = np.array([[-2.0, -1.0], [-2.0, 1.0], [2.0, -1.0], [2.0, 1.0]])
    mixing = np.array([[2.0, 3.0], [-1.0, 4.0]])
    offset = np.array([7.0, 1.0])
    target = source @ mixing + offset
    method = roles.DirectStandardization().fit(source, X_target=target)
    query = np.array([[3.0, 5.0], [-4.0, 2.0]])
    np.testing.assert_allclose(
        method.transform(query), query @ mixing + offset, rtol=1e-12, atol=1e-12
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform(query[:, :1])


def test_correlation_filter_selects_a_negative_unit_correlation():
    y = np.array([-1.0, -1.0, 1.0, 1.0])
    orthogonal = np.array([-1.0, 1.0, -1.0, 1.0])
    train = np.column_stack((orthogonal, -y, np.ones(4)))
    method = roles.CorrelationFilter(threshold=0.75).fit(train, y)
    np.testing.assert_array_equal(method.selected_indices_, [1])
    np.testing.assert_array_equal(method.transform([[7.0, 11.0, 13.0]]), [[11.0]])
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform([[7.0, 11.0]])


def test_xcorr_realigns_unique_one_bin_shift():
    reference = np.array([0.0, 0.0, 3.0, 7.0, 2.0, 0.0, 0.0])
    query = np.array([[0.0, 0.0, 0.0, 3.0, 7.0, 2.0, 0.0]])
    method = roles.CrossCorrelationAlignment(reference=reference, max_shift=1)
    method.fit(reference[None, :])
    np.testing.assert_array_equal(method.transform(query), reference[None, :])
    with pytest.raises(N4MError, match="SHAPE_MISMATCH"):
        method.transform(query[:, :-1])


def test_linear_stack_compression_preserves_composed_affine_predictions():
    base_weights = np.array([[1.0, 0.0], [-2.0, 3.0], [1.0, 2.0]])
    base_bias = np.array([1.0, -4.0])
    meta_weights = np.array([[2.0, 4.0], [-3.0, 1.0]])
    meta_bias = np.array([5.0, -2.0])
    query = np.array([[0.0, 0.0, 0.0], [2.0, 1.0, 4.0]])
    expected = (query @ base_weights + base_bias) @ meta_weights + meta_bias
    method = roles.method_class("aom_pop.linear_stack_compress")(
        base_intercepts=base_bias,
        meta_weights=meta_weights.ravel(),
        meta_intercept=meta_bias,
    )
    out = method.run(base_weights)
    np.testing.assert_array_equal(
        query @ out["coefficients"] + out["intercept"].ravel(), expected
    )
    with pytest.raises(N4MError, match="SHAPE_MISMATCH|INVALID_ARGUMENT"):
        method.run(base_weights[:, :1])


def test_fixed_instrument_broadening_matches_scipy_gaussian_impulse():
    axis = np.arange(1000.0, 1041.0)
    spectra = np.zeros((2, axis.size))
    spectra[0, 20], spectra[1, 21] = 1.0, 2.0
    fwhm = 4.0
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    expected = gaussian_filter1d(spectra, sigma, axis=1, truncate=4.0)
    actual = roles.InstrumentBroaden(fwhm=fwhm, seed=107).augment(spectra, axis=axis)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-15)
    np.testing.assert_allclose(actual.sum(axis=1), [1.0, 2.0], rtol=0, atol=2e-15)
