# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Fitted state and settings of the hand-written Python wrappers."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest
from n4m import roles
from n4m.model_selection.splitters import SPXYFold
from n4m.transform.scaling import Normalize, SimpleScale
from n4m.transform.smoothing import NorrisWilliams
from pls4all import Config
from pls4all._ffi import lib
from pls4all.sklearn import SparsePLSDAClassifier, SparsePLSRegression
from sklearn.cross_decomposition import PLSRegression as SklearnPLS


@pytest.fixture
def spectra():
    rng = np.random.default_rng(3)
    latent = rng.normal(size=(40, 3))
    X = latent @ rng.normal(size=(3, 24)) * np.linspace(0.2, 3.0, 24)
    X += 0.1 * rng.normal(size=X.shape)
    y = latent @ [1.0, -0.5, 0.25] + 0.05 * rng.normal(size=40)
    return X, y


@pytest.mark.parametrize("operator, low, high", [
    (SimpleScale(), 0.0, 1.0), (Normalize(-1.0, 2.0), -1.0, 2.0)])
def test_new_rows_are_scaled_with_the_training_range(spectra, operator, low, high) -> None:
    X, _ = spectra
    train, new = X[:30], X[30:]
    smallest, largest = train.min(axis=0), train.max(axis=0)
    expected = low + (new - smallest) / (largest - smallest) * (high - low)
    operator.fit(train)
    np.testing.assert_allclose(operator.transform(new), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(operator.transform(new[:1]), expected[:1], rtol=1e-12, atol=1e-12)


def test_norris_williams_uses_the_centred_gap_and_keeps_the_other_formulation(spectra) -> None:
    X, _ = spectra
    default = NorrisWilliams().fit(X).transform(X)
    np.testing.assert_array_equal(default, roles.NorrisWilliams().fit(X).transform(X))
    other = NorrisWilliams(formulation="smooth_then_difference").fit(X).transform(X)
    assert np.abs(other - default).max() > 1e-3


def test_sparsity_lambda_changes_the_sparse_pls_da_scores(spectra) -> None:
    X, y = spectra
    labels = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    scores = {}
    for value in (0.0, 0.3, 0.9):
        fitted = SparsePLSDAClassifier(n_components=2, sparsity_lambda=value).fit(X, labels)
        role = roles.SparsePLSDA(n_components=2, sparsity_lambda=value).fit(X, labels)
        np.testing.assert_array_equal(fitted.predict(X), role.predict(X))
        scores[value] = fitted.decision_function(X)
    assert np.abs(scores[0.3] - scores[0.0]).max() > 1e-3
    assert np.abs(scores[0.9] - scores[0.3]).max() > 1e-3


def test_sparsity_lambda_moves_sparse_pls_regression_away_from_pls(spectra) -> None:
    X, y = spectra
    dense = SklearnPLS(n_components=2, scale=True).fit(X, y).predict(X).ravel()
    zero = SparsePLSRegression(n_components=2, sparsity_lambda=0.0).fit(X, y).predict(X).ravel()
    sparse = SparsePLSRegression(n_components=2, sparsity_lambda=0.5).fit(X, y).predict(X).ravel()
    np.testing.assert_allclose(zero, dense, rtol=0, atol=1e-9)
    assert np.abs(sparse - dense).max() > 1e-3


def test_config_settings_are_native_and_unknown_names_are_refused() -> None:
    with Config() as cfg:
        cfg.max_iter = 7
        cfg.sparsity_lambda = 0.25
        iterations, sparsity = ctypes.c_int32(), ctypes.c_double()
        lib.n4m_config_get_max_iter(cfg.handle, ctypes.byref(iterations))
        lib.n4m_config_get_sparsity_lambda(cfg.handle, ctypes.byref(sparsity))
        assert (iterations.value, sparsity.value) == (7, 0.25)
        with pytest.raises(AttributeError):
            cfg.sparsity = 0.25
        with pytest.raises(Exception, match="(?i)invalid"):
            cfg.sparsity_lambda = -1.0


def test_spxy_refuses_a_target_distance_it_does_not_compute() -> None:
    with pytest.raises(ValueError, match="mahalanobis"):
        SPXYFold(y_metric="mahalanobis")
