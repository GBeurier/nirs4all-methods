# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The threshold of the pls4all sparse wrappers changes the fit.

The expected models come from a numpy implementation of sparse PLS (Chun and
Keles, 2010) with SIMPLS (de Jong, 1993) on the selected features.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest
from pls4all import Config
from n4m.roles import SparsePLSDA
from pls4all.sklearn import SparsePLSDAClassifier, SparsePLSRegression


def simpls(X, Y, n_components):
    """Coefficients and unit-score weights of SIMPLS on centred data."""
    S, R, Q, V = X.T @ Y, [], [], []
    for _ in range(n_components):
        r = np.linalg.svd(S, full_matrices=False)[0][:, 0]
        t = X @ r
        r, t = r / np.linalg.norm(t), t / np.linalg.norm(t)
        v = X.T @ t
        for _ in range(2):
            for other in V:
                v = v - other * (other @ v)
        v /= np.linalg.norm(v)
        S = S - np.outer(v, v @ S)
        R.append(r), Q.append(Y.T @ t), V.append(v)
    return np.array(R).T @ np.array(Q), np.array(R).T


def threshold(z, eta):
    return np.sign(z) * np.maximum(np.abs(z) - eta * np.abs(z).max(), 0.0)


def sparse_pls(X, Y, n_components, eta, select="pls2"):
    """Coefficients for standardized X and the features that they use.

    ``select`` is that of the R package spls: the next direction is searched on the
    residuals of Y (``pls2``) or on X without the span of the projection (``simpls``).
    """
    active, residual, deflated = np.zeros(X.shape[1], bool), Y, X
    for k in range(1, n_components + 1):
        Z = deflated.T @ residual
        Z = Z / np.median(np.abs(Z))
        if Z.shape[1] == 1:
            direction = threshold(Z[:, 0], eta)
        else:
            direction = np.full(len(Z), 10.0)
            for _ in range(1000):
                step = Z @ (Z.T @ direction)
                previous, direction = direction, threshold(
                    Z @ (Z.T @ (step / np.linalg.norm(step))), eta)
                if np.abs(direction - previous).max() < 1e-9:
                    break
        active |= direction != 0
        beta = np.zeros((X.shape[1], Y.shape[1]))
        beta[active], weights = simpls(X[:, active], Y, min(k, active.sum()))
        if select == "pls2":
            residual = Y - X @ beta
        else:
            projection = np.zeros((X.shape[1], weights.shape[1]))
            projection[active] = weights
            deflated = X - X @ projection @ np.linalg.pinv(projection)
    return beta, active


@pytest.fixture
def spectra():
    rng = np.random.default_rng(3)
    latent = rng.normal(size=(40, 3))
    X = latent @ rng.normal(size=(3, 24)) * np.linspace(0.2, 3.0, 24)
    X += 0.1 * rng.normal(size=X.shape)
    y = latent @ [1.0, -0.5, 0.25] + 0.05 * rng.normal(size=40)
    return X, y, (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


@pytest.mark.parametrize("eta, dropped", [(0.0, 0), (0.05, 0), (0.5, 1), (0.9, 18)])
def test_sparse_pls_regression_uses_its_threshold(spectra, eta, dropped) -> None:
    X, y, Z = spectra
    beta, active = sparse_pls(Z, y[:, None] - y.mean(), 2, eta)
    assert (~active).sum() == dropped
    model = SparsePLSRegression(n_components=2, sparsity_lambda=eta).fit(X, y)
    np.testing.assert_allclose(
        model.predict(X), (Z @ beta).ravel() + y.mean(), rtol=0, atol=1e-9)
    np.testing.assert_array_equal(model.coef_.ravel() != 0, active)
    np.testing.assert_array_equal(
        pickle.loads(pickle.dumps(model)).predict(X), model.predict(X))


def test_the_default_threshold_drops_features_without_signal(spectra) -> None:
    _, y, Z = spectra
    noise = np.random.default_rng(5).normal(size=(40, 24))
    X = np.hstack([Z, noise])
    scaled = (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)
    beta, active = sparse_pls(scaled, y[:, None] - y.mean(), 2, 0.05)
    assert active[:24].all() and not active.all()
    model = SparsePLSRegression().fit(X, y)
    np.testing.assert_array_equal(model.coef_.ravel() != 0, active)
    np.testing.assert_allclose(
        model.predict(X), (scaled @ beta).ravel() + y.mean(), rtol=0, atol=1e-9)


@pytest.mark.parametrize("eta", [0.0, 0.5])
def test_sparse_pls_regression_scores_are_those_of_the_selected_features(spectra, eta) -> None:
    X, y, Z = spectra
    _, active = sparse_pls(Z, y[:, None] - y.mean(), 2, eta)
    expected = Z[:, active] @ simpls(Z[:, active], y[:, None] - y.mean(), 2)[1]
    scores = SparsePLSRegression(n_components=2, sparsity_lambda=eta).fit(X, y).transform(X)
    for column in range(2):
        cosine = scores[:, column] @ expected[:, column] / (
            np.linalg.norm(scores[:, column]) * np.linalg.norm(expected[:, column]))
        assert abs(cosine) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("eta", [0.0, 0.05, 0.3, 0.9])
def test_sparse_pls_da_uses_its_threshold(spectra, eta) -> None:
    X, y, Z = spectra
    labels = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    classes = np.eye(3)[labels]
    # The kernel follows spls with select = "simpls", see fit_sparse_pls_da.
    beta, active = sparse_pls(Z, classes - classes.mean(axis=0), 2, eta, select="simpls")
    indicator = SparsePLSDA(sparsity_lambda=eta, classifier="indicator").fit(X, labels)
    np.testing.assert_allclose(
        indicator.decision_function(X), Z @ beta + classes.mean(axis=0), rtol=0, atol=1e-9)
    # Both forms fit by default the linear discriminant of spls::splsda on the scores.
    scores = Z[:, active] @ simpls(Z[:, active], classes - classes.mean(axis=0), 2)[1]
    means = np.linalg.solve(classes.T @ classes, classes.T @ scores)
    within = scores - classes @ means
    slopes = np.linalg.solve(within.T @ within / (len(X) - 3), means.T)
    expected = scores @ slopes - 0.5 * np.sum(means.T * slopes, axis=0) + np.log(classes.mean(axis=0))
    for model in (SparsePLSDAClassifier(sparsity_lambda=eta), SparsePLSDA(sparsity_lambda=eta)):
        np.testing.assert_allclose(
            model.fit(X, labels).decision_function(X), expected, rtol=1e-8, atol=1e-7)


def test_config_stores_the_threshold_in_the_native_object() -> None:
    with Config() as cfg:
        assert cfg.sparsity_lambda == 0.0
        cfg.sparsity_lambda = 0.25
        assert cfg.sparsity_lambda == 0.25
        with pytest.raises(Exception, match="(?i)invalid"):
            cfg.sparsity_lambda = -1.0
