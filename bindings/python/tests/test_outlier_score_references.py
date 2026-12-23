# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Scores of the spectral outlier filters against NumPy and scikit-learn."""

import numpy as np
import pytest
from n4m import roles
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.neighbors import LocalOutlierFactor

X = np.random.default_rng(92).normal(size=(30, 7))


def leverage(x):
    model = PCA(n_components=5).fit(x)
    return np.sum(model.transform(x) ** 2 / model.explained_variance_, axis=1)


def residual(x):
    model = PCA(n_components=5).fit(x)
    return np.sum((x - model.inverse_transform(model.transform(x))) ** 2, axis=1)


def mahalanobis(x):
    """Distance of the PCA scores to their centre, with covariance divisor n - 1."""
    scores = PCA(n_components=5).fit_transform(x)
    squared = EmpiricalCovariance().fit(scores).mahalanobis(scores)
    return np.sqrt(squared * (len(x) - 1) / len(x))


def outlier_factor(x):
    return -LocalOutlierFactor(n_neighbors=20).fit(x).negative_outlier_factor_


# Methods adds 1e-10 times the mean variance to a covariance before it inverts it.
@pytest.mark.parametrize(
    "method,reference",
    [
        ("pca_leverage", leverage),
        ("pca_residual", residual),
        ("mahalanobis", mahalanobis),
        ("lof", outlier_factor),
    ],
)
def test_filter_scores(method, reference):
    model = roles.XOutlierFilter(
        diagnostics=True, method=method, n_components=5, contamination=0.1
    ).fit(X)
    scores = np.ravel(model.fit_result_["scores"])
    np.testing.assert_allclose(scores, reference(X), rtol=1e-9, atol=1e-12)


def test_hat_leverage():
    model = roles.HighLeverageFilter(method="hat", n_components=5).fit(X)
    centred = X - X.mean(axis=0)
    expected = np.diag(centred @ np.linalg.pinv(centred))
    np.testing.assert_allclose(
        np.ravel(model.fit_result_["leverages"]), expected, rtol=1e-9, atol=1e-12
    )
