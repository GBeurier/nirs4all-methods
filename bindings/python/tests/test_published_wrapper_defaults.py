# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Defaults that the Python wrappers have published since 1.10.0.

Some differ from the defaults of ``n4m.roles``. Both are valid settings, so a
change of either is a change of published results.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from n4m import roles
from n4m.metrics import diagnostics
from n4m.model_selection import splitters
from n4m.transform.smoothing import NorrisWilliams
from pls4all import sklearn as wrappers

PUBLISHED = {
    wrappers.PLSRegression: {"solver": "simpls", "scale_x": True, "scale_y": False},
    wrappers.OPLSRegression: {"scale_y": False},
    wrappers.SparsePLSRegression: {"sparsity_lambda": 0.05, "scale_x": True, "scale_y": False},
    wrappers.SparseSimplsRegression: {"sparsity_lambda": 0.05},
    wrappers.Ridge: {"alpha": 1.0, "scale_x": False},
    wrappers.RidgePLSRegression: {"ridge_lambda": 1.0},
    wrappers.RobustPLSRegression: {"huber_k": 4.0, "max_irls_iter": 30},
    wrappers.RecursivePLSRegression: {"window_size": 50},
    wrappers.LWPLSRegression: {"n_neighbors": 30},
    wrappers.PDSTransformer: {"window_half_width": 5},
    wrappers.RandomSubspacePLSRegression: {"features_per_subspace": 0},
    wrappers.REPSelector: {"vip_threshold": 0.5},
    splitters.SPXYFold: {"n_splits": 5, "y_metric": "mahalanobis"},
    splitters.SPXYGroupFold: {"n_splits": 5, "y_metric": "mahalanobis", "aggregation": "mean"},
    diagnostics.factor_association_exact: {"max_arrangements": 10_000_000},
}
UNSCALED = {"scale_x": False, "scale_y": False}


@pytest.fixture
def spectra():
    rng = np.random.default_rng(3)
    latent = rng.normal(size=(60, 3))
    X = latent @ rng.normal(size=(3, 24)) * np.linspace(0.2, 3.0, 24)
    X += 0.1 * rng.normal(size=X.shape)
    return X, 10.0 * latent @ [1.0, -0.5, 0.25] + 0.05 * rng.normal(size=60)


@pytest.mark.parametrize("wrapper", PUBLISHED, ids=lambda item: item.__name__)
def test_signature_defaults(wrapper) -> None:
    parameters = inspect.signature(wrapper).parameters
    assert {name: parameters[name].default for name in PUBLISHED[wrapper]} == PUBLISHED[wrapper]


@pytest.mark.parametrize("wrapper, role", [
    (wrappers.RidgePLSRegression, roles.RidgePLS(ridge_lambda=1.0, **UNSCALED)),
    (wrappers.RobustPLSRegression, roles.RobustPLS(**UNSCALED)),
], ids=["ridge_pls", "robust_pls"])
def test_default_fits_do_not_scale(spectra, wrapper, role) -> None:
    X, y = spectra
    expected = role.fit(X, y).predict(X)
    np.testing.assert_allclose(wrapper().fit(X, y).predict(X).ravel(), expected.ravel(),
                               rtol=0, atol=1e-8)


@pytest.mark.parametrize("columns, half", [(24, 12), (7, 3), (1, 1)])
def test_random_subspaces_take_half_of_the_columns(spectra, columns, half) -> None:
    X, y = spectra[0][:, :columns], spectra[1]
    expected = roles.RandomSubspacePLS(n_components=1, features_per_subspace=half).fit(X, y).predict(X)
    np.testing.assert_array_equal(roles.RandomSubspacePLS(n_components=1).fit(X, y).predict(X), expected)
    wrapper = wrappers.RandomSubspacePLSRegression(n_components=1).fit(X, y)
    np.testing.assert_allclose(wrapper.predict(X).ravel(), expected.ravel(), rtol=0, atol=1e-12)


def test_rep_has_one_default_threshold(spectra) -> None:
    X, y = spectra
    assert roles.REP().vip_threshold == 0.5
    np.testing.assert_array_equal(wrappers.REPSelector().fit(X, y).get_support(),
                                  roles.REP().fit(X, y).get_support())


def test_default_ridge_does_not_scale(spectra) -> None:
    X, y = spectra
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    beta = np.linalg.solve(Xc.T @ Xc + np.eye(24), Xc.T @ yc)
    np.testing.assert_allclose(wrappers.Ridge().fit(X, y).predict(X).ravel(),
                               Xc @ beta + y.mean(), rtol=0, atol=1e-8)


def test_the_mahalanobis_name_computes_the_euclidean_folds(spectra) -> None:
    X, y = spectra
    folds = [[test for _, test in splitters.SPXYFold(4, y_metric=name).split(X, y)]
             for name in ("mahalanobis", "euclidean")]
    for first, second in zip(*folds, strict=True):
        np.testing.assert_array_equal(first, second)


def test_norris_williams_smooths_then_differentiates(spectra) -> None:
    X, _ = spectra
    expected = roles.NorrisWilliams(formulation="smooth_then_difference").fit(X).transform(X)
    np.testing.assert_allclose(NorrisWilliams().fit(X).transform(X), expected, atol=1e-12)
