# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""RidgePLS on spectra with more wavelengths than rows, against NumPy."""

import numpy as np
import pytest
from n4m import roles


def krylov_pls(x, y, penalty, components):
    """PLS of one target: least squares in the Krylov space of (X'X + penalty I, X'y)."""
    normal, target = x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y
    basis = [target / np.linalg.norm(target)]
    for _ in range(components - 1):
        new = normal @ basis[-1]
        for _ in range(2):
            new = new - np.array(basis).T @ (np.array(basis) @ new)
        basis.append(new / np.linalg.norm(new))
    q = np.array(basis).T
    return q @ np.linalg.solve(q.T @ normal @ q, q.T @ target)


@pytest.mark.parametrize("shape", [(20, 60), (12, 13), (40, 9)])
@pytest.mark.parametrize("components", [1, 2, 4])
def test_one_target_is_the_penalised_pls(shape, components):
    rng = np.random.default_rng(3)
    x = rng.normal(size=shape) @ np.diag(np.linspace(2.0, 0.2, shape[1]))
    y = x[:, :3].sum(axis=1) + rng.normal(size=shape[0])
    fit = roles.RidgePLS(n_components=components, ridge_lambda=0.7, scale_x=False, scale_y=False).fit(x, y)
    centred = x - x.mean(axis=0)
    expected = y.mean() + centred @ krylov_pls(centred, y - y.mean(), 0.7, components)
    np.testing.assert_allclose(np.ravel(fit.predict(x)), expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("penalty", [1e-6, 1.0, 1e4])
def test_more_components_than_the_rank_give_the_ridge_solution(targets, penalty):
    """Release 1.10 took components from rounding errors here: predictions of 1e5 for a target near 1."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(15, 3)) @ rng.normal(size=(3, 80))
    y = x[:, :targets] + 0.1 * rng.normal(size=(15, targets))
    fit = roles.RidgePLS(n_components=8, ridge_lambda=penalty, scale_x=False, scale_y=False).fit(x, y)
    centred = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(centred, full_matrices=False)
    shrink = (s[:3] ** 2 / (s[:3] ** 2 + penalty))[:, None]
    expected = y.mean(axis=0) + u[:, :3] @ (shrink * (u[:, :3].T @ (y - y.mean(axis=0))))
    np.testing.assert_allclose(np.reshape(fit.predict(x), expected.shape), expected, rtol=0, atol=1e-12)
