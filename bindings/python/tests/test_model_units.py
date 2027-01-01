# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The unit of the spectra and of the response must not change a model."""

import numpy as np
import pytest

from n4m import roles


def data():
    rng = np.random.default_rng(3)
    at = np.linspace(0, 1, 40)
    parts = rng.random((60, 3))
    bands = np.array([np.exp(-((at - centre) ** 2) / 0.01) for centre in (0.3, 0.5, 0.7)])
    x = parts @ bands + 0.01 * rng.normal(size=(60, 40))
    return x, parts[:, :1] + 0.02 * rng.normal(size=(60, 1))


@pytest.mark.parametrize(
    "name", ["OPLS", "WeightedPLS", "POPPLS", "AOMPLSSuperblock", "AOMChainRidgePLS", "MultibranchRegressor"]
)
@pytest.mark.parametrize(("x_unit", "y_unit"), [(1e-9, 1), (1, 1e-9), (1e-7, 1e-7), (1e7, 1e7)])
def test_predictions_follow_the_units(name, x_unit, y_unit):
    x, y = data()
    cls = getattr(roles, name)
    plain = {} if name not in ("OPLS", "WeightedPLS") else {"scale_x": False, "scale_y": False}
    expected = cls(**plain).fit(x, y).predict(x)
    found = cls(**plain).fit(x * x_unit, y * y_unit).predict(x * x_unit) / y_unit
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-7)


def test_the_blend_is_the_exact_minimum_in_every_unit():
    nnls = pytest.importorskip("scipy.optimize").nnls
    x, y = data()
    for penalty in (0.0, 0.01, 10.0):
        weights = []
        for unit in (1.0, 1e-3, 1e4):
            result = roles.AOMRidgeBlender(regularizer=penalty).fit(x, y * unit).fit_result_
            weights.append(result["weights"].ravel())
            if unit == 1.0:
                oof = result["oof_candidate_predictions"]
        target = y[:, 0]
        k, shrink = oof.shape[1], np.sqrt(penalty * target.var())
        # Least squares on w >= 0, with a heavy row for sum(w) = 1.
        rows = np.vstack((oof - target.mean(), shrink * np.eye(k), np.full((1, k), 1e5)))
        right = np.concatenate((target - target.mean(), np.full(k, shrink / k), [1e5]))
        expected = nnls(rows, right, maxiter=100000)[0]
        np.testing.assert_allclose(weights[0], expected / expected.sum(), rtol=0, atol=1e-6)
        np.testing.assert_allclose(weights[1], weights[0], rtol=0, atol=1e-8)
        np.testing.assert_allclose(weights[2], weights[0], rtol=0, atol=1e-8)
