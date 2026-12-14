# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Constrained Stone–Brooks root on reflectance bands with a failing Newton path."""

import numpy as np


def test_continuum_requires_a_root_after_newton_exhaustion():
    from n4m import roles

    from benchmarks.cross_binding.model_references.partial_outputs import reflectance

    x, y, _ = reflectance(40, 120)
    x = x[:, np.linspace(0, 119, 60, dtype=int)]
    model = roles.ContinuumRegression(n_components=3, alpha=0.9, preset="jico_0_1")
    directions = model.fit(x, y).fit_result_["directions"]

    # Test the stationary equations in feature space, independently of
    # the compact SVD and the scalar root solver used in the fit.
    x = x - x.mean(axis=0)
    scores = x @ directions
    np.testing.assert_allclose(scores[:, :2].T @ scores[:, 2], 0, atol=1e-12)
    z = directions[:, 2]
    rho = scores[:, 2] @ scores[:, 2]
    basis = np.column_stack((x.T @ (y - y.mean()), x.T @ scores[:, :2]))
    rhs = 8 * (x.T @ scores[:, 2]) - 9 * rho * z
    multipliers = np.linalg.lstsq(basis, rhs, rcond=None)[0]
    np.testing.assert_allclose(rhs, basis @ multipliers, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(rho, 0.004612784066640179, atol=1e-12, rtol=1e-10)
