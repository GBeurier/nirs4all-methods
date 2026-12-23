# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Improved asymmetric least squares against pybaselines and its own equations."""

import numpy as np
import pytest
from n4m import roles


def spectra():
    axis = np.linspace(950, 2450, 128)
    noise = np.random.default_rng(42).normal(size=(20, 128))
    return 0.4 + 0.2 * np.sin(axis / 100) + 0.04 * noise


def dense_iasls(row, lam, p, lam_1, max_iter, tol):
    """He et al. 2014: minimise |W(y - z)|^2 + lam_1 |D1(y - z)|^2 + lam |D2 z|^2.

    Solved as one least squares problem, which keeps the squared conditioning
    of the normal equations out of the reference.
    """
    n = len(row)
    first, second = np.diff(np.eye(n), axis=0), np.diff(np.eye(n), n=2, axis=0)
    axis = np.linspace(-1, 1, n)
    baseline = np.polynomial.polynomial.polyval(
        axis, np.polynomial.polynomial.polyfit(axis, row, 2)
    )
    weights = np.where(row > baseline, p, 1 - p)
    for _ in range(max_iter + 1):
        fidelity = np.vstack([np.diag(weights), np.sqrt(lam_1) * first])
        system = np.vstack([fidelity, np.sqrt(lam) * second])
        target = np.r_[fidelity @ row, np.zeros(n - 2)]
        baseline = np.linalg.lstsq(system, target, rcond=None)[0]
        updated = np.where(row > baseline, p, 1 - p)
        if np.linalg.norm(updated - weights) / np.linalg.norm(weights) < tol:
            break
        weights = updated
    return row - baseline


# Rounding in the normal equations grows with lam. At lam 1e6 an 80-bit solution
# lies 1.7e-7 from Methods, 1.4e-7 from pybaselines and 1.2e-10 from dense_iasls.
PROFILES = [
    ({"lam": 1e6, "p": 0.01, "lam_1": 1e-4}, 1e-7, 5e-7),
    ({"lam": 5e3, "p": 0.02, "lam_1": 1e-3}, 1e-9, 1e-9),
    ({"lam": 1e2, "p": 0.05, "lam_1": 1e-4}, 1e-11, 1e-11),
]
STOP = {"max_iter": 50, "tol": 1e-3}


@pytest.mark.parametrize("settings,atol,_equations", PROFILES)
def test_iasls_matches_pybaselines(settings, atol, _equations):
    fitter = pytest.importorskip("pybaselines").Baseline()
    x = spectra()
    expected = np.stack([row - fitter.iasls(row, **settings, **STOP)[0] for row in x])
    actual = roles.IAsLS(**settings, **STOP).fit_transform(x)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


@pytest.mark.parametrize("settings,_package,atol", PROFILES)
def test_iasls_solves_the_published_problem(settings, _package, atol):
    x = spectra()
    expected = np.stack([dense_iasls(row, **settings, **STOP) for row in x])
    actual = roles.IAsLS(**settings, **STOP).fit_transform(x)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)


def test_iasls_defaults_are_the_first_profile():
    x = spectra()
    explicit = roles.IAsLS(lam=1e6, p=0.01, lam_1=1e-4, max_iter=50, tol=1e-3, diff_order=2, polyorder=2)
    np.testing.assert_array_equal(roles.IAsLS().fit_transform(x), explicit.fit_transform(x))


def test_iasls_removes_a_straight_line_exactly():
    """Both penalties leave a line untouched, so adding one changes nothing."""
    x = spectra()
    line = 3 - 0.02 * np.arange(x.shape[1])
    model = roles.IAsLS(lam=1e2, p=0.05)
    np.testing.assert_allclose(
        model.fit_transform(x + line), model.fit_transform(x), atol=1e-9, rtol=0
    )
    np.testing.assert_allclose(model.fit_transform(line[None]), 0, atol=1e-9)
