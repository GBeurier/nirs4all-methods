# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The limit where a method stops taking components follows the size of the data."""

import numpy as np
import pytest
from n4m import roles


def factors(rank, columns=60, rows=40, small=1.0, seed=0):
    """Orthonormal centred scores and loadings; the last component has the size `small`."""
    rng = np.random.default_rng(seed)
    scores = np.linalg.qr(np.c_[np.ones(rows), rng.normal(size=(rows, rank))])[0][:, 1:]
    loadings = np.linalg.qr(rng.normal(size=(columns, rank)))[0]
    return scores, loadings * np.r_[np.ones(rank - 1), small], rng


KERNEL = {
    "simpls": lambda k: roles.KernelPLS(n_components=k, kernel="linear"),
    "bilateral": lambda k: roles.KernelRosipalTrejo(n_components=k, kernel="linear"),
}


@pytest.mark.parametrize("name", KERNEL)
@pytest.mark.parametrize("targets", [1, 2])
@pytest.mark.parametrize("mean", [0.0, 1.0, 50.0])
def test_kernel_pls_stops_at_the_rank(name, targets, mean):
    u, loadings, rng = factors(2)
    x = mean + u @ loadings.T
    y = 3 + u @ rng.normal(size=(2, targets)) + 0.05 * rng.normal(size=(40, targets))
    expected = y.mean(0) + u @ (u.T @ y)
    got = KERNEL[name](8).fit(x, y).predict(x)
    np.testing.assert_allclose(got.reshape(40, -1), expected, atol=1e-8)


@pytest.mark.parametrize("name", KERNEL)
@pytest.mark.parametrize("unit", [1e-6, 1e-3, 1e4])
def test_kernel_pls_does_not_depend_on_the_unit(name, unit):
    rng = np.random.default_rng(1)
    x = 0.5 + rng.normal(size=(40, 12)) * np.linspace(0.05, 0.3, 12)
    y = x[:, :3].sum(axis=1) + 0.1 * rng.normal(size=40)
    expected = KERNEL[name](8).fit(x, y).predict(x)
    np.testing.assert_allclose(
        KERNEL[name](8).fit(unit * x, y).predict(unit * x), expected, rtol=1e-8
    )


def test_kernel_pls_keeps_a_small_true_component():
    u, loadings, _ = factors(2, small=1e-6)
    y = u @ [1.0, 2.0]
    x = u @ loadings.T
    np.testing.assert_allclose(
        np.ravel(KERNEL["bilateral"](2).fit(x, y).predict(x)), y, atol=1e-3
    )
