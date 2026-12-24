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


MULTIBLOCK = {
    "rosa": lambda k: roles.ROSA(n_components=k),
    "rosa_pls2": lambda k: roles.ROSA(n_components=k, weight_rule="pls2"),
    "so_pls": lambda k: roles.SOPLS(n_components_per_block=[k, 2, 2]),
}


@pytest.mark.parametrize("name", MULTIBLOCK)
@pytest.mark.parametrize(("fx", "fy"), [(1e-6, 1.0), (1e7, 1.0), (1.0, 1e-6)])
def test_multiblock_pls_does_not_depend_on_the_unit(name, fx, fy):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 12))
    y = x[:, [0, 5, 9]] @ rng.normal(size=(3, 2)) + 0.1 * rng.normal(size=(40, 2))
    blocks = {"blocks": np.array([4, 4, 4])}
    expected = MULTIBLOCK[name](4).fit(x, y, **blocks).predict(x)
    got = MULTIBLOCK[name](4).fit(fx * x, fy * y, **blocks).predict(fx * x) / fy
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("name", ["rosa", "so_pls"])
def test_multiblock_pls_keeps_a_small_true_component(name):
    u, loadings, _ = factors(2, small=1e-8)
    y = u @ [1.0, 2.0]
    model = {
        "rosa": roles.ROSA(n_components=2),
        "so_pls": roles.SOPLS(n_components_per_block=[2]),
    }
    x = u @ loadings.T
    got = model[name].fit(x, y, blocks=np.array([60])).predict(x)
    np.testing.assert_allclose(np.ravel(got), y, atol=1e-5)


@pytest.mark.parametrize("unit", [1e-6, 1e-3, 1e3])
def test_on_pls_does_not_depend_on_the_unit(unit):
    rng = np.random.default_rng(3)
    joint, unique = rng.normal(size=(40, 1)), rng.normal(size=(40, 3))
    x = np.hstack(
        [
            joint @ rng.normal(size=(1, 8)) + unique[:, [b]] @ rng.normal(size=(1, 8))
            for b in range(3)
        ]
    )
    x += 0.05 * rng.normal(size=x.shape)

    def scores(data):
        model = roles.OnPLS(n_joint=1, n_unique_per_block=[1, 1, 1])
        return model.fit(data, blocks=np.array([8, 8, 8])).transform(data)

    np.testing.assert_allclose(scores(unit * x) / unit, scores(x), atol=1e-5)


OTHERS = {
    "n_pls": lambda: roles.NPLS(n_components=6, mode_j=6, mode_k=2),
    "lw_pls": lambda: roles.LWPLS(n_components=6, n_neighbors=12),
    "operator_stack": lambda: roles.AOMOperatorPLSStack(
        components=[6], alphas=[1.0], cv=3
    ),
}


@pytest.mark.parametrize("name", OTHERS)
@pytest.mark.parametrize("unit", [1e-6, 1e-4, 1e4])
def test_other_pls_variants_do_not_depend_on_the_unit(name, unit):
    rng = np.random.default_rng(4)
    x = 0.5 + np.cumsum(rng.normal(size=(40, 12)), axis=1) * 0.1
    y = x[:, 2] - x[:, 8] + 0.05 * rng.normal(size=40)
    expected = OTHERS[name]().fit(x, y).predict(x)
    got = OTHERS[name]().fit(unit * x, y).predict(unit * x)
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mean", [0.0, 50.0])
def test_lw_pls_stops_at_the_rank_and_keeps_a_small_true_component(mean):
    u, loadings, _ = factors(2, small=1e-7)
    x, y = mean + u @ loadings.T, u @ [1.0, 2.0]
    got = roles.LWPLS(n_components=8, n_neighbors=12).fit(x, y).predict(x)
    np.testing.assert_allclose(np.ravel(got), y, atol=1e-5)


SOLVERS = ("nipals", "simpls", "orthogonal_scores", "kernel_algorithm", "wide_kernel")
SOLVERS += ("svd", "power", "randomized_svd")
ENGINE = {
    s: lambda s=s: roles.PLSRegression(
        n_components=8, solver=s, scale_x=False, scale_y=False
    )
    for s in SOLVERS
}
ENGINE["pcr"] = lambda: roles.PCR(n_components=8, scale_x=False)


@pytest.mark.parametrize("name", ENGINE)
@pytest.mark.parametrize("mean", [50.0, 5000.0])
def test_pls_and_pcr_stop_at_the_rank_of_spectra_far_from_zero(name, mean):
    u, loadings, rng = factors(2)
    x = mean + u @ loadings.T
    y = u @ [1.0, 2.0] + 0.05 * rng.normal(size=40)
    new = x + 0.02 * rng.normal(size=x.shape)
    weights = np.linalg.pinv(x - x.mean(axis=0), rcond=1e-6) @ (y - y.mean())
    got = ENGINE[name]().fit(x, y).predict(new)
    expected = (new - x.mean(axis=0)) @ weights + y.mean()
    np.testing.assert_allclose(np.ravel(got), expected, atol=1e-6)


@pytest.mark.parametrize("name", ENGINE)
def test_pls_and_pcr_keep_a_small_true_component(name):
    u, loadings, _ = factors(2, small=1e-7)
    x, y = 50 + u @ loadings.T, u @ [1.0, 2.0]
    got = ENGINE[name]().fit(x, y).predict(x)
    np.testing.assert_allclose(np.ravel(got), y, atol=1e-5)


def test_pls_does_not_scale_a_column_that_is_constant_up_to_rounding():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(30, 6))
    y = x[:, 0] - x[:, 1]
    x[:, 5] = 1000.0
    x[3, 5] = np.nextafter(1000.0, 2000.0)
    model = roles.PLSRegression(n_components=3, scale_x=True).fit(x, y)
    moved = x.copy()
    moved[:, 5] += 0.01
    assert np.abs(model.predict(moved) - model.predict(x)).max() < 1.0
