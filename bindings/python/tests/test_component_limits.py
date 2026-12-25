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


@pytest.mark.parametrize("name", KERNEL)
@pytest.mark.parametrize("columns", [slice(None), 0])
def test_kernel_pls_keeps_its_components_when_the_mean_is_large(name, columns):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(50, 12))
    y = x[:, 0] + x[:, 5] + 0.1 * rng.normal(size=50)
    mean = np.zeros(12)
    mean[columns] = 1e8
    fit = KERNEL[name](3).fit(x[:30] + mean, y[:30])
    got = fit.predict(x[30:] + mean)
    np.testing.assert_allclose(got, KERNEL[name](3).fit(x[:30], y[:30]).predict(x[30:]), atol=1e-6)
    restored = type(fit).from_n4me(fit.to_n4me(allow_training_rows=True))
    np.testing.assert_array_equal(restored.predict(x[30:] + mean), got)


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


# SO-PLS keeps a component above 5e-8 of its block: a weaker one spoils the next blocks.
@pytest.mark.parametrize(("name", "small"), [("rosa", 1e-8), ("so_pls", 1e-7)])
def test_multiblock_pls_keeps_a_small_true_component(name, small):
    u, loadings, _ = factors(2, small=small)
    y = u @ [1.0, 2.0]
    model = {
        "rosa": roles.ROSA(n_components=2),
        "so_pls": roles.SOPLS(n_components_per_block=[2]),
    }
    x = u @ loadings.T
    got = model[name].fit(x, y, blocks=np.array([60])).predict(x)
    np.testing.assert_allclose(np.ravel(got), y, atol=1e-5)


@pytest.mark.parametrize(("fx", "fy"), [(1.0, 1.0), (1e4, 1e4), (1e3, 1e-3)])
@pytest.mark.parametrize(("name", "seed", "offset"), [("rosa", 125, 5.0), ("so_pls", 118, 5.0)])
def test_multiblock_pls_adds_no_component_of_rounding_errors(name, seed, offset, fx, fy):
    # Spectra of rank 4 without noise, and more components: what rounding leaves of a score must
    # not become a component, and the error of a weak one must not reach the next blocks.
    rng = np.random.default_rng(seed)
    centres, widths = rng.uniform(0.1, 0.9, 4), rng.uniform(0.03, 0.15, 4)
    bands = np.exp(-0.5 * ((np.linspace(0, 1, 90) - centres[:, None]) / widths[:, None]) ** 2)
    u = rng.uniform(0.2, 1.0, (65, 4))
    rng.standard_normal((65, 90))  # the draws of a noise that is left out
    x = fx * (offset + u @ bands)
    y = fy * (u @ rng.standard_normal(4) + 0.02 * rng.standard_normal(65))
    centred = u[:40] - u[:40].mean(axis=0)
    slope = np.linalg.lstsq(centred, y[:40] - y[:40].mean(), rcond=None)[0]
    expected = y[:40].mean() + (u[40:] - u[:40].mean(axis=0)) @ slope
    model = roles.ROSA(n_components=8) if name == "rosa" else roles.SOPLS(n_components_per_block=[4, 4, 4])
    model.fit(x[:40], y[:40], blocks=np.array([30, 30, 30]))
    np.testing.assert_allclose(np.ravel(model.predict(x[40:])), expected, atol=1e-6 * np.ptp(expected))


@pytest.mark.parametrize("name", ["rosa", "so_pls"])
@pytest.mark.parametrize("flat", ["zero", "constant", "constant up to rounding"])
def test_multiblock_pls_ignores_a_block_without_signal(name, flat):
    rng = np.random.default_rng(0)
    first, last = rng.normal(size=(40, 3)), rng.normal(size=(40, 2))
    y = first[:, 0] + last[:, 1] + 0.3 * rng.normal(size=40)
    block = np.full((40, 4), {"zero": 0.0}.get(flat, 0.1))
    if flat == "constant up to rounding":
        block[rng.random((40, 4)) < 0.5] = np.nextafter(0.1, 1)
    with_block, without = np.hstack([first, block, last]), np.hstack([first, last])
    if name == "rosa":
        model, expected = roles.ROSA(n_components=7), roles.ROSA(n_components=5)
    else:
        model = roles.SOPLS(n_components_per_block=[2, 2, 2])
        expected = roles.SOPLS(n_components_per_block=[2, 2])
    model.fit(with_block[:30], y[:30], blocks=np.array([3, 4, 2]))
    expected.fit(without[:30], y[:30], blocks=np.array([3, 2]))
    with_block[30:, 3:7] += 1e-9  # a model that uses the block amplifies this
    np.testing.assert_allclose(model.predict(with_block[30:]), expected.predict(without[30:]), atol=1e-12)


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


def test_lw_pls_keeps_the_weights_of_a_far_query():
    """Expected values: R lwpls 0.3.0, two components, localization 1, no scaling."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 6))
    y = x[:, 0] ** 2 + x[:, 1]
    query = rng.normal(size=(6, 6)) + np.array([0, 0, 40, 40, 200, 200])[:, None]
    expected = [0.527943918585527, 1.693564974010654, 50.513308604663166,
                50.707097300272721, 254.554420982236252, 254.004626740788751]
    got = roles.LWPLS(n_components=2, n_neighbors=10).fit(x, y).predict(query)
    np.testing.assert_allclose(got, expected, rtol=1e-10)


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
