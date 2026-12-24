# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""PLS variants with more components than the data hold, against least squares in NumPy."""

import numpy as np
import pytest
from n4m import roles

MODELS = {
    "robust": lambda k: roles.RobustPLS(n_components=k),
    "missing": lambda k: roles.MissingAwareNIPALS(n_components=k),
    "glm": lambda k: roles.PLSGLM(n_components=k),
    "cppls": lambda k: roles.CPPLS(n_components=k),
    "group": lambda k: roles.GroupSparsePLS(n_components=k),
}


def low_rank(rank, columns, mean, small=1.0, seed=0):
    """Spectra of exact rank and a target that depends on every factor."""
    rng = np.random.default_rng(seed)
    factors = np.linalg.qr(rng.normal(size=(40, rank)))[0] * small ** np.arange(rank)
    x = factors @ np.linalg.qr(rng.normal(size=(columns, rank)))[0].T
    return mean + x, factors / small ** np.arange(rank) @ rng.uniform(1, 2, rank), rng


def fit(name, components, x, y):
    groups = {"feature_groups": np.arange(x.shape[1]) // 5} if name == "group" else {}
    return MODELS[name](components).fit(x, y, **groups)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(("rank", "mean"), [(1, 0.5), (2, 0.5), (2, 50.0), (3, 0.0)])
def test_components_beyond_the_rank_change_nothing(name, rank, mean):
    """Release 1.10 took components from rounding errors: errors up to 1e8 target ranges."""
    x, y, rng = low_rank(rank, 60, mean)
    y = y + 0.05 * rng.normal(size=y.size)
    model = fit(name, 6, x, y)
    if name == "robust":  # no closed form; centring at the medians adds one to the rank
        expected = fit(name, rank + 1, x, y).predict(x)
    else:
        u = np.linalg.svd(x - x.mean(0), full_matrices=False)[0][:, :rank]
        expected = y.mean() + u @ (u.T @ (y - y.mean()))
    np.testing.assert_allclose(np.ravel(model.predict(x)), np.ravel(expected), atol=1e-8)


@pytest.mark.parametrize("name", ["missing", "glm", "cppls"])
def test_a_very_small_true_component_is_kept(name):
    x, y, _ = low_rank(2, 60, 0.0, small=1e-7)
    np.testing.assert_allclose(np.ravel(fit(name, 2, x, y).predict(x)), y, atol=1e-6)


@pytest.mark.parametrize("name", ["glm", "group"])
def test_constant_wavelengths_change_nothing(name):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(40, 10))
    y = x[:, 0] - x[:, 7] + 0.1 * rng.normal(size=40)
    wide = np.hstack((x, np.full((40, 5), 0.1)))
    expected = fit(name, 4, x, y).predict(x)
    np.testing.assert_allclose(fit(name, 4, wide, y).predict(wide), expected, atol=1e-10)


def test_canonical_group_pls_stops_when_the_targets_are_used_up():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(40, 10)), rng.normal(size=(40, 2))
    predictions = [
        roles.GroupSparsePLS(n_components=k, mode="canonical")
        .fit(x, y, feature_groups=np.arange(10) // 5)
        .predict(x)
        for k in (2, 5)
    ]
    np.testing.assert_allclose(*predictions, atol=1e-12)


@pytest.mark.parametrize("unit", [1e-6, 1e-3, 1e4])
def test_cppls_does_not_depend_on_the_unit(unit):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 12))
    y = x[:, :3].sum(axis=1) + rng.normal(size=40)
    expected = roles.CPPLS(n_components=3).fit(x, y).predict(x)
    got = roles.CPPLS(n_components=3).fit(unit * x, unit * y).predict(unit * x) / unit
    np.testing.assert_allclose(got, expected, rtol=1e-10)
