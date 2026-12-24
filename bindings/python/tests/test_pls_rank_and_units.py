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


def partial_robust_m(x, y, components, tuning, iterations, recycled):
    """Partial robust M-regression, Serneels et al. (2005); `recycled` as R chemometrics."""

    def fair(z):
        return 1 / (1 + np.abs(z / (tuning * np.median(np.abs(z))))) ** 2

    x0, y0 = x - np.median(x, axis=0), y - np.median(y)
    weight, before = fair(np.linalg.norm(x0, axis=1)) * fair(y0), 1e5
    for _ in range(iterations - 1):
        root = np.sqrt(weight)
        e, f = x0 * root[:, None], y0 * root
        basis = np.empty((x.shape[1], 0))
        for _ in range(components):  # Krylov space of (X'X, X'y)
            w = e.T @ (f if basis.shape[1] == 0 else e @ basis[:, -1])
            for _ in range(2):
                w = w - basis @ (basis.T @ w)
            basis = np.column_stack((basis, w / np.linalg.norm(w)))
        t, r = np.linalg.qr(e @ basis)
        t, loadings = t * np.sign(np.diag(r)), t.T @ f * np.sign(np.diag(r))
        # The PLS scores are the QR columns with the signs of c_k > 0.
        t, loadings = t * np.sign(loadings), np.abs(loadings)
        coefficients = basis @ np.linalg.lstsq(e @ basis, f, rcond=None)[0]
        scores = t / root[:, None]
        residual = y0 - scores @ loadings
        median = np.median(scores, axis=0)
        centre = np.resize(median, scores.T.shape).T if recycled else median
        weight = fair(residual - np.median(residual))
        weight = weight * fair(np.linalg.norm(scores - centre, axis=1))
        size = np.linalg.norm(loadings)
        if abs(size - before) / size <= 0.01:
            break
        before = size
    return coefficients, np.median(y - x @ coefficients)


@pytest.mark.parametrize("preset", ["none", "chemometrics_1_4_4"])
@pytest.mark.parametrize("components", [1, 2, 3])
def test_robust_pls_is_the_published_method(preset, components):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(41, 8)) @ np.diag(np.linspace(2, 0.5, 8))
    y = x[:, 0] - x[:, 3] + 0.2 * rng.normal(size=41)
    y[::9] += 4
    options = {"huber_k": 4.0, "max_irls_iter": 30}
    got = roles.RobustPLS(n_components=components, preset=preset, **options).fit(x, y)
    b, offset = partial_robust_m(x, y, components, 4.0, 30, recycled=preset != "none")
    np.testing.assert_allclose(np.ravel(got.predict(x)), x @ b + offset, atol=1e-10)


def test_robust_pls_does_not_depend_on_the_order_of_the_rows():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(30, 8))
    y, order = x[:, 0] + 0.3 * rng.normal(size=30), rng.permutation(30)
    fits = [roles.RobustPLS(n_components=3).fit(x[i], y[i]) for i in (slice(None), order)]
    np.testing.assert_allclose(fits[0].predict(x), fits[1].predict(x), atol=1e-12)
