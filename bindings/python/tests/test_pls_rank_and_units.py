# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""PLS variants with more components than the data hold, against least squares in NumPy."""

import numpy as np
import pytest
from n4m import roles
from scipy.optimize import root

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
    if name == "robust":  # no closed form
        expected = fit(name, rank, x, y).predict(x)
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


@pytest.mark.parametrize("name", ["RidgePLS", "WeightedPLS", "RobustPLS"])
def test_a_nearly_constant_wavelength_has_no_weight(name):
    """Scaling divided it by its rounding, so new rows moved the prediction by up to 1e8."""
    rng = np.random.default_rng(8)
    x = rng.normal(size=(48, 10))
    x[:, 5] = 123.456
    x[::2, 5] = np.nextafter(123.456, np.inf)
    y = 3 * x[:, 0] - 2 * x[:, 3] + 0.05 * rng.normal(size=48)
    model = getattr(roles, name)(n_components=8, scale_x=True).fit(x, y)
    moved = x.copy()
    moved[:, 5] += 0.05
    np.testing.assert_allclose(model.predict(moved), model.predict(x), atol=1e-6)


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


def column_median(x):
    return np.median(x, axis=0)


def l1_median(x):
    """The point where the unit vectors to the rows add up to zero, by SciPy."""
    if x.shape[1] == 1:
        return np.median(x, axis=0)

    def equations(m):
        d = m - x
        r = np.linalg.norm(d, axis=1)
        u = d / r[:, None]
        return u.sum(axis=0), np.eye(m.size) * (1 / r).sum() - (u / r[:, None]).T @ u

    m = np.median(x, axis=0)
    for _ in range(30):  # Weiszfeld steps give the start
        w = 1 / np.linalg.norm(x - m, axis=1)
        m = w @ x / w.sum()
    m = root(equations, m, jac=True, tol=1e-14).x
    assert np.linalg.norm(equations(m)[0]) < 1e-9
    return m


def partial_robust_m(x, y, components, tuning, iterations, centre, recycled):
    """Partial robust M-regression, Serneels et al. (2005); `recycled` as R chemometrics."""

    def fair(z):
        return 1 / (1 + np.abs(z / (tuning * np.median(np.abs(z))))) ** 2

    x0, y0 = x - centre(x), y - np.median(y)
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
        middle = centre(scores)
        if recycled:
            middle = np.resize(middle, scores.T.shape).T
        weight = fair(residual - np.median(residual))
        weight = weight * fair(np.linalg.norm(scores - middle, axis=1))
        size = np.linalg.norm(loadings)
        if abs(size - before) / size <= 0.01:
            break
        before = size
    return coefficients, np.median(y - x @ coefficients)


@pytest.mark.parametrize(
    ("choice", "centre", "recycled"),
    [
        ({}, l1_median, False),
        ({"centring": "column_median"}, column_median, False),
        ({"preset": "chemometrics_1_4_4"}, column_median, True),
        ({"preset": "chemometrics_1_4_4_l1m"}, l1_median, True),
    ],
)
@pytest.mark.parametrize("components", [1, 2, 3])
def test_robust_pls_is_the_published_method(choice, centre, recycled, components):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(41, 8)) @ np.diag(np.linspace(2, 0.5, 8))
    y = x[:, 0] - x[:, 3] + 0.2 * rng.normal(size=41)
    y[::9] += 4
    options = {"huber_k": 4.0, "max_irls_iter": 30}
    got = roles.RobustPLS(n_components=components, **choice, **options).fit(x, y)
    b, offset = partial_robust_m(x, y, components, 4.0, 30, centre, recycled)
    np.testing.assert_allclose(np.ravel(got.predict(x)), x @ b + offset, atol=1e-10)


def test_robust_pls_does_not_depend_on_rows_units_or_offsets():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(30, 8))
    y, order = x[:, 0] + 0.3 * rng.normal(size=30), rng.permutation(30)

    def predict(x, y, new):
        return np.ravel(roles.RobustPLS(n_components=3).fit(x, y).predict(new))

    expected = predict(x, y, x)
    np.testing.assert_allclose(predict(x[order], y[order], x), expected, atol=1e-10)
    for unit in (1e-6, 1e5):
        np.testing.assert_allclose(predict(unit * x, y, unit * x), expected, atol=1e-10)
        np.testing.assert_allclose(predict(x, unit * y, x) / unit, expected, atol=1e-10)
    np.testing.assert_allclose(predict(x, y + 100, x) - 100, expected, atol=1e-10)
    np.testing.assert_allclose(predict(x + 100, y, x + 100), expected, atol=1e-10)


@pytest.mark.parametrize("noise", [1.0, 1e-3])
def test_robust_pls_centres_the_spectra_at_the_l1_median(noise):
    """Rows close to a line make the minimum flat: plain Weiszfeld steps stop far from it."""
    rng = np.random.default_rng(6)
    x = np.outer(rng.normal(size=20), rng.normal(size=9)) + noise * rng.normal(size=(20, 9))
    model = roles.RobustPLS(n_components=1, center_y=False).fit(x, x[:, 0])
    np.testing.assert_allclose(model.fit_result_["x_mean"].ravel(), l1_median(x), atol=1e-9)
    # A row that holds the L1 median itself does not stop the iteration.
    x[0] = 2 * x[1:].mean(axis=0) - x[0]
    x = np.vstack((x, l1_median(x)))
    model = roles.RobustPLS(n_components=1, center_y=False).fit(x, x[:, 0])
    np.testing.assert_allclose(model.fit_result_["x_mean"].ravel(), x[-1], atol=1e-9)


def test_robust_pls_resists_an_outlying_row():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 6))
    y = x @ np.arange(1.0, 7.0) + 0.1 * rng.normal(size=40)
    x_bad, y_bad = x.copy(), y.copy()
    x_bad[0], y_bad[0] = 1e4, -1e6

    def moved(role):
        fits = [role(n_components=6).fit(*data).predict(x) for data in ((x, y), (x_bad, y_bad))]
        return np.abs(np.subtract(*fits)).max() / np.ptp(y)

    assert moved(roles.RobustPLS) < 0.1
    assert moved(roles.PLSRegression) > 2


def test_robust_pls_beyond_the_rank_is_close_to_minimum_norm_least_squares():
    x, y, rng = low_rank(3, 60, 0.5)
    # Two equal singular values allow arbitrary rotations of the SVD basis.
    # Drawing in feature space keeps the same standard normal projections
    # onto the three factors and also probes the null space.
    new = 0.5 + rng.normal(size=(5, x.shape[1]))
    coefficients = np.linalg.pinv(x - x.mean(0), rcond=1e-10) @ (y - y.mean())
    expected = y.mean() + (new - x.mean(0)) @ coefficients
    model = roles.RobustPLS(n_components=8).fit(x, y)
    assert model.fit_result_["n_components_used"] == 3
    got = np.ravel(model.predict(new))
    # Median centring and robust weighting allow a small difference from least squares.
    np.testing.assert_allclose(got, expected, rtol=0, atol=0.02)


@pytest.mark.parametrize("components", [4, 6, 8])
def test_pls_glm_fits_spectra_with_bands_that_are_almost_zero(components):
    grid = np.linspace(0, 1, 90)
    for seed in range(8):
        rng = np.random.default_rng(seed)
        bands = np.exp(-(((grid - rng.uniform(0, 1, 6)[:, None]) / 0.05) ** 2))  # down to 1e-170
        amounts = rng.uniform(size=(80, 6))
        x, y = amounts @ bands, amounts @ rng.normal(size=6)
        new = np.ravel(roles.PLSGLM(n_components=components).fit(x[:60], y[:60]).predict(x[60:]))
        # Six bands without noise: six components are exact.
        assert np.abs(new - y[60:]).max() < (0.6 if components < 6 else 1e-9) * np.ptp(y)


BLOCKS = {"blocks": [30, 30]}
COUNTED = {
    "PLSRegression": {},
    "SimplePLS": {},
    "PCR": {},
    "CPPLS": {},
    "ExponentialPLS": {},
    "RecursivePLS": {"window_size": 30},
    "RidgePLS": {"ridge_lambda": 0.0},
    "WeightedPLS": {},
    "RobustPLS": {},
    "ContinuumRegression": {},
    "SparseSIMPLS": {},
    "FusedSparsePLS": {},
    "GroupSparsePLS": {},
    "KernelPLS": {"kernel": "linear"},
    "KernelRosipalTrejo": {"kernel": "linear"},
    "GPRPLS": {},
    "KoopmanPLS": {},
    "MissingAwareNIPALS": {},
    "PLSGLM": {},
    "MBPLS": {},
    "MBPLSStandardizedSIMPLS": {},
    "ROSA": {},
    "PLSDA": {},
    "PLSLDA": {},
    "PLSQDA": {},
    "PLSLogistic": {},
}
INPUTS = {
    "GroupSparsePLS": {"feature_groups": np.arange(60) // 5},
    "MBPLS": BLOCKS,
    "MBPLSStandardizedSIMPLS": BLOCKS,
    "ROSA": BLOCKS,
}


@pytest.mark.parametrize("name", COUNTED)
def test_the_fit_gives_the_number_of_components_that_it_used(name):
    """Six components asked: spectra of rank 3 hold three of them, noisy spectra all six."""
    x, y, rng = low_rank(3, 60, 0.5, small=0.4)
    y = y + 0.05 * rng.normal(size=y.size)
    if name.startswith("PLS") and name not in ("PLSRegression", "PLSGLM"):
        y = (y > np.median(y)).astype(int)
    noisy = x + 0.05 * rng.normal(size=x.shape)
    for spectra, used in ((x, 3), (noisy, 6)):
        model = getattr(roles, name)(n_components=6, **COUNTED[name])
        model.fit(spectra, y, **INPUTS.get(name, {}))
        assert model.fit_result_["n_components_used"] == used


def test_the_blocks_give_their_number_of_components():
    x, y, rng = low_rank(2, 60, 0.5, small=0.4)
    both = np.hstack((x, rng.normal(size=(40, 10))))
    model = roles.SOPLS(n_components_per_block=[4, 3]).fit(both, y, blocks=[60, 10])
    # The target depends on the two factors of the first block only.
    np.testing.assert_array_equal(model.fit_result_["n_components_used"], [2, 0])
    tensor = np.einsum("ir,jr,kr->ijk", *(rng.normal(size=(m, 2)) for m in (30, 5, 4)))
    model = roles.NPLS(n_components=4, mode_j=5, mode_k=4).fit(tensor.reshape(30, -1), tensor[:, 0, 0])
    assert model.fit_result_["n_components_used"] == np.count_nonzero(
        np.any(model.fit_result_["w_j"] != 0, axis=0))
    on_pls = roles.OnPLS(n_joint=3, n_unique_per_block=[1, 1]).fit(np.hstack((x, 2 * x)), blocks=[60, 60])
    assert on_pls.fit_result_["n_joint_used"] == 2
    np.testing.assert_array_equal(on_pls.fit_result_["n_unique_used"], [0, 0])
