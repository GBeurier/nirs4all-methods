"""Results must not depend on the unit or the rank of the data; expected values come from NumPy or scikit-learn."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


def _spectra(rows, columns, seed=0, rank=3, noise=0.02, mean=0.5):
    rng = np.random.default_rng(seed)
    shapes = np.cumsum(rng.normal(size=(rank, columns)), axis=1) * 0.1
    x = np.abs(rng.normal(size=(rows, rank))) @ shapes
    return mean + x + noise * rng.normal(size=x.shape), rng


def _minimum_norm(source, target, new):
    centre, offset = source.mean(0), target.mean(0)
    # Singular values at the rounding of the spectra are zero.
    size = np.linalg.norm(source - centre, 2)
    cut = max(source.shape) * np.finfo(float).eps * np.linalg.norm(source) / size
    inverse = np.linalg.pinv(source - centre, rcond=cut)
    return offset + (new - centre) @ (inverse @ (target - offset))


@pytest.mark.parametrize("mean", [0.5, 50.0])
def test_robust_direct_standardization_with_few_transfer_rows(mean):
    x, rng = _spectra(30, 60, mean=mean)
    target, new = 1.1 * x + 0.1, x + 0.005 * rng.normal(size=x.shape)
    got = roles.RobustDirectStandardization().fit(x, X_target=target).transform(new)
    np.testing.assert_allclose(got, _minimum_norm(x, target, new), rtol=1e-9)


def test_robust_direct_standardization_still_drops_a_wrong_pair():
    x, _ = _spectra(60, 12)
    target = 1.1 * x + 0.1
    target[7] += np.linspace(0.5, 1.0, 12)
    got = roles.RobustDirectStandardization().fit(x, X_target=target).transform(x)
    np.testing.assert_allclose(got, 1.1 * x + 0.1, atol=1e-10)


@pytest.mark.parametrize(
    ("rows", "rank", "noise", "mean"),
    [(4, 3, 0.02, 0.5), (4, 3, 0.02, 50.0), (30, 2, 0.0, 0.5)],
)
def test_piecewise_direct_standardization_without_full_rank(rows, rank, noise, mean):
    x, rng = _spectra(rows, 30, rank=rank, noise=noise, mean=mean)
    target, new = 1.1 * x + 0.1, x + 0.005 * rng.normal(size=x.shape)
    got = roles.PiecewiseDirectStandardization().fit(x, X_target=target).transform(new)
    for j in range(30):
        window = slice(max(0, j - 2), j + 3)
        expected = _minimum_norm(x[:, window], target[:, [j]], new[:, window])
        np.testing.assert_allclose(got[:, [j]], expected, rtol=1e-9)


def _nearly_constant(value):
    x, rng = _spectra(48, 10, noise=0.05)
    x[:, 5] = value
    x[::3, 5] = np.nextafter(value, np.inf)
    return x, 3 * x[:, 0] - 2 * x[:, 3] + 0.05 * rng.normal(size=48)


def test_standard_scale_follows_scikit_learn_on_a_nearly_constant_column():
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    x, _ = _nearly_constant(123.456)
    new = x + 0.05
    expected = preprocessing.StandardScaler().fit(x).transform(new)
    np.testing.assert_allclose(
        roles.StandardScale().fit(x).transform(new), expected, rtol=1e-10
    )


@pytest.mark.parametrize("value", [0.1, 123.456])
@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("Ridge", {}),
        ("MBPLSStandardizedSIMPLS", {}),
        ("AOMChainSweep", {"heads": "pls", "pls_components": [8], "scale_y": False}),
    ],
)
def test_a_nearly_constant_wavelength_has_no_weight(name, options, value):
    x, y = _nearly_constant(value)
    inputs = {"blocks": np.array([5, 5])} if name.startswith("MB") else {}
    if name == "AOMChainSweep":
        options = {
            "op_kinds": [0],
            "param_offsets": [0, 0],
            "chain_offsets": [0, 1],
            **options,
        }
    model = getattr(roles, name)(**options).fit(x, y, **inputs)
    moved = x.copy()
    moved[:, 5] += 0.05
    np.testing.assert_allclose(model.predict(moved), model.predict(x), atol=1e-6)


def test_blender_adds_a_constant_of_the_target_to_the_predictions():
    x, y = _nearly_constant(1.0)
    x = np.delete(x, 5, axis=1)
    first = roles.AOMRidgeBlender().fit(x, y).predict(x)
    second = roles.AOMRidgeBlender().fit(x, y + 100).predict(x)
    np.testing.assert_allclose(second - 100, first, atol=1e-9)


def test_genetic_selection_ignores_the_unit_of_the_target():
    x, rng = _spectra(48, 24, noise=0.05)
    y = 10 + 3 * x[:, 4] - 2 * x[:, 15] + 0.05 * rng.normal(size=48)
    options = {"binary_population_size": 20, "generations": 4}

    def fit(target, **more):
        return roles.GA(**options, **more).fit(x, target)

    percent = fit(y, procedure="elitist_binary")
    grams = fit(1000 * y, procedure="elitist_binary")
    assert list(percent.selected_indices_) == list(grams.selected_indices_)

    for more, expected in (
        ({"procedure": "elitist_binary"}, np.inf),
        ({"preset": "plsvarsel"}, 100.0),
    ):
        result = fit(y, zero_to_one_ratio=20, **more).fit_result_
        # The first generation, before the preset keeps a parent's fitness.
        sizes = result["population_by_generation"][:20].sum(1)
        fitness = result["fitness_by_generation"][0]
        assert (sizes == 1).any()
        assert (fitness[sizes == 1] == expected).all()
        assert (fitness[sizes > 1] != expected).all()


STEPWISE = [
    (roles.IntervalSelect, {"search": "forward_stepwise", "interval_width": 4}),
    (roles.BiPLS, {"procedure": "simpls_stepwise", "n_intervals": 6}),
]


@pytest.mark.parametrize(("role", "options"), [(roles.IPW, {}), *STEPWISE])
def test_selection_for_one_target_refuses_several(role, options):
    x, _ = _spectra(40, 24)
    with pytest.raises(N4MError, match="select for each target"):
        role(**options).fit(x, x[:, [3, 12]])


@pytest.mark.parametrize(("role", "options"), STEPWISE)
def test_stepwise_r2_judges_all_targets(role, options):
    x, _ = _spectra(40, 24)
    y = x[:, [3, 12]]
    fit = [
        role(scoring="r2", **options).fit(x, target).selected_indices_
        for target in (y, y[:, ::-1])
    ]
    np.testing.assert_array_equal(*fit)


@pytest.mark.parametrize("spectra, targets", [(1e-3, (1.0, 1.0)), (1.0, (1000.0, 1.0)), (20.0, (0.01, 300.0))])
def test_mir_pls_does_not_depend_on_units(spectra, targets):
    rng = np.random.default_rng(3)
    y = rng.normal(size=(40, 2))
    x = 0.3 * y @ rng.normal(size=(2, 25)) + 0.02 * rng.normal(size=(40, 25))
    new = x[:7] + 0.01
    expected = roles.MIRPLS(n_components=2).fit(x, y).predict(new) * targets
    model = roles.MIRPLS(n_components=2).fit(spectra * x, y * targets)
    np.testing.assert_allclose(model.predict(spectra * new) / targets, expected / targets, rtol=0, atol=1e-10)
    # Without noise the inverse gives the targets back.
    clean = spectra * (y @ rng.normal(size=(2, 25)))
    fitted = roles.MIRPLS(n_components=2).fit(clean, y * targets).predict(clean)
    np.testing.assert_allclose(fitted / targets, y, rtol=0, atol=1e-10)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1000.0])
@pytest.mark.parametrize("fractions", [False, True])
def test_mir_pls_with_a_rank_below_the_targets_is_the_pseudoinverse(scale, fractions):
    # The rank is 2: two components, or three components on fractions that sum to 100.
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(40, 3))
    x = scale * (0.5 + 0.03 * scores @ rng.normal(size=(3, 20)) + 0.002 * rng.normal(size=(40, 20)))
    y = scores @ np.array([[1, 0.2, 0.1], [0.1, 1, 0.1], [0.1, 0.1, 0.2]]) + 5
    if fractions:
        y = 100 * np.exp(y) / np.exp(y).sum(axis=1, keepdims=True)
    # SIMPLS (de Jong, 1993) from the targets to the spectra, with two components.
    centred, spectra = y - y.mean(0), x - x.mean(0)
    cross, basis, reverse = centred.T @ spectra, [], np.zeros((3, 20))
    for _ in range(2):
        weight = np.linalg.svd(cross)[0][:, 0]
        weight /= np.linalg.norm(centred @ weight)
        score = centred @ weight
        loading = centred.T @ score
        for v in basis:
            loading = loading - v * (v @ loading)
        basis.append(loading / np.linalg.norm(loading))
        cross = cross - np.outer(basis[-1], basis[-1] @ cross)
        reverse += np.outer(weight, score @ spectra)
    expected = y.mean(0) + spectra @ np.linalg.pinv(reverse, rcond=1e-9)
    fitted = roles.MIRPLS(n_components=3 if fractions else 2).fit(x, y).predict(x)
    np.testing.assert_allclose(fitted, expected, rtol=0, atol=1e-8)
