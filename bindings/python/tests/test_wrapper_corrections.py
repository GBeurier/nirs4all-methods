"""Published wrapper errors, each against a calculation without the package."""

from __future__ import annotations

import base64
import copy
import pickle
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("sklearn")

import pls4all
import pls4all.sklearn as p4a
from n4m import PCG64, roles
from n4m._impl import selection
from n4m._impl.filters import CompositeFilter, HighLeverageFilter
from n4m._impl.resampling import RangeDiscretizer, Resampler
from n4m._impl.splitters import SPXYFoldSplitter
from n4m.augmentation.noise import GaussianAdditiveNoise
from n4m.compose import NativePreprocessingPipeline, PreprocessingOperatorSpec
from n4m.transform.scatter import EMSC, MSC
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import r2_score

# --- PLS-LDA and PLS-QDA ---------------------------------------------------

def _two_classes():
    rng = np.random.default_rng(4)
    labels = np.repeat([2, 7], [35, 25])
    x = rng.normal(size=(60, 12)) * rng.uniform(0.5, 4, 12)
    x[:, 0] += 2 * (labels == 7)
    return x, labels, rng.normal(size=(40, 12)) * 2


def _gaussian_rule(train, labels, rows, *, pooled):
    """Log densities plus log priors, up to one constant, with NumPy."""
    groups = [train[labels == k] for k in np.unique(labels)]
    covariances = [np.cov(g.T) for g in groups]
    if pooled:
        within = sum((len(g) - 1) * c for g, c in zip(groups, covariances))
        covariances = [within / (len(train) - len(groups))] * len(groups)
    scores = []
    for group, covariance in zip(groups, covariances):
        delta = rows - group.mean(0)
        distance = np.sum(delta * np.linalg.solve(covariance, delta.T).T, axis=1)
        scores.append(np.log(len(group) / len(train))
                      - 0.5 * (np.linalg.slogdet(covariance)[1] + distance))
    return np.stack(scores, axis=1)


@pytest.mark.parametrize(("name", "pooled"), [
    ("PLSLDAClassifier", True), ("PLSQDAClassifier", False)])
def test_discriminant_classifiers_predict_new_rows(name, pooled):
    x, labels, new = _two_classes()
    pls = PLSRegression(3, scale=False).fit(x, (labels == 7).astype(float))
    model = getattr(p4a, name)(n_components=3).fit(x, labels)
    for rows in (new, x, new[:1]):
        expected = _gaussian_rule(
            pls.transform(x), labels, pls.transform(rows), pooled=pooled)
        actual = model.decision_function(rows)
        np.testing.assert_allclose(
            actual[:, 1] - actual[:, 0], expected[:, 1] - expected[:, 0],
            rtol=0, atol=1e-9)
        np.testing.assert_array_equal(
            model.predict(rows), np.array([2, 7])[expected.argmax(1)])
    restored = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(
        restored.decision_function(new), model.decision_function(new))


@pytest.mark.parametrize("name", ["PLSLDAClassifier", "PLSQDAClassifier"])
def test_discriminant_classifiers_read_the_rows_not_the_array_object(name):
    x, labels, new = _two_classes()
    expected = getattr(p4a, name)(n_components=3).fit(x, labels).predict(new)
    buffer = x[:len(new)].copy()
    model = getattr(p4a, name)(n_components=3).fit(buffer, labels[-len(new):])
    model.fit(x, labels)
    buffer[:] = new
    np.testing.assert_array_equal(model.predict(buffer), expected)
    used = x.copy()
    model.fit(used, labels)
    used[:len(new)] = new
    np.testing.assert_array_equal(model.predict(used)[:len(new)], expected)


# --- recursive PLS ---------------------------------------------------------

def test_recursive_pls_scores_the_predicted_rows_only():
    rng = np.random.default_rng(8)
    scores = rng.normal(size=(50, 3))
    x = scores @ rng.normal(size=(3, 15)) + 0.05 * rng.normal(size=(50, 15))
    y = 5 + scores[:, 0] - scores[:, 1] + 0.05 * rng.normal(size=50)
    window = 20
    rolling = np.array([
        PLSRegression(3, scale=False).fit(x[i - window:i], y[i - window:i])
        .predict(x[i:i + 1]).item() for i in range(window, 50)])
    model = p4a.RecursivePLSRegression(n_components=3, window_size=window).fit(x, y)
    predictions = model.predict(x)
    assert np.isnan(predictions[:window]).all()
    np.testing.assert_allclose(predictions[window:], rolling, rtol=0, atol=1e-9)
    assert model.score(x, y) == pytest.approx(r2_score(y[window:], rolling), abs=1e-9)


# Written by nirs4all-methods 1.10.0 with NumPy 2.4.6:
#   model = RecursivePLSRegression(n_components=1, window_size=3).fit(x, y)
#   base64.b64encode(pickle.dumps(model, protocol=4))
# with the x and y of the test below.
_RECURSIVE_PLS_OF_1_10 = """
gASV7QEAAAAAAACMGnBsczRhbGwuc2tsZWFybi5faW5fc2FtcGxllIwWUmVjdXJzaXZlUExTUmVn
cmVzc2lvbpSTlCmBlH2UKIwMbl9jb21wb25lbnRzlEsBjAt3aW5kb3dfc2l6ZZRLA4wMcHJlZGlj
dGlvbnNflIwWbnVtcHkuX2NvcmUubXVsdGlhcnJheZSMDF9yZWNvbnN0cnVjdJSTlIwFbnVtcHmU
jAduZGFycmF5lJOUSwCFlEMBYpSHlFKUKEsBSweFlGgLjAVkdHlwZZSTlIwCZjiUiYiHlFKUKEsD
jAE8lE5OTkr/////Sv////9LAHSUYolDOAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAPV7bolTvxlA
YZSpeK5ZGUA6De68SB0jQAAAAAAAACpAlHSUYowObl9mZWF0dXJlc19pbl+USwKMCF95X25kaW1f
lEsBjAlfWF90cmFpbl+UaApoDUsAhZRoD4eUUpQoSwFLB0sChpRoF4lDcAAAAAAAAAAAAAAAAAAA
8D8AAAAAAADwPwAAAAAAAAhAAAAAAAAAAEAAAAAAAAAAAAAAAAAAAAhAAAAAAAAAFEAAAAAAAAAQ
QAAAAAAAAABAAAAAAAAAFEAAAAAAAAAQQAAAAAAAABhAAAAAAAAA8D+UdJRidWIu
"""


def test_recursive_pls_saved_by_1_10_can_be_scored():
    x = np.array([[0, 1], [1, 3], [2, 0], [3, 5], [4, 2], [5, 4], [6, 1.0]])
    y = np.array([1, 4, 5, 9, 9, 13, 13.0])
    rolling = np.array([
        PLSRegression(1, scale=False).fit(x[i - 3:i], y[i - 3:i])
        .predict(x[i:i + 1]).item() for i in range(3, 7)])
    model = pickle.loads(base64.b64decode(_RECURSIVE_PLS_OF_1_10))
    for restored in (model, pickle.loads(pickle.dumps(model))):
        predictions = restored.predict(x)
        assert np.isnan(predictions[:3]).all()
        np.testing.assert_allclose(predictions[3:], rolling, rtol=0, atol=1e-12)
        assert restored.score(x, y) == pytest.approx(r2_score(y[3:], rolling), abs=1e-12)


# --- multi-block PLS -------------------------------------------------------

def _blocks_data():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(50, 12))
    y = np.c_[x[:, 0] + x[:, 7], 100 * x[:, 1] + rng.normal(size=50), 0.01 * x[:, 5]]
    return x, y, rng.normal(size=(7, 12))


def _mb_pls(x, y, new, sizes, *, scale_x, scale_y, components=2):
    """Published MB-PLS with NumPy: PLS2 (NIPALS deflation) on the scaled blocks."""
    weight = np.repeat(np.sqrt(sizes), sizes) * (x.std(0, ddof=1) if scale_x else 1.0)
    unit = np.ones(y.shape[1])
    if scale_y:
        unit = y.std(0, ddof=1)
        unit[unit == 0] = 1
    left, right = (x - x.mean(0)) / weight, (y - y.mean(0)) / unit
    weights, loadings, responses = [], [], []
    for _ in range(components):
        w = np.linalg.svd(left.T @ right)[0][:, 0]
        t = left @ w
        p, q = left.T @ t / (t @ t), right.T @ t / (t @ t)
        left, right = left - np.outer(t, p), right - np.outer(t, q)
        weights.append(w), loadings.append(p), responses.append(q)
    w, p, q = (np.transpose(part) for part in (weights, loadings, responses))
    beta = w @ np.linalg.solve(p.T @ w, q.T)
    return y.mean(0) + (new - x.mean(0)) / weight @ beta * unit


@pytest.mark.parametrize("scale_x", [False, True])
def test_mb_pls_scale_y_gives_each_target_the_same_weight(scale_x):
    x, y, new = _blocks_data()
    sizes = [4, 8]
    units = y.std(0, ddof=1)
    predictions = {}
    for scale_y in (False, True):
        expected = _mb_pls(x, y, new, sizes, scale_x=scale_x, scale_y=scale_y)
        model = p4a.MBPLSRegression(
            2, block_sizes=sizes, scale_x=scale_x, scale_y=scale_y).fit(x, y)
        predictions[scale_y] = model.predict(new)
        np.testing.assert_allclose(
            predictions[scale_y] / units, expected / units, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            (new @ model.coef_.T + model.intercept_) / units, expected / units,
            rtol=0, atol=1e-9)
        np.testing.assert_array_equal(
            pickle.loads(pickle.dumps(model)).predict(new), predictions[scale_y])
    assert np.abs((predictions[True] - predictions[False]) / units).max() > 0.1
    # The default is the published result, which never scaled the targets.
    default = p4a.MBPLSRegression(2, block_sizes=sizes, scale_x=scale_x).fit(x, y)
    np.testing.assert_array_equal(default.predict(new), predictions[False])


def test_mb_pls_scale_y_with_a_constant_target():
    x, y, new = _blocks_data()
    y[:, 2] = 5.0
    model = p4a.MBPLSRegression(2, block_sizes=[4, 8], scale_y=True).fit(x, y)
    expected = _mb_pls(x, y, new, [4, 8], scale_x=True, scale_y=True)
    np.testing.assert_allclose(model.predict(new), expected, rtol=0, atol=1e-7)
    np.testing.assert_allclose(model.predict(new)[:, 2], 5.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("role", [roles.MBPLS, roles.MBPLSStandardizedSIMPLS])
def test_mb_pls_roles_scale_the_targets(role):
    x, y, new = _blocks_data()
    units = y.std(0, ddof=1)
    fit = dict(blocks=[4, 8])
    # Fit the published model on the scaled targets, then return to their units.
    expected = role(n_components=2).fit(x, y / units, **fit).predict(new) * units
    model = role(n_components=2, scale_y=True).fit(x, y, **fit)
    np.testing.assert_allclose(model.predict(new) / units, expected / units, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(
        role.from_n4me(model.to_n4me()).predict(new), model.predict(new))
    plain = role(n_components=2).fit(x, y, **fit).predict(new)
    assert np.abs((plain - expected) / units).max() > 0.1
    np.testing.assert_array_equal(
        role(n_components=2, scale_y=False).fit(x, y, **fit).predict(new), plain)
    if role is roles.MBPLS:
        np.testing.assert_allclose(
            expected / units,
            _mb_pls(x, y, new, [4, 8], scale_x=False, scale_y=True) / units,
            rtol=0, atol=1e-9)


# --- scores of the selectors ------------------------------------------------

_WITHOUT_SCORE = {
    "SPA": {},
    "CARS": dict(n_runs=10),
    "SCARS": dict(n_loops=5, n_monte_carlo=10),
    "VISSA": dict(n_components=3, n_submodels=100),
    "Shaving": dict(n_components=3),
    "BVE": dict(n_components=3),
    "IRIV": dict(n_components=3),
    "IRF": dict(n_components=3, n_iterations=30, window_size=5, initial_intervals=5),
    "BiPLS": dict(n_intervals=5),
    "SiPLS": dict(interval_width=5),
    "Interval": dict(interval_width=5),
}


def _selectors(name):
    found = [getattr(p4a, f"{name}Selector")]
    if hasattr(selection, name):
        found.append(getattr(selection, name))
    return found


def _selection_data():
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.normal(size=(40, 20)), axis=1)
    return x, x[:, 4] - 2 * x[:, 11] + 0.1 * rng.normal(size=40)


@pytest.mark.parametrize("name", _WITHOUT_SCORE)
def test_selectors_without_a_score_give_nan(name):
    x, y = _selection_data()
    for cls in _selectors(name):
        model = cls(**_WITHOUT_SCORE[name]).fit(x, y)
        assert model.scores_.shape == (20,)
        assert np.isnan(model.scores_).all()


def test_selectors_with_a_score_select_by_it():
    x, y = _selection_data()
    for cls in _selectors("IPW"):
        model = cls(n_components=3, threshold=0.05).fit(x, y)
        assert np.isfinite(model.scores_).all()
        assert model.scores_[model.get_support()].min() > model.scores_[
            ~model.get_support()].max()
    for cls in _selectors("ST"):
        model = cls(n_components=3).fit(x, y)
        np.testing.assert_array_equal(model.scores_ != 0, model.get_support())


# --- aom_preprocess and CompositeFilter --------------------------------------

def test_aom_preprocess_runs_with_its_defaults():
    x = np.random.default_rng(0).normal(size=(8, 6))
    np.testing.assert_array_equal(p4a.aom_preprocess(x), x)


def _far_rows(train, rows, limit):
    """Leverage above ``limit`` times the mean training leverage."""
    centred = train - train.mean(0)
    inverse = np.linalg.inv(centred.T @ centred)
    leverage = [np.sum((r - train.mean(0)) @ inverse * (r - train.mean(0)), axis=1)
                for r in (train, rows)]
    return leverage[1] > limit * leverage[0].mean()


def test_composite_filter_learns_the_rows_of_its_last_fit():
    rng = np.random.default_rng(1)
    first, second = rng.normal(size=(40, 3)), rng.normal(size=(40, 3)) * [9, 1, 0.1] + 4
    model = CompositeFilter("any", [HighLeverageFilter(threshold_multiplier=2.0)])
    kept = {}
    for name, rows in (("first", first), ("second", second)):
        kept[name] = np.asarray(model.fit(rows).apply(second)[0], dtype=bool)
        np.testing.assert_array_equal(kept[name], ~_far_rows(rows, second, 2.0))
    assert not np.array_equal(kept["first"], kept["second"])
    model.filters[0].set_params(threshold_multiplier=1.0)
    np.testing.assert_array_equal(
        np.asarray(model.fit(second).apply(second)[0], dtype=bool),
        ~_far_rows(second, second, 1.0))


# --- constructor arguments ----------------------------------------------------

def test_every_constructor_argument_can_be_read_and_cloned():
    grid = Resampler(tgt_min=1000.0, tgt_step=5.0, tgt_n=4)
    np.testing.assert_array_equal(
        clone(grid).target_wavelengths, [1000, 1005, 1010, 1015])
    grid.set_params(tgt_min=900.0)
    np.testing.assert_array_equal(
        clone(grid).target_wavelengths, [900, 905, 910, 915])
    bins = RangeDiscretizer(edges_csv="0,1").set_params(edges_csv="0,2,4")
    np.testing.assert_array_equal(clone(bins).edges, [0, 2, 4])
    folds = SPXYFoldSplitter(n_splits=4)
    assert clone(folds).n_splits == folds.n_splits_value == 4
    # An object pickled by 1.10 has the old attribute name only.
    old = SPXYFoldSplitter.__new__(SPXYFoldSplitter)
    state = {name: value for name, value in vars(folds).items() if name != "n_splits"}
    old.__setstate__(state | {"n_splits_value": 3})
    assert old.n_splits == old.get_params()["n_splits"] == 3


def test_a_changed_parameter_acts_without_scikit_learn():
    code = """
import sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'sklearn':
            raise ImportError(name)
sys.meta_path.insert(0, Block())
import numpy as np
from n4m._impl.advanced import LocalizedMSC
from n4m._impl.preprocessing import SavitzkyGolay

x = np.random.default_rng(0).normal(size=(6, 30)).cumsum(1)
for cls, old, new in ((SavitzkyGolay, dict(window_length=5), dict(window_length=9)),
                      (LocalizedMSC, dict(window_size=9), dict(window_size=15))):
    used = cls(**old)
    before = used.fit(x).transform(x)
    after = used.set_params(**new).fit(x).transform(x)
    assert not np.array_equal(before, after)
    assert np.array_equal(after, cls(**new).fit(x).transform(x))
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def _owners_of_a_handle():
    x = np.random.default_rng(0).normal(size=(12, 8)) + 5
    recipe = [PreprocessingOperatorSpec("snv")]
    return [
        MSC().fit(x),
        GaussianAdditiveNoise(seed=1).fit(x),
        PCG64(1),
        NativePreprocessingPipeline(recipe).fit(x),
        pls4all.Config(),
    ]


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_an_owner_of_a_native_handle_is_not_copied(index, copier):
    """Two copies released the same handle, which ended the process."""
    with pytest.raises(TypeError, match="native handle|not copyable"):
        copier(_owners_of_a_handle()[index])


@pytest.mark.parametrize("cls", [MSC, EMSC])
def test_scatter_correction_before_the_fit(cls):
    model = copy.copy(cls())
    assert "transform" in dir(model) and "reference_" not in dir(model)
    with pytest.raises(RuntimeError, match="must be fitted"):
        _ = model.reference_
    x = np.random.default_rng(0).normal(size=(12, 8)) + 5
    assert "reference_" in dir(model.fit(x))
