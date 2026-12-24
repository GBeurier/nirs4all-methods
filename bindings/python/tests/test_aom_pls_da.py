# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""AOM-PLS-DA against an enumeration by R pls::simpls.fit and scikit-learn."""

import importlib.util
import json
import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import AOMPLSDA, POPPLS, NativeEstimator

PARITY = Path(__file__).parents[3] / "parity"
FIXTURE = json.loads(
    (PARITY / "fixtures/aom_pls_da_v1.json").read_text(encoding="utf-8")
)
IDENTITY = {"op_kinds": [0], "param_offsets": [0, 0], "op_params": []}
TOL = 1e-9
# With 12 to 15 components on smoothed spectra the reference itself moves by up
# to 1.1e-8, on fold errors and on logits, when X changes in its last bit.
LAST_BIT = 2e-8


def data(name):
    return [np.asarray(FIXTURE["data"][name][key]) for key in ("X", "y", "X_new")]


def check(model, expected, x_new):
    result = model.fit_result_
    errors = np.asarray(expected["cv_errors"])
    k = expected["selected_n_components"]
    assert result["selected_n_components"] == k
    np.testing.assert_array_equal(
        result["selected_operator_indices"], [expected["selected_operator"]] * k
    )
    if model.selection == "global":
        np.testing.assert_allclose(result["rmse_curves"], errors, rtol=0, atol=LAST_BIT)
    else:
        # As in pop_pls, 200 power steps give the leading direction. Close
        # singular values (ratio 0.975 in one fold) leave 5.3e-6 on one operator.
        scores = result["component_scores"].reshape(errors.T.shape)
        np.testing.assert_allclose(scores, errors.T, rtol=0, atol=1e-5)
    probabilities = np.asarray(expected["probabilities"])
    tol = LAST_BIT if k == 12 else TOL
    np.testing.assert_allclose(
        model.predict_proba(x_new), probabilities, rtol=0, atol=tol
    )
    np.testing.assert_allclose(
        model.decision_function(x_new),
        np.log(probabilities / probabilities[:, :1]),
        rtol=0,
        atol=tol,
    )
    np.testing.assert_array_equal(model.predict(x_new), expected["labels"])


@pytest.mark.parametrize("name", FIXTURE["cases"])
def test_reference(name):
    case = FIXTURE["cases"][name]
    x, y, x_new = data(case["data"])
    model = AOMPLSDA(
        selection=case["selection"],
        n_components=case["n_components"],
        max_components=case["max_components"],
        C=case["C"],
        **(IDENTITY if case["n_operators"] == 1 else {}),
    )
    model.fit(x, y, **({} if case["default_folds"] else {"fold_ids": case["fold_ids"]}))
    check(model, case, x_new)

    restored = NativeEstimator.from_n4me(model.to_n4me())
    np.testing.assert_array_equal(
        restored.predict_proba(x_new), model.predict_proba(x_new)
    )
    np.testing.assert_array_equal(restored.predict(x_new), model.predict(x_new))
    assert restored.to_n4me() == model.to_n4me()


def load_reference():
    path = PARITY / "aom_pls_da_reference.py"
    spec = importlib.util.spec_from_file_location("aom_pls_da_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_live_reference(monkeypatch):
    """The reference on other data than the stored cases."""
    rscript = os.getenv("N4M_RSCRIPT") or shutil.which("Rscript")
    probe = 'quit(status = !requireNamespace("pls", quietly = TRUE))'
    if (
        not rscript
        or subprocess.run([rscript, "--vanilla", "-e", probe], check=False).returncode
    ):
        pytest.skip("Rscript with the package pls is unavailable")
    monkeypatch.setenv("N4M_RSCRIPT", rscript)
    reference = load_reference()
    x, labels = reference.spectra(91, 80, (0.4, 0.3, 0.2, 0.1))
    train, folds = np.arange(80) < 65, np.arange(65) % 4
    expected = reference.fit_predict(x[train], labels[train], x[~train], folds, c=3.0)
    model = AOMPLSDA(C=3.0).fit(x[train], labels[train], fold_ids=folds)
    check(model, expected, x[~train])
    if os.getenv("N4M_FAMILY_INPUTS"):
        from benchmarks.cross_binding.family_primaries import record

        odds = expected["probabilities"][:, 1] / expected["probabilities"][:, 0]
        record("aom_pop.aom_pls_da", np.log(odds))


@pytest.mark.parametrize("counts", [(20, 13, 9), (3, 11, 17), (2, 26), (7, 7, 7, 7)])
@pytest.mark.parametrize("cv", [2, 5])
@pytest.mark.parametrize("order", ["sorted", "shuffled"])
def test_default_folds_are_stratified(counts, cv, order):
    from sklearn.model_selection import StratifiedKFold

    rng = np.random.default_rng(sum(counts))
    y = np.repeat(np.arange(len(counts))[::-1], counts)
    if order == "shuffled":
        rng.shuffle(y)
    x = rng.normal(size=(len(y), 14)) + 0.6 * np.eye(14)[y]
    folds = np.zeros(len(y), int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # classes with fewer rows than folds
        for i, (_, test) in enumerate(StratifiedKFold(cv).split(x, y)):
            folds[test] = i
    default = AOMPLSDA(max_components=2, cv=cv, **IDENTITY).fit(x, y)
    explicit = AOMPLSDA(max_components=2, cv=cv, **IDENTITY).fit(x, y, fold_ids=folds)
    np.testing.assert_array_equal(
        default.fit_result_["rmse_curves"], explicit.fit_result_["rmse_curves"]
    )


@pytest.mark.parametrize("name", ["two", "three", "unbalanced", "five"])
def test_per_component_reference(name):
    """Nine operators and six components, enumerated by NumPy only."""
    x, y, x_new = data(name)
    folds = np.arange(len(y)) % 5
    expected = load_reference().fit_predict_per_component(
        x, y, x_new, folds, max_components=6
    )
    model = AOMPLSDA(selection="per_component", max_components=6)
    model.fit(x, y, fold_ids=folds)
    result = model.fit_result_
    chosen = expected["selected_operators"]
    assert len(set(chosen)) > 1
    np.testing.assert_array_equal(result["selected_operator_indices"], chosen)
    np.testing.assert_allclose(
        result["component_scores"], expected["component_scores"], rtol=0, atol=TOL
    )
    np.testing.assert_allclose(
        model.predict_proba(x_new), expected["probabilities"], rtol=0, atol=TOL
    )


@pytest.mark.parametrize("fixed", [0, 3])
def test_per_component_makes_the_choice_of_pop_pls(fixed):
    x, y, x_new = data("three")
    folds = np.arange(len(y)) % 5
    model = AOMPLSDA(selection="per_component", max_components=4, n_components=fixed)
    model.fit(x, y, fold_ids=folds)
    classes, encoded = np.unique(y, return_inverse=True)
    targets = np.eye(len(classes))[encoded] / np.sqrt(np.bincount(encoded) / len(y))
    pop = POPPLS(
        max_components=fixed or 4,
        op_kinds=model.op_kinds,
        param_offsets=model.param_offsets,
        op_params=model.op_params,
    ).fit(x, targets, fold_ids=folds)
    chosen = model.fit_result_["selected_operator_indices"]
    np.testing.assert_array_equal(
        model.fit_result_["component_scores"], pop.fit_result_["component_scores"]
    )
    # A fixed count keeps the operators of every component.
    assert len(chosen) == (fixed or pop.fit_result_["selected_n_components"])
    shared = pop.fit_result_["selected_operator_indices"]
    np.testing.assert_array_equal(chosen[: len(shared)], shared)
    np.testing.assert_allclose(model.predict_proba(x_new).sum(axis=1), 1, atol=1e-14)


def test_max_components_is_an_upper_bound():
    x, y, _ = data("two")
    x, y = x[:15], y[:15]
    folds = np.arange(15) % 3
    assert AOMPLSDA(max_components=500).fit(x, y, fold_ids=folds).fit_result_[
        "rmse_curves"
    ].shape == (9, 9)
    narrow = AOMPLSDA(max_components=500).fit(x[:, 20:24], y, fold_ids=folds)
    assert narrow.fit_result_["rmse_curves"].shape == (9, 4)


@pytest.mark.parametrize(
    ("params", "folds", "message"),
    [
        ({"n_components": 10}, np.arange(15) % 3, "allow 9"),
        ({"cv": 16}, None, "cv must be"),
        ({}, np.zeros(15, int), "leave train rows"),
        ({}, np.where(np.arange(15) == 0, 0, 1), "allow 0"),
        ({"C": 0.0}, None, "C"),
        ({"C": -1.0}, None, "C"),
        ({"max_iter": 1}, None, "did not converge"),
        ({"op_kinds": [0, 8]}, None, "do not describe an operator list"),
    ],
)
def test_refusals(params, folds, message):
    x, y, _ = data("two")
    kwargs = {} if folds is None else {"fold_ids": folds}
    with pytest.raises(Exception, match=message):
        AOMPLSDA(**params).fit(x[:15], y[:15], **kwargs)


def test_one_class_is_refused():
    x, y, _ = data("two")
    with pytest.raises(Exception, match="at least two classes"):
        AOMPLSDA().fit(x, np.zeros_like(y))
