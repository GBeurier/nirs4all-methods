# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""AOM-Ridge classifier against an enumeration by scikit-learn."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from n4m.roles import AOMRidgeClassifier, AOMRidgeSuperblock, NativeEstimator

PARITY = Path(__file__).parents[3] / "parity"
FIXTURE = json.loads(
    (PARITY / "fixtures/aom_ridge_classifier_v1.json").read_text(encoding="utf-8")
)
IDENTITY = {"op_kinds": [0], "param_offsets": [0, 0], "op_params": []}
TOL = 1e-9
# At the smallest penalty the fold errors of n4m move by up to 5.6e-10 when X
# changes in its last bit.
FOLD_TOL = 1e-8


def data(name):
    return [np.asarray(FIXTURE["data"][name][key]) for key in ("X", "y", "X_new")]


def grid(low, high, size):
    return {"alpha_grid_low": low, "alpha_grid_high": high, "alpha_grid_size": size}


def check(model, expected, x_new):
    result = model.fit_result_
    assert result["selected_candidate_id"] == expected["selected_candidate"]
    probabilities = np.asarray(expected["probabilities"])
    np.testing.assert_allclose(
        result["mean_fold_rmse"].ravel(), expected["cv_errors"], rtol=0, atol=FOLD_TOL
    )
    for actual, wanted in (
        (result["selected_alpha"] / expected["selected_alpha"], 1.0),
        (result["oof_predictions"], expected["held_out_outputs"]),
        (model.predict_proba(x_new), probabilities),
        (
            model.decision_function(x_new),
            np.log(probabilities / probabilities[:, :1]),
        ),
    ):
        np.testing.assert_allclose(actual, wanted, rtol=0, atol=TOL)
    np.testing.assert_array_equal(model.predict(x_new), expected["labels"])


@pytest.mark.parametrize("name", FIXTURE["cases"])
def test_reference(name):
    case = FIXTURE["cases"][name]
    x, y, x_new = data(case["data"])
    model = AOMRidgeClassifier(
        C=case["C"],
        **grid(*case["grid"]),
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


def test_live_reference(monkeypatch):
    """The reference on other data than the stored cases."""
    monkeypatch.syspath_prepend(PARITY)
    sys.modules.pop("aom_ridge_classifier_reference", None)
    import aom_ridge_classifier_reference as reference

    x, labels = reference.spectra(91, 80, (0.4, 0.3, 0.2, 0.1))
    train, folds, few = np.arange(80) < 65, np.arange(65) % 4, (-4.0, 2.0, 13)
    expected = reference.fit_predict(
        x[train], labels[train], x[~train], folds, grid=few, c=3.0
    )
    model = AOMRidgeClassifier(C=3.0, **grid(*few))
    check(model.fit(x[train], labels[train], fold_ids=folds), expected, x[~train])
    if os.getenv("N4M_FAMILY_INPUTS"):
        from benchmarks.cross_binding.family_primaries import record

        odds = expected["probabilities"][:, 1] / expected["probabilities"][:, 0]
        record("aom_pop.aom_ridge_classifier", np.log(odds))


@pytest.mark.parametrize("width", [63, 64, 65])
def test_both_sides_of_the_kernel_limit(monkeypatch, width):
    """64 training rows in every fold: one column fewer, as many, one more."""
    monkeypatch.syspath_prepend(PARITY)
    sys.modules.pop("aom_ridge_classifier_reference", None)
    import aom_ridge_classifier_reference as reference

    x, labels = reference.spectra(92, 92, (0.4, 0.35, 0.25), p=width)
    folds, few = np.arange(80) % 5, (-4.0, 2.0, 13)
    expected = reference.fit_predict(
        x[:80], labels[:80], x[80:], folds, reference.COMPACT[:1], grid=few
    )
    model = AOMRidgeClassifier(**grid(*few), **IDENTITY)
    check(model.fit(x[:80], labels[:80], fold_ids=folds), expected, x[80:])


def test_ridge_is_the_ridge_superblock():
    """One eigendecomposition per fold gives the ridge of every penalty."""
    x, y, _ = data("three")
    folds = np.arange(len(y)) % 5
    model = AOMRidgeClassifier().fit(x, y, fold_ids=folds)
    classes, encoded = np.unique(y, return_inverse=True)
    targets = np.eye(len(classes))[encoded] / np.sqrt(np.bincount(encoded) / len(y))
    result = model.fit_result_
    ridge = AOMRidgeSuperblock(
        op_kinds=model.op_kinds,
        param_offsets=model.param_offsets,
        op_params=model.op_params,
        alphas=[result["selected_alpha"]],
    ).fit(x, targets, fold_ids=folds)
    for name in ("oof_predictions", "input_coefficients", "intercept"):
        np.testing.assert_allclose(
            result[name], ridge.fit_result_[name], rtol=0, atol=TOL
        )


@pytest.mark.parametrize(
    ("params", "folds", "message"),
    [
        ({"cv": 16}, None, "cv must be"),
        ({}, np.zeros(15, int), "two folds"),
        ({}, 2 * (np.arange(15) % 2), "train and validation rows"),
        ({"C": 0.0}, None, "C"),
        ({"alpha_grid_size": 0}, None, "alpha_grid_size"),
        ({"max_iter": 1}, None, "did not converge"),
        ({"op_kinds": [0, 8]}, None, "do not describe an operator list"),
    ],
)
def test_refusals(params, folds, message):
    x, y, _ = data("two")
    kwargs = {} if folds is None else {"fold_ids": folds}
    with pytest.raises(Exception, match=message):
        AOMRidgeClassifier(**params).fit(x[:15], y[:15], **kwargs)


def test_every_class_needs_two_folds():
    x, y, _ = data("two")
    with pytest.raises(Exception, match="at least two classes"):
        AOMRidgeClassifier().fit(x, np.zeros_like(y))
    lonely = y.copy()
    lonely[0] = 9
    with pytest.raises(Exception, match="at least two folds"):
        AOMRidgeClassifier().fit(x, lonely)
    lonely[1] = 9
    assert AOMRidgeClassifier().fit(x, lonely).predict_proba(x).shape == (len(y), 3)
