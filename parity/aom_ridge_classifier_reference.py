#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent AOM-Ridge classifier: every penalty and fold with scikit-learn.

The operators are NumPy and SciPy matrices, every ridge is the scikit-learn
``Ridge`` on the written-out blocks, and the head is the scikit-learn logistic
regression on the held-out ridge outputs. Nothing is imported from ``n4m``. To
write the stored fixture again:

    python parity/aom_ridge_classifier_reference.py
"""

import importlib.metadata
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge

from aom_pls_da_reference import (
    COMPACT,
    balanced_head,
    operator_matrix,
    shuffled_folds,
    spectra,
    stratified_folds,
)

FIXTURE = Path(__file__).parent / "fixtures/aom_ridge_classifier_v1.json"


def blocks(train, other, matrices):
    """Operator outputs side by side, centred and scaled on the training rows."""
    mean = train.mean(axis=0)
    fitted, applied = [], []
    for a in matrices:
        block = (train - mean) @ a
        rms = np.sqrt(np.mean(block**2))
        fitted.append(block / rms)
        applied.append((other - mean) @ a / rms)
    return np.hstack(fitted), np.hstack(applied)


def ridge(train, targets, other, alpha):
    """Ridge outputs of ``other``; the targets are centred on the training rows."""
    mean = targets.mean(axis=0)
    model = Ridge(alpha=alpha, fit_intercept=False, solver="svd")
    return model.fit(train, targets - mean).predict(other) + mean


def fit_predict(x, y, held_out, folds, operators=COMPACT, grid=(-6.0, 6.0, 50), c=1.0):
    """Best penalty, then the head on the held-out outputs of that penalty."""
    n, p = x.shape
    classes, encoded = np.unique(y, return_inverse=True)
    targets = np.eye(len(classes))[encoded] / np.sqrt(np.bincount(encoded) / n)
    matrices = [operator_matrix(o, p) for o in operators]
    # The blocks have a mean square of one: the mean diagonal of the kernel.
    alphas = len(operators) * p * np.logspace(*grid)
    outputs = np.zeros((len(alphas), n, len(classes)))
    errors = np.zeros((len(np.unique(folds)), len(alphas)))
    for f in np.unique(folds):
        test = folds == f
        train, other = blocks(x[~test], x[test], matrices)
        for i, alpha in enumerate(alphas):
            fitted = ridge(train, targets[~test], other, alpha)
            outputs[i, test] = fitted
            errors[f, i] = np.sqrt(np.mean((fitted - targets[test]) ** 2))
    grid_errors = errors.mean(axis=0)
    best = int(grid_errors.argmin())
    head = balanced_head(c).fit(outputs[best], y)
    train, other = blocks(x, held_out, matrices)
    scores = ridge(train, targets, other, alphas[best])
    ordered = np.sort(grid_errors)
    return {
        "selected_candidate": best,
        "selected_alpha": alphas[best],
        "cv_errors": grid_errors,
        "margin": float(ordered[1] - ordered[0]) if len(ordered) > 1 else None,
        "held_out_outputs": outputs[best],
        "probabilities": head.predict_proba(scores),
        "labels": head.predict(scores),
    }


def main():
    data = {}
    for name, seed, n, shares, names in (
        ("two", 21, 60, (0.6, 0.4), (0, 1)),
        ("three", 22, 75, (0.36, 0.32, 0.32), (3, 7, 20)),
        ("unbalanced", 23, 100, (0.75, 0.17, 0.08), (0, 1, 2)),
        ("sorted", 24, 63, (0.46, 0.3, 0.24), (20, 3, 7)),
        ("five", 25, 112, (0.3, 0.25, 0.2, 0.15, 0.1), (9, 1, 4, 2, 7)),
    ):
        x, labels = spectra(seed, n, shares)
        y = np.array(names)[labels]
        train = np.arange(len(y)) >= 12
        order = np.flatnonzero(train)
        if name == "sorted":
            order = order[np.argsort(labels[order], kind="stable")]
        data[name] = {"X": x[order], "y": y[order], "X_new": x[~train]}
    cases = (
        ("two_classes", "two", {}),
        ("three_classes", "three", {}),
        ("unbalanced_shares", "unbalanced", {}),
        ("five_classes", "five", {}),
        # One block of 48 channels and 63 rows: the ridge has more rows than columns.
        ("one_operator", "three", {"operators": COMPACT[:1]}),
        ("one_penalty", "two", {"grid": (-2.0, -2.0, 1)}),
        ("strong_head_penalty", "three", {"c": 0.05}),
        ("default_folds_sorted_rows", "sorted", {}),
    )
    written = {}
    for name, source, options in cases:
        d = data[source]
        default = name.startswith("default_folds")
        folds = stratified_folds(d["y"]) if default else shuffled_folds(len(d["y"]))
        fit = fit_predict(d["X"], d["y"], d["X_new"], folds, **options)
        if fit["margin"] is not None and fit["margin"] < 1e-6:
            raise ValueError(f"{name}: two candidates are too close, {fit['margin']}")
        written[name] = {
            "data": source,
            "n_operators": len(options.get("operators", COMPACT)),
            "grid": options.get("grid", (-6.0, 6.0, 50)),
            "C": options.get("c", 1.0),
            "default_folds": default,
            "fold_ids": folds,
            **fit,
        }
        print(name, fit["selected_candidate"], fit["margin"])
    document = {
        "schema": "aom_ridge_classifier_v1",
        "generator": "parity/aom_ridge_classifier_reference.py",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "scikit-learn")
        },
        "data": data,
        "cases": written,
    }
    text = json.dumps(document, default=lambda a: a.tolist(), separators=(",", ":"))
    FIXTURE.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
