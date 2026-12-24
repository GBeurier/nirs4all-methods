#!/usr/bin/env python3
# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent AOM-PLS-DA: enumerate every operator, component count and fold.

The operators are NumPy and SciPy matrices, every PLS is R ``pls::simpls.fit``
and the head is the scikit-learn logistic regression. Nothing is imported from
``n4m``. To write the stored fixture again:

    N4M_RSCRIPT=/path/to/Rscript python parity/aom_pls_da_reference.py
"""

import importlib.metadata
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import savgol_coeffs
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIXTURE = Path(__file__).parent / "fixtures/aom_pls_da_v1.json"
# (kind, *parameters), in the order of the default operator list of the method.
COMPACT = (
    ("identity",),
    ("savgol", 11, 2, 0),
    ("savgol", 21, 3, 0),
    ("savgol", 11, 2, 1),
    ("savgol", 21, 3, 1),
    ("savgol", 11, 2, 2),
    ("detrend", 1),
    ("detrend", 2),
    ("difference",),
)
SIMPLS = r"""
a <- commandArgs(trailingOnly = TRUE)
d <- as.integer(a[1:5]) # rows, columns, classes, operators, components
stopifnot(as.character(packageVersion("pls")) == a[6])
rd <- function(f, r, c) matrix(readBin(f, "double", r * c), r, c, byrow = TRUE)
Y <- rd("Y", d[1], d[3])
fold <- as.integer(rd("fold", d[1], 1))
Xs <- file("X", "rb"); on.exit(close(Xs))
err <- file("errors", "wb"); full <- file("full", "wb")
for (op in seq_len(d[4])) {
  X <- rd(Xs, d[1], d[2])
  for (f in sort(unique(fold))) {
    test <- fold == f
    m <- pls::simpls.fit(X[!test, ], Y[!test, ], d[5])
    centred <- sweep(X[test, , drop = FALSE], 2, m$Xmeans)
    for (k in seq_len(d[5])) {
      fitted <- sweep(centred %*% m$coefficients[, , k], 2, m$Ymeans, "+")
      writeBin(sqrt(mean((fitted - Y[test, ])^2)), err)
    }
  }
  m <- pls::simpls.fit(X, Y, d[5])
  writeBin(as.numeric(t(m$projection)), full)
}
close(err); close(full)
"""


def operator_matrix(operator, p):
    """p x p matrix A with ``X @ A`` the zero-padded operator on every row."""
    kind, *args = operator
    if kind == "identity":
        return np.eye(p)
    if kind == "detrend":
        basis = np.linalg.qr(np.vander(np.linspace(-1, 1, p), args[0] + 1))[0]
        return np.eye(p) - basis @ basis.T
    if kind == "savgol":
        window, degree, deriv = args
        kernel = savgol_coeffs(window, degree, deriv=deriv, use="dot")
    else:
        kernel = np.array([-0.5, 0.0, 0.5])
    half = len(kernel) // 2
    out = np.zeros((p, p))
    for column in range(p):
        for i, value in enumerate(kernel):
            if 0 <= column + i - half < p:
                out[column + i - half, column] = value
    return out


def balanced_head(c):
    """Class-weighted logistic regression on standardised scores."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=c,
            class_weight="balanced",
            solver="newton-cholesky",
            tol=1e-12,
            max_iter=500,
        ),
    )


def fit_predict(
    x, y, held_out, folds, operators=COMPACT, max_components=15, n_components=0, c=1.0
):
    """Best operator and component count, then the head on the full training set."""
    n, p = x.shape
    classes, encoded = np.unique(y, return_inverse=True)
    share = np.bincount(encoded) / n
    targets = np.eye(len(classes))[encoded] / np.sqrt(share)
    smallest = n - np.bincount(folds).max()
    count = n_components or min(max_components, smallest - 1, p)
    matrices = [operator_matrix(o, p) for o in operators]
    pls = pls_version()
    with TemporaryDirectory() as work:
        work = Path(work)
        np.concatenate([(x @ a).ravel() for a in matrices]).tofile(work / "X")
        targets.tofile(work / "Y")
        folds.astype(float).tofile(work / "fold")
        dims = [n, p, len(classes), len(operators), count]
        subprocess.run(
            [rscript(), "--vanilla", "-e", SIMPLS, *map(str, dims), pls],
            cwd=work,
            check=True,
        )
        errors = np.fromfile(work / "errors").reshape(len(operators), -1, count)
        full = np.fromfile(work / "full").reshape(len(operators), p, count)
    grid = errors.mean(axis=1)
    allowed = grid[:, n_components - 1 :] if n_components else grid
    op, k = np.unravel_index(allowed.argmin(), allowed.shape)
    k = n_components or int(k) + 1
    directions = matrices[op] @ full[op, :, :k]
    centred = x.mean(axis=0)
    head = balanced_head(c).fit((x - centred) @ directions, y)
    scores = (held_out - centred) @ directions
    probabilities = head.predict_proba(scores)
    ordered = np.sort(allowed.ravel())
    return {
        "selected_operator": int(op),
        "selected_n_components": k,
        "cv_errors": grid,
        "margin": float(ordered[1] - ordered[0]) if len(ordered) > 1 else None,
        "probabilities": probabilities,
        "labels": head.predict(scores),
    }


def sequence(x, y, operators):
    """Centred PLS with one operator matrix per component: input directions
    (p x k, unit-norm training scores) and coefficients of all the components."""
    x, y = x - x.mean(axis=0), y - y.mean(axis=0)
    covariance = x.T @ y
    directions, basis = [], []
    for a in operators:
        left = np.linalg.svd(a.T @ covariance, full_matrices=False)[0][:, 0]
        z = a @ left
        z /= np.linalg.norm(x @ z)
        v = x.T @ (x @ z)
        for _ in range(2):
            for b in basis:
                v -= b * (b @ v)
        v /= np.linalg.norm(v)
        covariance = covariance - np.outer(v, v @ covariance)
        directions.append(z)
        basis.append(v)
    z = np.column_stack(directions)
    scores = x @ z
    return z, z @ np.linalg.solve(scores.T @ scores, scores.T @ y)


def fit_predict_per_component(
    x, y, held_out, folds, operators=COMPACT, max_components=15, c=1.0
):
    """An operator for each component, chosen in sequence, by NumPy only."""
    classes, encoded = np.unique(y, return_inverse=True)
    targets = np.eye(len(classes))[encoded] / np.sqrt(np.bincount(encoded) / len(y))
    matrices = [operator_matrix(o, x.shape[1]) for o in operators]

    def error(chain):
        errors = []
        for f in np.unique(folds):
            test = folds == f
            coefficients = sequence(
                x[~test], targets[~test], [matrices[o] for o in chain]
            )[1]
            fitted = (x[test] - x[~test].mean(axis=0)) @ coefficients
            fitted += targets[~test].mean(axis=0)
            errors.append(np.sqrt(np.mean((fitted - targets[test]) ** 2)))
        return np.mean(errors)

    chain, table = [], []
    for _ in range(max_components):
        table.append([error([*chain, o]) for o in range(len(matrices))])
        chain.append(int(np.argmin(table[-1])))
    count = int(np.min(table, axis=1).argmin()) + 1
    directions = sequence(x, targets, [matrices[o] for o in chain[:count]])[0]
    mean = x.mean(axis=0)
    head = balanced_head(c).fit((x - mean) @ directions, y)
    return {
        "selected_operators": chain[:count],
        "component_scores": np.array(table),
        "probabilities": head.predict_proba((held_out - mean) @ directions),
    }


def rscript():
    return os.environ["N4M_RSCRIPT"]


def pls_version():
    """Version of the R package ``pls`` of the selected R."""
    code = 'cat(as.character(packageVersion("pls")))'
    return subprocess.check_output([rscript(), "--vanilla", "-e", code], text=True)


def spectra(seed, n, shares, p=48):
    """Broad bands with a class effect, a random slope and a random level."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(
        np.arange(len(shares)), np.round(n * np.array(shares)).astype(int)
    )
    rng.shuffle(labels)
    axis = np.linspace(0, 1, p)
    bands = np.exp(
        -((axis - np.array([0.2, 0.35, 0.5, 0.65, 0.8])[:, None]) ** 2) / 0.004
    )
    amounts = rng.normal(size=(len(labels), 5))
    amounts[:, 1] += 1.4 * (labels == 1)
    amounts[:, 3] += 1.6 * (labels == 2)
    amounts[:, 4] += 1.5 * (labels == 3)
    amounts[:, 0] += 1.3 * (labels == 4)
    x = 1 + 0.1 * amounts @ bands
    x += 0.6 * rng.normal(size=(len(labels), 1)) * axis
    x += 0.4 * rng.normal(size=(len(labels), 1)) + rng.normal(scale=0.004, size=x.shape)
    # Multiples of 2^-20 are short, exact decimals of the same doubles.
    return np.round(x * 2**20) / 2**20, labels


def shuffled_folds(n):
    folds = np.zeros(n, int)
    for i, (_, test) in enumerate(KFold(5, shuffle=True, random_state=0).split(folds)):
        folds[test] = i
    return folds


def stratified_folds(y, n_folds=5):
    folds = np.zeros(len(y), int)
    for i, (_, test) in enumerate(StratifiedKFold(n_folds).split(folds, y)):
        folds[test] = i
    return folds


def main():
    data = {}
    for name, seed, n, shares, names in (
        ("two", 11, 60, (0.6, 0.4), (0, 1)),
        ("three", 12, 75, (0.36, 0.32, 0.32), (3, 7, 20)),
        ("unbalanced", 13, 100, (0.75, 0.17, 0.08), (0, 1, 2)),
        ("sorted", 14, 63, (0.46, 0.3, 0.24), (20, 3, 7)),
        ("five", 15, 112, (0.3, 0.25, 0.2, 0.15, 0.1), (9, 1, 4, 2, 7)),
    ):
        x, labels = spectra(seed, n, shares)
        y = np.array(names)[labels]
        train = np.arange(len(y)) >= 12
        order = np.flatnonzero(train)
        if name == "sorted":
            order = order[np.argsort(labels[order], kind="stable")]
        data[name] = {"X": x[order], "y": y[order], "X_new": x[~train]}
    identity = COMPACT[:1]
    cases = (
        ("two_classes", "two", {}),
        ("three_classes", "three", {}),
        ("unbalanced_shares", "unbalanced", {}),
        ("five_classes", "five", {}),
        ("one_operator", "three", {"operators": identity, "max_components": 8}),
        ("fixed_components", "two", {"n_components": 12}),
        ("penalty_one_over_n", "three", {"c": 1 / 63}),
        ("default_folds_sorted_rows", "sorted", {}),
        # With one operator, or one component, both selections are the same model.
        (
            "per_component_one_operator",
            "three",
            {"operators": identity, "max_components": 8},
        ),
        ("per_component_one_component", "unbalanced", {"n_components": 1}),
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
            "selection": "per_component" if name.startswith("per_") else "global",
            "n_operators": len(options.get("operators", COMPACT)),
            "max_components": options.get("max_components", 15),
            "n_components": options.get("n_components", 0),
            "C": options.get("c", 1.0),
            "default_folds": default,
            "fold_ids": folds,
            **fit,
        }
        print(
            name, fit["selected_operator"], fit["selected_n_components"], fit["margin"]
        )
    versions = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "scikit-learn")
    }
    document = {
        "schema": "aom_pls_da_v1",
        "generator": "parity/aom_pls_da_reference.py",
        "versions": {**versions, "R pls": pls_version()},
        "data": data,
        "cases": written,
    }
    text = json.dumps(document, default=lambda a: a.tolist(), separators=(",", ":"))
    FIXTURE.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
