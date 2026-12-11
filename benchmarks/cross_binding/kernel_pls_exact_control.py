# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Exact-arithmetic control for sigmoid kernel PLS on an archived paired R job.

The operation is the one both arms declare: a sigmoid Gram matrix
``tanh(gamma <x, z> + coef0)``, centred with the training means, then
single-response PLS with the centred Gram matrix as the design matrix
(``pls::plsr(y ~ Kc)``). For one response, SIMPLS, kernelpls and NIPALS give the
same coefficients in exact arithmetic, so one exact SIMPLS defines the result.

Every step runs in 60-digit decimal arithmetic from the exact binary64 fixture
values. The control therefore measures how far each binary64 implementation is
from the declared operation; it is evidence about an implementation, never a
reference implementation.
"""

from __future__ import annotations

from decimal import Decimal, localcontext

import numpy as np

from benchmarks.cross_binding.qualification_validation import budget

DIGITS = 60


def _exact(value) -> Decimal:
    return Decimal(float(value))


def _tanh(z: Decimal) -> Decimal:
    e = (-2 * z).exp()
    return (1 - e) / (1 + e)


def _gram(left, right, gamma: Decimal, coef0: Decimal):
    return [
        [_tanh(gamma * sum(a * b for a, b in zip(u, v)) + coef0) for v in right]
        for u in left
    ]


def _mean(values):
    return sum(values) / Decimal(len(values))


def _fit_predict(x, y, query, gamma, coef0, components):
    x = [[_exact(v) for v in row] for row in x]
    query = [[_exact(v) for v in row] for row in query]
    gamma, coef0 = _exact(gamma), _exact(coef0)
    n = len(x)
    gram = _gram(x, x, gamma, coef0)
    row = [_mean(r) for r in gram]
    total = _mean(row)
    centred = [
        [gram[i][j] - row[i] - row[j] + total for j in range(n)] for i in range(n)
    ]
    response = [_exact(v) for v in y]
    offset = _mean(response)
    response = [v - offset for v in response]
    s = [sum(centred[j][i] * response[j] for j in range(n)) for i in range(n)]
    weights, loadings, basis = [], [], []
    for _ in range(components):
        norm = sum(v * v for v in s).sqrt()
        r = [v / norm for v in s]
        t = [sum(centred[i][j] * r[j] for j in range(n)) for i in range(n)]
        scale = sum(v * v for v in t).sqrt()
        t = [v / scale for v in t]
        r = [v / scale for v in r]
        p = [sum(centred[j][i] * t[j] for j in range(n)) for i in range(n)]
        q = sum(a * b for a, b in zip(response, t))
        v = p[:]
        for w in basis:
            d = sum(a * b for a, b in zip(w, v))
            v = [a - d * b for a, b in zip(v, w)]
        norm = sum(a * a for a in v).sqrt()
        v = [a / norm for a in v]
        weights.append(r)
        loadings.append(q)
        basis.append(v)
        d = sum(a * b for a, b in zip(v, s))
        s = [a - d * b for a, b in zip(s, v)]
    alpha = [
        sum(weights[k][i] * loadings[k] for k in range(components)) for i in range(n)
    ]
    cross = _gram(query, x, gamma, coef0)
    predictions = []
    for values in cross:
        mean = _mean(values)
        centred_row = [values[j] - mean - row[j] + total for j in range(n)]
        predictions.append(
            float(offset + sum(a * b for a, b in zip(centred_row, alpha)))
        )
    return predictions


def exact_outputs(job: dict) -> dict:
    """Exact held-out and per-fold predictions for one archived paired R kernel PLS job."""
    params = job["method_options"]["parameters"]
    if params.get("kernel") != "sigmoid":
        raise ValueError("The exact control covers the sigmoid kernel only")
    gamma, coef0, components = params["gamma"], params["coef0"], params["n_components"]
    x, y = np.asarray(job["x"], dtype=float), np.asarray(job["y"], dtype=float).ravel()
    with localcontext() as context:
        context.prec = DIGITS
        held_out = _fit_predict(x, y, job["query"], gamma, coef0, components)
        folds = []
        for fold in job["folds"]:
            train = np.asarray(fold["train"], dtype=int) - 1
            validation = np.asarray(fold["validation"], dtype=int) - 1
            folds.append(
                {
                    "sample_ids": [job["fit_ids"][i] for i in validation],
                    "values": [
                        [v]
                        for v in _fit_predict(
                            x[train], y[train], x[validation], gamma, coef0, components
                        )
                    ],
                }
            )
    return {"values": [[v] for v in held_out], "folds": folds}


def scores_against_exact(output: dict, exact: dict) -> dict:
    """Budget scores of a binary64 output against the exact control, field by field."""
    held_out = budget(output["values"], exact["values"], prediction=True)
    folds = []
    for actual, expected in zip(output["folds"], exact["folds"], strict=True):
        if actual["sample_ids"] != expected["sample_ids"]:
            raise ValueError("Different calibration fold identities")
        folds.append(
            budget(actual["values"], expected["values"], prediction=True)["score"]
        )
    return {"heldout_score": held_out["score"], "fold_scores": folds}
