# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reference of the interval of the difference between two models, from SciPy and scikit-learn.

No n4m code is imported. ``scipy.stats.bootstrap`` draws the samples of both models together
(``paired=True``). With groups it draws the numbers of the groups, and the statistic joins the
rows of the drawn groups, a group drawn twice being there twice. To write the stored fixture again:

    python parity/paired_bootstrap_reference.py
"""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

import numpy as np
from scipy import stats

FIXTURE = Path(__file__).with_name("fixtures") / "paired_bootstrap_v1.json"
METHODS = {"bca": "BCa", "percentile": "percentile", "basic": "basic"}


def metric(name, prediction, y, axis=-1):
    """The metric of one model; scikit-learn gives the same values on one sample."""
    if name == "mean_score":
        return np.mean(prediction, axis=axis)
    if name == "accuracy":
        return np.mean(prediction == y, axis=axis)
    if name == "mae":
        return np.mean(np.abs(prediction - y), axis=axis)
    squares = (prediction - y) ** 2
    if name == "rmse":
        return np.sqrt(np.mean(squares, axis=axis))
    spread = (y - np.mean(y, axis=axis, keepdims=True)) ** 2
    return 1 - np.sum(squares, axis=axis) / np.sum(spread, axis=axis)


def scikit_learn(name, prediction, y):
    from sklearn import metrics

    return {
        "rmse": metrics.root_mean_squared_error,
        "mae": metrics.mean_absolute_error,
        "r2": metrics.r2_score,
        "accuracy": metrics.accuracy_score,
    }[name](y, prediction)


def reference(x, y, groups, params):
    """Difference, interval, standard error and resampled differences."""
    name = params.get("metric", "mean_score")
    x = np.asarray(x, dtype=float)
    y = np.zeros(len(x)) if y is None else np.asarray(y, dtype=float).ravel()

    def difference(first, second, target, axis=-1):
        return metric(name, first, target, axis) - metric(name, second, target, axis)

    options = {
        "method": METHODS[params.get("interval", "bca")],
        "confidence_level": params.get("confidence", 0.95),
        "n_resamples": params.get("n_resamples", 9999),
        "rng": np.random.default_rng(params.get("seed", 0)),
    }
    if groups is None:
        found = stats.bootstrap((x[:, 0], x[:, 1], y), difference, paired=True, **options)
    else:
        rows = [np.flatnonzero(np.asarray(groups) == group) for group in np.unique(groups)]

        def of_groups(drawn):
            at = np.concatenate([rows[int(group)] for group in drawn])
            return difference(x[at, 0], x[at, 1], y[at])

        found = stats.bootstrap((np.arange(len(rows)),), of_groups, vectorized=False, **options)
    return {
        "difference": float(difference(x[:, 0], x[:, 1], y)),
        "interval": [float(v) for v in found.confidence_interval],
        "standard_error": float(found.standard_error),
        "resampled_differences": np.asarray(found.bootstrap_distribution),
    }


def two_models(seed, n_groups=0, classes=False):
    """Predictions of two models and the reference values. The samples of a group share an error."""
    rng = np.random.default_rng(seed)
    if n_groups:
        groups = np.repeat(rng.permutation(10 * n_groups)[:n_groups], rng.integers(2, 6, n_groups))
    else:
        groups = np.arange(30)
    n = len(groups)
    code = np.unique(groups, return_inverse=True)[1]
    y = rng.normal(12.0, 2.0, code.max() + 1)[code] + rng.normal(0, 0.3, n)
    shared = rng.normal(0, 0.6, (code.max() + 1, 2))[code]
    x = y[:, None] + shared * [1.0, 1.4] + rng.normal(0, 0.2, (n, 2))
    if classes:
        cut = np.quantile(y, [1 / 3, 2 / 3])
        x, y = np.digitize(x, cut).astype(float), np.digitize(y, cut).astype(float)
    order = rng.permutation(n)
    x, y = np.round(x[order], 3), np.round(y[order], 3)
    return x, y, groups[order] if n_groups else None


CASES = {
    "rmse": (1, 0, {"metric": "rmse"}),
    "mean_score_percentile": (2, 0, {"interval": "percentile", "seed": 7}),
    "accuracy": (3, 0, {"metric": "accuracy", "seed": 1}),
    "rmse_groups": (4, 14, {"metric": "rmse", "seed": 3}),
    "r2_groups_basic": (5, 14, {"metric": "r2", "interval": "basic", "n_resamples": 1999}),
    "mae_groups_90": (6, 14, {"metric": "mae", "confidence": 0.9, "seed": 11}),
}


def main():
    cases = {}
    for name, (seed, n_groups, params) in CASES.items():
        x, y, groups = two_models(seed, n_groups, params.get("metric") == "accuracy")
        y = None if "metric" not in params else y
        expected = reference(x, y, groups, params)
        expected.pop("resampled_differences")
        cases[name] = {"X": x.tolist(), "params": params, **expected}
        if y is not None:
            cases[name]["y"] = y.tolist()
        if groups is not None:
            cases[name]["groups"] = groups.tolist()
    document = {
        "schema": "paired_bootstrap_v1",
        "generator": "parity/paired_bootstrap_reference.py",
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy")},
        "tolerance": 1e-12,
        "cases": cases,
    }
    FIXTURE.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
