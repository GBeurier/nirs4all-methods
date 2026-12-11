# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
import numpy as np

from benchmarks.cross_binding.kernel_pls_controls import kernel_pls_predictions
from benchmarks.cross_binding.kernel_pls_exact_control import (
    exact_outputs,
    scores_against_exact,
)


def job(x, y, query, folds):
    return {
        "method_options": {
            "parameters": {
                "kernel": "sigmoid",
                "gamma": 0.05,
                "coef0": 0.1,
                "degree": 2,
                "n_components": 2,
            }
        },
        "x": x.tolist(),
        "y": y[:, None].tolist(),
        "query": query.tolist(),
        "fit_ids": [f"fit-{i}" for i in range(len(x))],
        "folds": folds,
    }


def test_exact_control_computes_the_declared_gram_design_pls():
    rng = np.random.default_rng(3)
    x, query = rng.normal(size=(12, 5)), rng.normal(size=(4, 5))
    y = rng.normal(size=12)
    # R indices are one-based.
    folds = [{"train": list(range(7, 13)), "validation": list(range(1, 7))}]
    exact = exact_outputs(job(x, y, query, folds))
    _, expected = kernel_pls_predictions("sigmoid", 0.05, 0.1, 2, 2, x, y, query)
    np.testing.assert_allclose(
        np.ravel(exact["values"]), np.ravel(expected), rtol=0, atol=1e-12
    )
    _, fold = kernel_pls_predictions("sigmoid", 0.05, 0.1, 2, 2, x[6:], y[6:], x[:6])
    np.testing.assert_allclose(
        np.ravel(exact["folds"][0]["values"]), np.ravel(fold), rtol=0, atol=1e-12
    )
    assert exact["folds"][0]["sample_ids"] == [f"fit-{i}" for i in range(6)]
    scores = scores_against_exact(exact, exact)
    assert scores == {"heldout_score": 0.0, "fold_scores": [0.0]}
