# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Numerical receipts for executed independent array comparisons."""

import json
from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def kbins_reference(n_bins: int, strategy: str):
    """Build the scikit-learn witness with the declared linear quantile rule."""
    from sklearn.preprocessing import KBinsDiscretizer

    reference = KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy=strategy, subsample=None)
    if strategy == "quantile" and "quantile_method" in reference.get_params(deep=False):
        reference.set_params(quantile_method="linear")
    return reference


def record_reference(
    record_property: Callable[[str, str], None],
    label: str,
    inputs: np.ndarray,
    reference: str,
    version: str,
    metrics: list[dict],
    *,
    seed: int | None = None,
) -> None:
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": label,
                "shape": list(inputs.shape),
                "seed": seed,
                "reference": {
                    "name": reference,
                    "language": "Python",
                    "version": version,
                },
                "metrics": metrics,
            },
            allow_nan=False,
        ),
    )


def absolute_error(
    name: str, actual: ArrayLike, expected: ArrayLike, tolerance: ArrayLike
) -> list[dict]:
    delta = np.abs(np.asarray(actual) - expected)
    allowed = np.asarray(tolerance)
    metrics = [
        {"name": name, "value": float(delta.max()), "tolerance": float(allowed.max())}
    ]
    if allowed.ndim:
        metrics.append(
            {
                "name": f"{name} as fraction of elementwise tolerance",
                "value": float((delta / allowed).max()),
                "tolerance": 1.0,
            }
        )
    return metrics


def exact_mismatch(name: str, actual: ArrayLike, expected: ArrayLike) -> dict:
    return {
        "name": name,
        "value": int(np.count_nonzero(actual != expected)),
        "tolerance": 0,
    }
