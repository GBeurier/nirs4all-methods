# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Conditioning diagnostics for declared Whittaker comparisons."""

import math

import numpy as np

UNIT_ROUNDOFF = 2**-53
EXACT_CHANNEL_LIMIT = 4096
QUALIFIER = "conditioning-limited"


def whittaker_condition(
    weights: np.ndarray, lam: float, order: int, *, exact: bool
) -> float:
    """Return the largest 2-norm condition number or bound over the spectra."""
    if not exact:
        lower = weights.min(axis=-1)
        if np.any(lower == 0):
            return math.inf
        with np.errstate(over="ignore"):
            return float(((weights.max(axis=-1) + lam * 4**order) / lower).max())

    n = weights.shape[-1]
    differences = np.diff(np.eye(n), n=order, axis=0)
    penalty = lam * (differences.T @ differences)
    diagonal = np.diag_indices(n)
    system = penalty.copy()
    kappa = 0.0
    for row in np.atleast_2d(weights):
        system[diagonal] = penalty[diagonal] + row
        kappa = max(kappa, float(np.linalg.cond(system, p=2)))
    return kappa


def conditioning_budget(
    method: str, declaration: dict, native: dict, actual: dict, reference: dict
) -> dict:
    """Measure the delta and condition the declared system using available weights."""
    a, b = (
        np.asarray(field["values"], dtype=np.float64) for field in (actual, reference)
    )
    a = a.reshape(b.shape)
    finite = np.isfinite(b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        diff = np.abs(a[finite] - b[finite])
        relative = np.divide(
            diff, np.abs(b[finite]), out=np.zeros_like(diff), where=diff != 0
        )
    max_abs = float(diff.max())
    max_rel = float(relative.max())
    result = {
        "max_abs_diff": max_abs if math.isfinite(max_abs) else None,
        "max_rel_diff": max_rel if math.isfinite(max_rel) else None,
        "kappa": None,
        "kappa_method": None,
        "kappa_source": None,
        "weights_source": "unavailable",
        "achievable_accuracy": None,
        "tol_cond": None,
        "qualifier": None,
    }

    inputs = native.get("conditioning_inputs", {})
    params = inputs.get("params", {})
    lam = params.get(declaration["lambda_param"])
    order = params.get("diff_order", declaration["difference_order"])
    input_norm = inputs.get("input_max_abs")
    if (
        lam is None
        or not math.isfinite(lam)
        or lam < 0
        or a.ndim != 2
        or not 1 <= order < a.shape[-1]
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        return result

    weight_field = actual if "final_weights" in actual else reference
    if "final_weights" in weight_field:
        weights = np.asarray(weight_field["final_weights"], dtype=np.float64)
        if (
            weights.shape != a.shape
            or not np.isfinite(weights).all()
            or (weights < 0).any()
        ):
            return result
        exact = a.shape[-1] <= EXACT_CHANNEL_LIMIT
        kappa = whittaker_condition(weights, lam, order, exact=exact)
        source = (
            "native_final_weights"
            if weight_field is actual
            else "reference_final_weights"
        )
        result.update(
            kappa_method="exact" if exact else "bound",
            kappa_source=source if exact else "analytic_bound",
            weights_source="final" if weight_field is actual else "reference-final",
        )
        if exact and (not math.isfinite(kappa) or kappa > 1 / UNIT_ROUNDOFF):
            result.update(
                kappa=kappa if math.isfinite(kappa) else None, kappa_source="singular"
            )
            return result
    else:
        # AsLS uses p or 1 - p after its initial unit weights. In IAsLS
        # the effective diagonal weights are their squares. arPLS and
        # airPLS can use zero weights, so min(w) supplies no finite bound.
        p = params.get("p")
        lower = min(p, 1 - p) if p is not None else 0.0
        if method == "preprocessing.baselines.iasls":
            lower **= 2
        elif method != "preprocessing.baselines.asls":
            lower = 0.0
        result.update(
            kappa_method="bound",
            kappa_source="analytic_bound",
            weights_source="parameter-floor" if lower > 0 else "unavailable",
        )
        kappa = (1 + lam * 4**order) / lower if lower > 0 else math.inf

    if math.isfinite(kappa):
        accuracy = kappa * UNIT_ROUNDOFF
        result.update(kappa=kappa, achievable_accuracy=accuracy)
        if input_norm is not None and math.isfinite(input_norm) and input_norm >= 0:
            tol = 4 * accuracy * max(input_norm, float(np.abs(b).max()))
            if math.isfinite(tol):
                result["tol_cond"] = tol
    return result
