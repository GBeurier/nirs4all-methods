# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Conditioning diagnostics for declared linear-system comparisons."""

import math

import numpy as np

UNIT_ROUNDOFF = 2**-53
EXACT_CHANNEL_LIMIT = 4096
QUALIFIER = "conditioning-limited"
# Largest relative allowance the conditioning budget may grant: the binary32
# storage rtol of the strict budget. Beyond it, 4 kappa u no longer separates
# a rounding-limited agreement from a difference of the order of the signal.
RELATIVE_ALLOWANCE_CAP = 1e-6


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


def _whittaker_conditioning(
    method: str,
    declaration: dict,
    inputs: dict,
    actual: dict,
    reference: dict,
    shape: tuple[int, int],
) -> dict:
    params = inputs.get("params", {})
    lam = params.get(declaration["lambda_param"])
    order = params.get("diff_order", declaration["difference_order"])
    if lam is None or not math.isfinite(lam) or lam < 0 or not 1 <= order < shape[-1]:
        return {}

    weight_field = actual if "final_weights" in actual else reference
    if "final_weights" in weight_field:
        weights = np.asarray(weight_field["final_weights"], dtype=np.float64)
        if (
            weights.shape != shape
            or not np.isfinite(weights).all()
            or (weights < 0).any()
        ):
            return {}
        exact = shape[-1] <= EXACT_CHANNEL_LIMIT
        kappa = whittaker_condition(weights, lam, order, exact=exact)
        source = (
            "native_final_weights"
            if weight_field is actual
            else "reference_final_weights"
        )
        return {
            "kappa": kappa,
            "kappa_method": "exact" if exact else "bound",
            "kappa_source": source if exact else "analytic_bound",
            "weights_source": "final" if weight_field is actual else "reference-final",
        }

    # AsLS uses p or 1 - p after its initial unit weights. In IAsLS
    # the effective diagonal weights are their squares. arPLS and
    # airPLS can use zero weights, so min(w) supplies no finite bound.
    p = params.get("p")
    lower = min(p, 1 - p) if p is not None else 0.0
    if method == "preprocessing.baselines.iasls":
        lower **= 2
    elif method != "preprocessing.baselines.asls":
        lower = 0.0
    return {
        "kappa": (1 + lam * 4**order) / lower if lower > 0 else math.inf,
        "kappa_method": "bound",
        "kappa_source": "analytic_bound",
        "weights_source": "parameter-floor" if lower > 0 else "unavailable",
    }


def _vsn_gram_conditioning(inputs: dict, actual: dict, width: int) -> dict:
    # The replay provides the fitted order and attaches effective weights to
    # the corrected spectra it scores. The weight comparisons are separate.
    order = inputs.get("n_parameters")
    if order not in (3, 4, 5) or "effective_weights" not in actual:
        return {}
    weights = np.asarray(actual["effective_weights"], dtype=np.float64).ravel()
    if weights.size != width or not np.isfinite(weights).all() or (weights < 0).any():
        return {}
    total = weights.sum()
    if not math.isfinite(total) or total <= 0:
        return {}

    basis = np.vander(
        np.arange(1, width + 1, dtype=np.float64), int(order) - 1, increasing=True
    )
    if np.count_nonzero(weights) < basis.shape[1]:
        kappa = math.inf
    else:
        gram = (basis.T * (weights / total)) @ basis
        kappa = float(np.linalg.cond(gram, p=2))
    return {
        "kappa": kappa,
        "kappa_method": "exact",
        "kappa_source": "native_effective_weights",
        "weights_source": "effective",
    }


def conditioning_budget(
    method: str, declaration: dict, native: dict, actual: dict, reference: dict
) -> dict:
    """Measure the delta and condition the declared system using available weights."""
    a, b = (
        np.asarray(field["values"], dtype=np.float64) for field in (actual, reference)
    )
    finite = np.isfinite(b)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        diff = np.abs(a[finite] - b[finite])
        relative = np.divide(
            diff, np.abs(b[finite]), out=np.zeros_like(diff), where=diff != 0
        )
    max_abs = float(diff.max(initial=0))
    max_rel = float(relative.max(initial=0))
    result = {
        "max_abs_diff": max_abs if math.isfinite(max_abs) else None,
        "max_rel_diff": max_rel if math.isfinite(max_rel) else None,
        "kappa": None,
        "kappa_method": None,
        "kappa_source": None,
        "weights_source": "unavailable",
        "achievable_accuracy": None,
        "tol_cond": None,
        "allowance_capped": None,
        "qualifier": None,
    }

    if a.ndim != 2 or not np.isfinite(a).all() or not finite.all():
        return result
    inputs = native.get("conditioning_inputs", {})
    if declaration["system"] == "vsn-weighted-gram":
        result.update(_vsn_gram_conditioning(inputs, actual, a.shape[-1]))
    elif declaration["system"] == "whittaker":
        result.update(
            _whittaker_conditioning(
                method, declaration, inputs, actual, reference, a.shape
            )
        )
    elif declaration["system"] == "beads-reference-normal":
        kappa = reference.get("normal_system_kappa_2")
        if isinstance(kappa, (int, float)) and kappa >= 1:
            result.update(
                kappa=kappa,
                kappa_method="exact",
                kappa_source="reference_normal_matrix",
                weights_source="reference-iterates",
            )

    kappa = result["kappa"]
    if kappa is None:
        return result
    finite_kappa = math.isfinite(kappa)
    if not finite_kappa:
        result["kappa"] = None
    if result["kappa_method"] == "exact" and (
        not finite_kappa or kappa > 1 / UNIT_ROUNDOFF
    ):
        result["kappa_source"] = "singular"
    elif finite_kappa:
        accuracy = kappa * UNIT_ROUNDOFF
        result["achievable_accuracy"] = accuracy
        input_norm = inputs.get("input_max_abs")
        if input_norm is not None and math.isfinite(input_norm) and input_norm >= 0:
            scale = max(input_norm, float(np.abs(b).max()))
            allowance = 4 * accuracy
            result["allowance_capped"] = allowance > RELATIVE_ALLOWANCE_CAP
            tol = min(allowance, RELATIVE_ALLOWANCE_CAP) * scale
            if math.isfinite(tol):
                result["tol_cond"] = tol
    return result
