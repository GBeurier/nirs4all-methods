"""Shared parity comparators used by the parity-timing gate AND the
cross-binding bench's reference-parity check.

Two distinct notions of "parity" live in the repo:

1. **Binding consistency** — every pls4all language binding (cpp,
   python_tier1, python_tier2, registry_pls4all, r_tier1, r_tier2,
   matlab_tier1, matlab_tier2) should produce bit-identical outputs to
   the C kernel. Tolerance: 1e-6 on `max|pred - ref|`. Used by the
   cross-binding orchestrator on the per-cell predictions cache.

2. **External-reference validity** — pls4all's algorithm implementation
   should agree with an external "ground truth" (sklearn /
   ropls / R::pls / ikpls / mixOmics / …) to within
   `MethodSpec.rmse_rel_tol`. Tolerance: relative RMSE with an
   absolute-RMSE escape near zero. Used by both `parity_timing.runner`
   (its primary purpose) and the cross-binding orchestrator's new
   second parity gate.

The functions in this module are pure-numpy, side-effect-free, and
deliberately small so the two callers can share them without pulling
the rest of `parity_timing.runner`'s plumbing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BindingParityResult:
    """Bit-exact agreement between two prediction arrays.

    `max_abs_diff` is the max element-wise absolute difference. `ok` is
    True when `max_abs_diff <= tolerance`. NaN diff (shape mismatch /
    missing) → ok=False.
    """
    max_abs_diff: float
    tolerance: float
    ok: bool
    note: str = ""


@dataclass(frozen=True)
class ReferenceParityResult:
    """Tolerance-based agreement against an external reference.

    `rmse_abs = sqrt(mean((pred - ref)^2))`. `rmse_rel = rmse_abs /
    ||ref||_RMS`. The "absolute escape" `rmse_abs <= 1e-9` short-circuits
    to ok=True for methods whose reference is essentially zero (avoids
    division-by-zero false negatives).
    """
    rmse_abs: float
    rmse_rel: float
    tolerance: float
    ok: bool
    note: str = ""


def align_outputs(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Accept matching axes or the single-target vector/column convention."""
    p = np.asarray(pred, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    if p.size == 0 or r.size == 0:
        raise ValueError(f"empty outputs ({p.shape} vs {r.shape})")
    if p.ndim == 1 and r.shape == (p.shape[0], 1):
        p = p[:, None]
    if r.ndim == 1 and p.shape == (r.shape[0], 1):
        r = r[:, None]
    if p.shape != r.shape:
        raise ValueError(f"shape mismatch ({p.shape} vs {r.shape})")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(r)):
        raise ValueError("nonfinite outputs")
    return p, r


def selection_jaccard(pred: np.ndarray, ref: np.ndarray) -> float:
    """Compare selected-index sets represented by aligned binary masks."""
    p, r = align_outputs(pred, ref)
    if not (np.isin(p, [0.0, 1.0]).all() and np.isin(r, [0.0, 1.0]).all()):
        raise ValueError("selected-feature masks must be binary")
    union = np.count_nonzero((p != 0) | (r != 0))
    return float(np.count_nonzero((p != 0) & (r != 0)) / union) if union else 1.0


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Element-wise root-mean-squared difference between two arrays."""
    with np.errstate(over="ignore"):
        return rms(np.asarray(a) - np.asarray(b))


def rms(arr: np.ndarray) -> float:
    """Root-mean-square magnitude with protection against square overflow."""
    a = np.asarray(arr, dtype=np.float64)
    scale = float(np.max(np.abs(a)))
    if scale == 0 or not math.isfinite(scale):
        return scale
    return scale * math.sqrt(float(np.mean((a / scale) ** 2)))


def binding_parity(pred: np.ndarray, ref: np.ndarray,
                   tolerance: float = 1e-6) -> BindingParityResult:
    """Compare axis-aligned outputs by maximum absolute difference."""
    try:
        p, r = align_outputs(pred, ref)
    except ValueError as exc:
        return BindingParityResult(math.nan, tolerance, False, str(exc))
    with np.errstate(over="ignore"):
        diff = float(np.max(np.abs(p - r)))
    return BindingParityResult(diff, tolerance, math.isfinite(diff) and diff <= tolerance)


NEAR_ZERO_REFERENCE_RMSE = 1e-9

def reference_parity(pred: np.ndarray, ref: np.ndarray,
                     tolerance: float) -> ReferenceParityResult:
    """Compare relative RMSE, with 1e-9 absolute RMSE for near-zero references."""
    try:
        p, r = align_outputs(pred, ref)
    except ValueError as exc:
        return ReferenceParityResult(math.nan, math.nan, tolerance, False, str(exc))
    ref_rms = rms(r)
    abs_rmse = rmse(p, r)
    # Normalize operands before subtraction so a finite relative error can
    # still be reported when the absolute difference overflows float64.
    with np.errstate(over="ignore", invalid="ignore"):
        rel_rmse = rmse(p / ref_rms, r / ref_rms) if ref_rms else abs_rmse
    ok = (abs_rmse <= NEAR_ZERO_REFERENCE_RMSE if ref_rms <= NEAR_ZERO_REFERENCE_RMSE else rel_rmse <= tolerance)
    return ReferenceParityResult(abs_rmse, rel_rmse, tolerance, bool(ok))
