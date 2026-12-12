# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published baseline references: the authors' airPLS (MATLAB under Octave, R) and the R baseline package.

The R ``baseline`` package implements AsLS (``als``) and ModPoly (``modpolyfit``) only. It has no arPLS, airPLS,
IAsLS, improved ModPoly or SNIP, so those methods have no entry here.
"""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.published_references import runtime, sources

AIRPLS_AUTHORS_MATLAB = "Octave authors' airPLS.m (Zhang, Chen & Liang 2010)"
AIRPLS_AUTHORS_R = "R authors' airPLS.R (airPLS 3.0.0)"
ASLS_BASELINE = "R baseline::baseline(method = 'als')"
MODPOLY_BASELINE = "R baseline::baseline(method = 'modpolyfit')"

# Native max_iter counts the iterations after the first solve (max_iter + 1 solves); the authors' itermax counts solves.
AIRPLS_MAPPING = {
    "lam": "lambda",
    "differences": "second-order penalty (order = 2)",
    "max_iter": "itermax = max_iter + 1 (number of solves)",
    "tol": "fixed 0.001 in the authors' code (the native default)",
    "edge weights": "the authors' MATLAB code weights the first and last wep*n channels with p; wep = 0 and p = 0 "
    "leave Eq. 9 of the paper (the native rule). The authors' R code always sets w[1] = w[m] = exp(i max(d-) / |d-|).",
}
ASLS_MAPPING = {"lam": "lambda = log10(lam)", "p": "p", "max_iter": "maxit = max_iter"}
MODPOLY_MAPPING = {"polyorder": "degree", "tol": "tol", "max_iter": "rep"}


def native_baseline(
    role: str, fit: np.ndarray, evaluate: np.ndarray, **options
) -> np.ndarray:
    from n4m import roles

    return np.asarray(getattr(roles, role)(**options).fit(fit).transform(evaluate))


def airpls_authors_matlab(
    evaluate: np.ndarray,
    *,
    lam: float,
    itermax: int,
    order: int = 2,
    wep: float = 0.0,
    p: float = 0.0,
) -> runtime.Run:
    """The authors' MATLAB airPLS.m row by row; ``wep`` and ``p`` are its own edge-weight arguments (0 and 0 switch them off)."""
    params = {"lambda": lam, "order": order, "wep": wep, "p": p, "itermax": itermax}
    return runtime.run_octave(
        "airpls_authors",
        "airpls",
        {"evaluate": evaluate},
        params,
        sources={"airPLS.m": sources.locate("airpls/airPLS.m")},
    )


def airpls_authors_r(
    evaluate: np.ndarray, *, lam: float, itermax: int, differences: int = 2
) -> runtime.Run:
    """The authors' R airPLS function row by row; a row the authors' solver refuses is NaN and listed in ``notes``."""
    params = {"lambda": lam, "differences": differences, "itermax": itermax}
    return runtime.run_r(
        "baselines",
        "airpls_authors",
        {"evaluate": evaluate},
        params,
        sources={"airPLS.R": sources.locate("airpls/airPLS.R")},
    )


def asls_baseline(
    evaluate: np.ndarray, *, lam: float, p: float, max_iter: int
) -> runtime.Run:
    return runtime.run_r(
        "baselines",
        "asls_baseline",
        {"evaluate": evaluate},
        {"lam": lam, "p": p, "max_iter": max_iter},
    )


def modpoly_baseline(
    evaluate: np.ndarray, *, degree: int, tol: float, rep: int
) -> runtime.Run:
    return runtime.run_r(
        "baselines",
        "modpoly_baseline",
        {"evaluate": evaluate},
        {"degree": degree, "tol": tol, "rep": rep},
    )


def rows_solved(run: runtime.Run) -> np.ndarray:
    """Rows on which the published code returned a result (it refuses ill-conditioned systems instead of solving them)."""
    return np.isfinite(run.outputs["corrected"]).all(axis=1)
