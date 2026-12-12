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
PYBASELINES = "Python pybaselines.Baseline"
ASLS_BASELINE = "R baseline::baseline(method = 'als')"
MODPOLY_BASELINE = "R baseline::baseline(method = 'modpolyfit')"
WHITTAKER_METHODS = frozenset({"asls", "iasls", "arpls", "airpls"})

# Native max_iter counts the iterations after the first solve (max_iter + 1 solves); the authors' itermax counts solves.
AIRPLS_MAPPING = {
    "lam": "lambda",
    "differences": "second-order penalty (order = 2)",
    "max_iter": "itermax = max_iter + 1 (number of solves)",
    "tol": "fixed 0.001 in the authors' code (the native default)",
    "edge_fraction": "wep (authors' default 0.1, the native default)",
    "edge_weight": "p (authors' default 0.05, the native default); wep = p = 0 is Eq. 9 of the paper",
}
AIRPLS_R_DIVERGENCE = (
    "The authors' R airPLS (airPLS 3.0.0) has no edge-weight arguments and always sets w[1] = w[m] = "
    "exp(i max(d-) / |sum(d-)|), a rule neither the authors' MATLAB code nor the paper uses"
)
ASLS_MAPPING = {"lam": "lambda = log10(lam)", "p": "p", "max_iter": "maxit = max_iter"}
MODPOLY_MAPPING = {"polyorder": "degree", "tol": "tol", "max_iter": "rep"}


# pybaselines keyword arguments of each native baseline role (the campaign's matched settings,
# run_transform_qualification.collect_baselines). Native parameter names are on the left.
PYBASELINES_MAPPING = {
    "asls": {
        "lam": "lam",
        "p": "p",
        "max_iter": "max_iter",
        "tol": "tol",
        "fixed": {"diff_order": 2},
    },
    "arpls": {
        "lam": "lam",
        "max_iter": "max_iter",
        "tol": "tol",
        "fixed": {"diff_order": 2},
    },
    # pybaselines has no edge weights: it matches the native paper-rule option (edge_fraction = edge_weight = 0).
    "airpls": {
        "lam": "lam",
        "max_iter": "max_iter",
        "tol": "tol",
        "fixed": {"diff_order": 2, "normalize_weights": False},
    },
    # pybaselines fits the initial weights with a second-order polynomial (no parameter): native polyorder must be 2.
    "iasls": {
        "lam": "lam",
        "p": "p",
        "lam_1": "lam_1",
        "diff_order": "diff_order",
        "max_iter": "max_iter",
        "tol": "tol",
        "fixed": {},
    },
    "modpoly": {
        "polyorder": "poly_order",
        "max_iter": "max_iter",
        "tol": "tol",
        "fixed": {"mask_initial_peaks": False},
    },
    "imodpoly": {
        "polyorder": "poly_order",
        "max_iter": "max_iter",
        "tol": "tol",
        "mask_initial_peaks": "mask_initial_peaks",
        "fixed": {"num_std": 1.0},
    },
    "snip": {
        "max_half_window": "max_half_window",
        "fixed": {"decreasing": False, "smooth_half_window": None, "filter_order": 2},
    },
    "rolling_ball": {
        "half_window": "half_window",
        "smooth_half_window": "smooth_half_window",
        "fixed": {},
    },
    "poly": {"polyorder": "poly_order", "fixed": {}},
}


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


def pybaselines_baseline(
    method: str, evaluate: np.ndarray, *, extra: dict | None = None, **native_options
) -> np.ndarray:
    """``row - pybaselines.Baseline().<method>(row, ...)`` for every row, parameters mapped from the native names.

    The published function runs once per row on the regular grid ``x = arange(n)``; its own baseline is subtracted.
    ``extra`` passes pybaselines options that have no native counterpart. The native ModPoly ``stop_rule`` must be
    ``baseline_change`` and the IModPoly ``deviation_points`` must be ``all``: those are the pybaselines rules.
    """
    mapping = PYBASELINES_MAPPING[method]
    # Native compatibility options select the package's own rules: they must be set to those rules and are not passed.
    if method == "modpoly":
        if native_options.pop("stop_rule") != "baseline_change":
            raise ValueError("pybaselines modpoly stops on the relative change of the baseline")
        if "reference_spectrum" in native_options:
            extra = {"use_original": native_options.pop("reference_spectrum") == "original", **(extra or {})}
    if method == "imodpoly" and native_options.pop("deviation_points") != "all":
        raise ValueError("pybaselines imodpoly takes the residual deviation over every point")
    if method == "iasls" and native_options.pop("polyorder", 2) != 2:
        raise ValueError("pybaselines.iasls fixes the initial polynomial order at 2")
    kwargs = (
        {mapping[name]: value for name, value in native_options.items()}
        | mapping["fixed"]
        | (extra or {})
    )
    corrected, _ = pybaselines_transform(method, evaluate, kwargs)
    return corrected


def pybaselines_transform(
    method: str, evaluate: np.ndarray, params: dict, *, final_weights: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Run pybaselines with its own keywords and optionally return the system diagonal."""
    from pybaselines import Baseline

    fit = getattr(Baseline(), method)
    corrected, weights = [], []
    for row in evaluate:
        baseline, fitted = fit(row, **params)
        corrected.append(row - baseline)
        if final_weights:
            weights.append(fitted["weights"])
    diagonal = np.asarray(weights) if final_weights else None
    if diagonal is not None and method == "iasls":
        # IAsLS uses the square of the returned asymmetry weights in the system.
        diagonal = diagonal**2
    return np.asarray(corrected), diagonal
