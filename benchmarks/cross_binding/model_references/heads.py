# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published PLS-Cox reference using the deviance-residual method of Bastien."""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import (
    Case,
    run_r,
    spectra,
)


def survival_data(seed: int, n: int = 70, p: int = 16, rounded: bool = False):
    """Right-censored times from a proportional-hazards model on latent spectra factors."""
    X, _y, scores = spectra(seed, n + 15, p, k=3)
    rng = np.random.default_rng(seed + 50)
    risk = 0.6 * scores @ rng.normal(size=scores.shape[1])
    time = rng.exponential(1.0, size=n + 15) / np.exp(risk)
    censor = rng.exponential(2.0, size=n + 15)
    event = (time <= censor).astype(float)
    time = np.minimum(time, censor)
    if rounded:  # ties between event and censoring times
        time = np.round(time, 1) + 0.1
    return X[:n], np.column_stack([time[:n], event[:n]]), X[n:]


def r_coxpls(X, T, Xt, ncomp, ties="breslow"):
    return run_r(
        "heads_refs.R",
        {"X": X, "T": T, "Xt": Xt},
        {"kind": "coxplsDR", "ncomp": ncomp, "ties": ties},
    )


def native_cox(X, T, Xt, ncomp):
    from n4m import roles

    model = roles.PLSCox(n_components=ncomp, max_iter=200, tol=1e-14).fit(X, T)
    return {
        "predictions": np.asarray(model.predict(Xt), dtype=float).ravel(),
        "calibration": np.asarray(model.predict(X), dtype=float).ravel(),
    }


def pls_cox_cases():
    method = "models.heads.pls_cox"
    for seed, rounded in ((81, False), (82, True)):
        X, T, Xt = survival_data(seed, rounded=rounded)
        for ncomp in (1, 2, 3):
            params = {"n_components": ncomp, "max_iter": 200, "tol": 1e-14}
            tag = "tied" if rounded else "continuous"
            yield Case(
                method,
                "r-plsrcox-coxplsdr",
                "primary",
                "R plsRcox::coxplsDR (ties='breslow')",
                f"70x16-{tag}-k{ncomp}",
                lambda X=X, T=T, Xt=Xt, k=ncomp: r_coxpls(X, T, Xt, k),
                lambda X=X, T=T, Xt=Xt, k=ncomp: native_cox(X, T, Xt, k),
                {"predictions": "predictions", "calibration": "calibration"},
                params,
                "n_components=ncomp; ties='breslow' (native Breslow risk sets); scaleX=TRUE "
                "(a common (n-1)/n factor on all scores leaves the linear predictor unchanged); "
                "scaleY=FALSE (no time transform); modepls='regression'; coxph eps=1e-12, "
                "iter.max=200 against the native tol=1e-14, max_iter=200; reference='zero' linear "
                "predictor of held-out rows on the calibration-centred scores",
            )


def cases():
    yield from pls_cox_cases()
