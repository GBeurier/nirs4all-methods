# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare optimizers at the same Gaussian random-intercept objective."""

from __future__ import annotations

import numpy as np

from benchmarks.cross_binding.model_references.common import py_version, run_r
from parity.generate_mixed_effects_reference import convergence


def lme4_single_intercept(x, y, groups, reml):
    arrays = {"y": y, "groups": groups.ravel()}
    if x.shape[1] > 1:
        arrays["X"] = x
    result = run_r("lme4_refs.R", arrays, {"reml": reml, "rhoend": 1e-12})
    return result["outputs"]


def statsmodels_fit(x, y, groups, reml, *, method="bfgs"):
    """Fit the archived VCSpec design and compute conditional GLS uncertainty."""
    py_version("statsmodels")
    from statsmodels.regression.mixed_linear_model import MixedLM, VCSpec

    names = [f"group{i}" for i in range(groups.shape[1])]
    levels = [np.unique(group) for group in groups.T]
    blocks = [group[:, None] == level for group, level in zip(groups.T, levels, strict=True)]
    labels = [[list(map(str, level))] for level in levels]
    spec = VCSpec(names, labels, [[block.astype(float)] for block in blocks])
    model = MixedLM(y, x, np.zeros(len(y)), exog_re=np.empty((len(y), 0)), exog_vc=spec)
    options = {"gtol": 2e-9, "maxiter": 3000} if method == "bfgs" else {}
    fit = model.fit(method=method, reml=reml, full_output=True, **options)
    variances = np.r_[fit.scale, fit.vcomp]
    covariance = variances[0] * np.eye(len(y))
    for variance, group in zip(variances[1:], groups.T, strict=True):
        covariance += variance * (group[:, None] == group)
    conditional = np.linalg.inv(x.T @ np.linalg.solve(covariance, x))
    return {
        "beta": fit.fe_params,
        "variances": variances,
        "log_likelihood": fit.llf,
        "covariance": conditional,
        "standard_errors": np.sqrt(np.diag(conditional)),
        "converged": fit.converged,
        "optimizer": {"method": method, **options},
        "optimizer_gradient": fit.hist[-1]["gopt"],
    }


def optimum_evidence(x, y, groups, reml, native, reference):
    """Evaluate the same density and gradient at both solutions."""
    return {
        name: convergence(x, y, groups, reml, fit)
        for name, fit in (("native", native), ("reference", reference))
    }
