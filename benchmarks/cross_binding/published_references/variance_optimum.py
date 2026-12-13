# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Restricted likelihood and score for a balanced one-way random intercept."""

import numpy as np

VCA_OPTIMIZER = {
    "lme4": "2.0.1",
    "minqa": "1.2.8",
    "optimizer": "bobyqa",
    "start": "lme4 data-dependent random-intercept theta",
    "rhobeg": "min(0.95, 0.2 * abs(theta_start))",
    "rhoend": "1e-6 * rhobeg",
    "maxfun": 10000,
    "npt": 3,
    "iprint": 0,
    "VarVC": True,
    "quiet": False,
    "order.data": True,
}


def balanced_reml_evidence(x, groups, native, reference):
    """Evaluate the same restricted log-likelihood and variance score for each band."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    if len(counts) < 2 or counts[0] < 2 or np.any(counts != counts[0]):
        return []
    replicates = int(counts[0])
    grouped = x[np.argsort(inverse, kind="stable")].reshape(len(counts), replicates, -1)
    means = grouped.mean(axis=1, keepdims=True)
    df_within = len(x) - len(counts)
    df_between = len(counts) - 1
    ss_within = np.square(grouped - means).sum(axis=(0, 1))
    ss_between = replicates * np.square(means - means.mean(axis=0)).sum(axis=(0, 1))
    evidence = [{} for _ in range(x.shape[1])]
    for arm, fit in (("native", native), ("reference", reference)):
        within, between = fit["within_variance"], fit["between_variance"]
        if not (np.all(within > 0) and np.all(between > 0)):
            return []
        # Error contrasts split into within-group and between-group subspaces.
        # The additive log(n) term uses the intercept convention of lme4.
        group_eigenvalue = within + replicates * between
        log_likelihood = -0.5 * (
            (len(x) - 1) * np.log(2 * np.pi)
            + np.log(len(x))
            + df_within * np.log(within)
            + df_between * np.log(group_eigenvalue)
            + ss_within / within
            + ss_between / group_eigenvalue
        )
        error_score = (ss_within / within - df_within) / (2 * within)
        group_score = (ss_between / group_eigenvalue - df_between) / (
            2 * group_eigenvalue
        )
        for i, band in enumerate(evidence):
            band[arm] = {
                "variance_score": [
                    float(error_score[i] + group_score[i]),
                    float(replicates * group_score[i]),
                ],
                "log_likelihood": float(log_likelihood[i]),
            }
    return evidence
