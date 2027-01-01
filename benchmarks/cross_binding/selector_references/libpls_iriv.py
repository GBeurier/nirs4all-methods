# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run stock libPLS IRIV and replay its randperm outputs in the native fit."""

from __future__ import annotations

import numpy as np


def run_iriv(lane, X, y, params, seed):
    out = lane.run_octave("run_iriv", "iriv", X, y, params, seed, timeout=600)
    out["result"] = {
        key: np.atleast_1d(np.asarray(value, float)).tolist()
        for key, value in out["result"].items()
    }
    out["versions"]["source"] = "libPLS 1.95 iriv.m"
    out["versions"]["libPLS"] = "1.95"
    return out


# (A_max, fold, pretreatment 0 center / 1 autoscaling), (n, p)
SETTINGS = (
    ((5, 5, 0), (40, 12)),
    ((4, 4, 1), (36, 10)),
    ((6, 5, 0), (40, 20)),
)


def cases(lane):
    pre = ["center", "autoscaling"]
    for i, ((a_max, fold, pretreatment), shape) in enumerate(SETTINGS):
        prm = {"n_components": a_max, "n_folds": fold, "pretreatment": pretreatment}
        yield lane.Case(
            "selection.iriv",
            "libPLS 1.95 iriv (primary)",
            "IRIV",
            {**prm, "pretreatment": pre[pretreatment], "preset": "libpls_1_95"},
            prm,
            lambda X, y, p, s: run_iriv(lane, X, y, p, s),
            [
                ("remaining", "remaining_per_round"),
                ("round_variables", "round_variables"),
                ("p_values", "p_values"),
            ],
            220 + i,
            shape,
            reference_id="gnu-octave-libpls-1-95-iriv-stock",
        )
