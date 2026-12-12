# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Shaving, T2-PLS and thresholded WVC against their published primary, R plsVarSel.

The three selectors follow plsVarSel 0.10 ``shaving``, ``T2_pls`` and
``WVC_pls(threshold)``. The R calls run in ``record_plsvarsel.R``. Their
``sample()`` calls (the random CV segments and the T2 calibration split) are
recorded and replayed through the native ``draws`` fit input, as for the
stochastic plsVarSel selectors.
"""

from __future__ import annotations

from functools import partial

import numpy as np

FILTERS = ("SR", "VIP", "LW", "RC")


def run(lane, method, X, y, params, seed):
    out = lane.run_plsvarsel(method, X, y, params, seed)
    if not out["records"]:
        # A plan given by fold_ids, or a deterministic method: no draws input.
        out.pop("records")
    return out


def align_signs(fit: dict) -> dict:
    """Make the largest |weight| of every component positive, as the R adapter does."""
    W = np.asarray(fit["weights_w"], float)
    signs = np.sign(W[np.abs(W).argmax(axis=0), np.arange(W.shape[1])])
    return {
        **fit,
        "weights_w": W * signs,
        "loadings_p": np.asarray(fit["loadings_p"], float) * signs,
        "y_loadings_q": np.asarray(fit["y_loadings_q"], float).reshape(-1) * signs,
    }


def cases(lane):
    """Two profiles per distinct seeded band design of the stochastic lane."""
    designs = sorted({(case.data_seed, case.shape) for case in lane.all_cases()})

    def case(method, role, function, params, reference_params, fields, seed, shape,
             project_native=None):
        return lane.Case(
            f"selection.{method}",
            f"plsVarSel::{function}",
            role,
            params,
            reference_params,
            partial(run, lane, method),
            [(name, name) for name in fields],
            seed,
            shape,
            uses_draws=False,
            deterministic=True,
            reference_id=f"r-plsvarsel-{method.replace('_', '-')}",
            project_native=project_native,
        )

    shaving_fields = (
        "rmse_by_step",
        "components_by_step",
        "retained_counts",
        "best_step",
        "best_rmse",
    )
    t2_fields = (
        "t2_scores",
        "ucl_by_alpha",
        "rmse_train_by_alpha",
        "rmse_by_alpha",
        "components_by_alpha",
        "selected_counts",
        "selected_indices_min_set",
        "best_rmse",
        "min_set_rmse",
    )
    wvc_fields = ("weights_w", "loadings_p", "y_loadings_q", "wvc_scores", "final_scores")
    for index, (seed, shape) in enumerate(designs):
        n = shape[0]
        # Profile A: random CV segments (plsVarSel's default kind), CV components.
        method = FILTERS[index % 4]
        params = {
            "n_components": 2,
            "method": method,
            "prop": 0.2,
            "min_left": 2.0,
            "comp_type": "CV",
            "n_segments": 5,
        }
        yield case("shaving", "Shaving", "shaving", params, params, shaving_fields, seed, shape)
        # Profile B: consecutive segments given as fold_ids, fixed components,
        # min_left as a fraction of the columns.
        method = FILTERS[(index + 2) % 4]
        groups = np.array_split(np.arange(n), 4)
        folds = np.repeat(np.arange(4), [len(g) for g in groups]).tolist()
        params = {
            "n_components": 3,
            "method": method,
            "prop": 0.35,
            "min_left": 0.2,
            "comp_type": "max",
            "n_segments": 4,
        }
        yield case(
            "shaving",
            "Shaving",
            "shaving",
            {**params, "fold_ids": folds},
            {**params, "consecutive": True},
            shaving_fields,
            seed,
            shape,
        )
        for ncomp, alpha, ratio in [(3, [0.2, 0.05], 0.75), (5, [0.3, 0.15, 0.1], 0.7)]:
            params = {"n_components": ncomp, "alpha_thresholds": alpha, "ratio": ratio}
            yield case("t2", "T2", "T2_pls", params, params, t2_fields, seed, shape)
        for ncomp, normalize, threshold in [(1, False, 0.6), (2, True, 0.4)]:
            params = {"n_components": ncomp, "normalize": normalize, "threshold": threshold}
            yield case(
                "wvc_threshold",
                "WVCThreshold",
                "WVC_pls(threshold)",
                params,
                params,
                wvc_fields,
                seed,
                shape,
                project_native=align_signs,
            )
