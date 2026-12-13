# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stock siPLS from iToolbox and compatible mdatools iPLS case designs.

The authors' MATLAB iToolbox (Nørgaard et al., github.com/ucph-chemometrics/
iToolbox at commit 6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba) has no licence
file, so it is never redistributed: copy its ``iToolbox/*.m`` files into
``$N4M_SELECTOR_REFERENCES/itoolbox/`` and the runner checks each file against
the SHA-256 pinned below before running it under Octave.
"""

from __future__ import annotations

import hashlib
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.selector_references import deterministic

COMMIT = "6ee2d3f0d3277b031c4d26fa2188aa2ad2ca32ba"
SOURCE = f"Nørgaard iToolbox (github.com/ucph-chemometrics/iToolbox@{COMMIT[:12]})"
PINNED = {
    "sipls.m": "9e03da2d498c1da1c85add513de711a96cea833a6ce2743c157abf9ba3d7623a",
    "sub_pls_val.m": "0ca9cf18dac0f5972d94a24f88dd104da03bdb72cf1ea78692e8b7efdb71feb2",
    "sub_pls.m": "50a23df664d7ac4e0be992e22d513cf2a3317b8c206ea147269b9a794d8c71b6",
    "sub_pls_pre.m": "9dafed0d8ad0f6e3a91db74e47d4a93ab875ee211fc4afc5a91ccce7faed1910",
}


def _source(lane, name: str) -> bytes:
    path = lane.EXTERNAL / "itoolbox" / name
    if not path.exists():
        raise lane.SkipCell(f"itoolbox/{name} not found under {lane.EXTERNAL}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINNED[name]:
        raise RuntimeError(f"{path} does not match its pinned SHA-256")
    return data


def _prepare(lane, dst: Path) -> None:
    for name in PINNED:
        (dst / name).write_bytes(_source(lane, name))

def run_itoolbox(lane, X, y, params, seed):
    out = lane.run_octave(
        "run_itoolbox", "itoolbox", X, y, params, seed, prepare=partial(_prepare, lane)
    )
    out.pop("records")  # deterministic: no draws reach the native fit
    res = out["result"]
    bounds = np.atleast_2d(np.asarray(res["allint"], int))
    winner = np.atleast_1d(np.asarray(res["minComb"], int)) - 1
    out["result"] = {
        "selected": [c for i in winner for c in range(bounds[i, 1] - 1, bounds[i, 2])],
        "best_combination": winner,
        "candidate_interval_indices": np.asarray(res["IntComb"], int).ravel() - 1,
        "best_rmse": res["minRMSE"][0],
        "best_components": res["minPLSC"][0],
    }
    out["details"] = res
    out["versions"]["source"] = SOURCE
    out["versions"]["iToolbox"] = COMMIT
    return out


def _sipls_best(fit: dict) -> dict:
    """The native winner's RMSECV and component count, as sipls's first table row."""
    best = int(np.asarray(fit["best_combination_index"]).reshape(-1)[0])
    return {
        **fit,
        "best_combination": np.asarray(fit["candidate_interval_indices"]).reshape(np.asarray(fit["rmse_by_combination"]).size, -1)[best],
        "best_rmse": [np.asarray(fit["rmse_by_combination"]).reshape(-1)[best]],
        "best_components": [
            np.asarray(fit["components_by_combination"]).reshape(-1)[best]
        ],
    }


def equal_intervals(p: int, k: int) -> list[tuple[int, int]]:
    """iToolbox equidistant intervals: the p mod k first ones take one more column."""
    size, extra = divmod(p, k)
    bounds, start = [], 0
    for i in range(k):
        width = size + (i < extra)
        bounds.append((start, width))
        start += width
    return bounds


def cases(lane):
    """Two profiles on each distinct seeded band design of the stochastic lane."""
    designs = sorted({(case.data_seed, case.shape) for case in lane.all_cases()})

    def mdatools(method, role, direction, params, reference):
        """Measured R mdatools 0.15.0 ipls secondary on the same native scope."""
        return lane.Case(
            f"selection.{method}",
            f"mdatools::ipls({direction}) (secondary)",
            role,
            params,
            {"direction": direction, **reference},
            partial(deterministic.run_r, lane, method, "mdatools"),
            [],
            seed,
            shape,
            uses_draws=False,
        )

    def case(method, role, function, params, reference, fields, project_native=None):
        return lane.Case(
            f"selection.{method}",
            f"itoolbox::{function}",
            role,
            params,
            {"fn": function, **reference},
            partial(run_itoolbox, lane),
            [(name, name) for name in fields],
            seed,
            shape,
            uses_draws=False,
            deterministic=True,
            reference_id=f"matlab-itoolbox-{function}",
            project_native=project_native,
        )

    for seed, shape in designs:
        n, p = shape
        # ncomp: the fixed iPLS count; lv: the biPLS/siPLS maximum. The
        # iToolbox first-local-minimum search fails for a maximum of one
        # component (its sign(diff(...)) matrix loses a dimension).
        for ncomp, lv, cv, width, n_int, keep, comb in [
            (1, 2, 3, 5, 5, 1, 2),
            (2, 3, 4, 8, 6, 2, 3),
        ]:
            fold_ids = lane.contiguous_folds(n, cv)
            segments = [(np.flatnonzero(fold_ids == f) + 1).tolist() for f in range(cv)]
            common = {"max_lv": ncomp, "segments": segments}
            native = {"n_components": ncomp, "fold_ids": fold_ids.tolist()}
            searched = {**common, "max_lv": lv}
            native_lv = {**native, "n_components": lv}
            width = min(width, p // 2)
            # Every one-interval model needs at least lv columns.
            n_int = min(n_int, p // lv)
            keep = min(keep, n_int)
            starts = range(0, p - width + 1, ncomp)
            windows = [[s + 1, s + width] for s in starts]
            native_ipls = {**native, "interval_width": width, "interval_step": ncomp}
            yield mdatools(
                "interval_select",
                "IntervalSelect",
                "forward",
                native_ipls,
                {
                    "ncomp": ncomp,
                    "folds": (fold_ids + 1).tolist(),
                    "limits": windows,
                    "iterations": 1,
                },
            )
            native_bipls = {**native_lv, "n_intervals": n_int, "min_intervals": keep}
            # mdatools needs at least one backward iteration.
            if n_int > keep:
                yield mdatools(
                    "bipls",
                    "BiPLS",
                    "backward",
                    native_bipls,
                    {
                        "ncomp": lv,
                        "folds": (fold_ids + 1).tolist(),
                        "limits": [
                            [s + 1, s + w] for s, w in equal_intervals(p, n_int)
                        ],
                        "iterations": n_int - keep,
                    },
                )
            # sipls lists its ten best models, so keep at least ten combinations.
            si_width = max(1, {2: p // 5, 3: p // 7}[comb])
            bounds = [(s, min(si_width, p - s)) for s in range(0, p, si_width)]
            yield case(
                "sipls",
                "SiPLS",
                "sipls",
                {**native_lv, "interval_width": si_width, "combination_size": comb},
                {
                    **searched,
                    "no_of_comb": comb,
                    "intervals": [v for s, w in bounds for v in (s + 1, s + w)],
                },
                (
                    "best_combination",
                    "candidate_interval_indices",
                    "best_rmse",
                    "best_components",
                ),
                project_native=_sipls_best,
            )
