# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the authors' unchanged two-output SPA in GNU Octave.

The previous gui_spa.zip at https://www.ele.ita.br/~kawakami/spa/ supplies
spa.m, projections_qr.m and validation.m. The harness verifies their hashes
and supplies path shims for plotting and progress displays.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.selector_references.deterministic import (
    run_auswahl,
    run_r,
)

PINNED = {
    "gui_spa/spa.m": "fd33d143035dad5f0a93334b79ea18501321617ee5600fa230f1d0b7e1bdb173",
    "gui_spa/projections_qr.m": "0c0ae9345d51c9bd48e1c0682bcf98ca8216616a28cfcbab9a8bdd22a030e99e",
    "gui_spa/validation.m": "4f33ac897bf907070bc7e927933ae2dcc02f3aed76bdea8fea91572af52fa7ba",
}
SOURCE = "Araujo/Galvao spa.m (gui_spa.zip, sha256 23d40b79...a6e8)"
DISPLAY = (
    "close",
    "figure",
    "plot",
    "hold",
    "grid",
    "xlabel",
    "ylabel",
    "title",
    "legend",
    "waitbar",
)


def _prepare(lane, dst: Path) -> None:
    lane.PINNED.update(PINNED)
    for name in ("spa.m", "projections_qr.m", "validation.m"):
        (dst / name).write_bytes(lane.external_source_bytes(f"gui_spa/{name}"))
    lane.octave_graphics_shims(dst, DISPLAY)


def _ints(value) -> list[int]:
    return np.atleast_1d(np.asarray(value, int)).tolist()


def run_spa(lane, X, y, params, seed):
    out = lane.run_octave(
        "run_spa", "spa", X, y, params, seed, prepare=partial(_prepare, lane)
    )
    result = out["result"]
    out["result"] = {
        "selected": _ints(result["selected"]),
        "phase2_indices": _ints(result["selected_phase2"]),
    }
    out.pop("records", None)
    out["versions"]["source"] = SOURCE
    return out


def native_view(fit: dict) -> dict:
    return {
        **fit,
        "phase2_indices": np.sort(np.asarray(fit.get("phase2_indices", []), float)),
    }


def run_auswahl_spa(lane, X, y, params, seed):
    return run_auswahl(lane, X, y, params, seed, operation="spa")


TRACES = ("phase2_indices",)


def cases(lane):
    """Two profiles per seeded band design: leave-one-out and a validation fold."""
    designs = sorted({(case.data_seed, case.shape) for case in lane.all_cases()})
    for seed, (n, p) in designs:
        for profile, (ncomp, cv) in enumerate([(1, 3), (2, 4)]):
            folds = lane.contiguous_folds(n, cv)
            if profile == 0:
                # Leave-one-out: m_max bounded to keep the N * K * m_max refits short.
                validation = np.zeros(n, int)
                native = {
                    "validation_fold": -1,
                    "m_min": 1,
                    "m_max": min(8, n - 2, p),
                    "autoscaling": False,
                    "elimination": True,
                }
            else:
                validation = (folds == cv - 1).astype(int)
                native = {
                    "validation_fold": cv - 1,
                    "m_min": 2,
                    "m_max": 0,
                    "autoscaling": True,
                    "elimination": True,
                    "fold_ids": folds.tolist(),
                }
            reference = {
                "validation": validation.tolist(),
                "m_min": native["m_min"],
                "m_max": native["m_max"],
                "autoscaling": int(native["autoscaling"]),
            }
            traces = [(name, name) for name in TRACES]
            yield lane.Case(
                "selection.spa",
                "octave::spa.m (stock)",
                "SPA",
                native,
                reference,
                partial(run_spa, lane),
                traces,
                seed,
                (n, p),
                uses_draws=False,
                deterministic=True,
                reference_id="octave-spa-gui",
                project_native=native_view,
            )
            # Measured secondaries on their own procedures (no verdict).
            top_k = 2 + profile
            yield lane.Case(
                "selection.spa",
                "plsVarSel::spa_pls",
                "SPA",
                native,
                {
                    "ncomp": ncomp,
                    "replicates": cv,
                    "qv": min(2 * top_k + 1, p),
                    "ratio": 0.8,
                    "threshold": 0.05,
                },
                partial(run_r, lane, "spa", "plsVarSel"),
                [],
                seed,
                (n, p),
                uses_draws=False,
            )
            yield lane.Case(
                "selection.spa",
                "auswahl::SPA",
                "SPA",
                native,
                {"ncomp": ncomp, "top_k": top_k, "cv": cv},
                partial(run_auswahl_spa, lane),
                [],
                seed,
                (n, p),
                uses_draws=False,
            )
