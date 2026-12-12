# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""SPA and VIP-SPA against the authors' Successive Projections Algorithm.

The primary reference is spa.m of the authors' gui_spa distribution
(https://www.ele.ita.br/~kawakami/spa/, "previous version" gui_spa.zip, the
.m sources of Araujo et al. 2001 with the Galvao et al. 2008 elimination).
It carries no redistribution license: put spa.m, projections_qr.m and
validation.m from that zip under $N4M_SELECTOR_REFERENCES/gui_spa/ (SHA-256
pinned below). The harness runs it unchanged except for two things done at
run time: the output list of spa.m is extended to expose its phase traces
(spa_ref.m), and display-only functions (waitbar, figure, plot, ...) are
shadowed by no-ops.

VIP-SPA composes R plsVarSel::VIP (kernel PLS, centred, unscaled) on the
calibration rows with the same spa.m on the columns of VIP above the cut.
Secondaries run on their own procedures and are measured only: R
plsVarSel::spa_pls (sub-window permutation analysis), Python auswahl SPA and
VIP_SPA (fixed-length chains scored by PLS cross-validation).
"""

from __future__ import annotations

from functools import partial
from importlib.metadata import version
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
SPA_HEAD = "function [var_sel,var_sel_phase2] = spa(Xcal,ycal,Xval,yval,m_min,m_max,autoscaling)"
SPA_REF_HEAD = (
    "function [var_sel,var_sel_phase2,SEL,PRESS,relev,PRESS_scree,PRESS_crit,"
    "index_decreasing_relev] = spa_ref(Xcal,ycal,Xval,yval,m_min,m_max,autoscaling)"
)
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
)


def _prepare(lane, dst: Path) -> None:
    lane.PINNED.update(PINNED)
    for name in ("projections_qr.m", "validation.m"):
        (dst / name).write_text(lane.external_source(f"gui_spa/{name}"))
    text = lane.external_source("gui_spa/spa.m")
    if not text.startswith(SPA_HEAD):
        raise RuntimeError("unexpected spa.m signature")
    (dst / "spa_ref.m").write_text(text.replace(SPA_HEAD, SPA_REF_HEAD, 1))
    (dst / "waitbar.m").write_text("function h = waitbar(varargin)\n  h = 0;\nend\n")
    for name in DISPLAY:
        (dst / f"{name}.m").write_text(
            f"function varargout = {name}(varargin)\n  varargout = cell(1, nargout);\nend\n"
        )


def _ints(value) -> list[int]:
    return np.atleast_1d(np.asarray(value, int)).tolist()


def run_spa(lane, X, y, params, seed, mask=None):
    request = {
        "validation": params["validation"],
        "m_min": params["m_min"],
        "m_max": params["m_max"],
        "autoscaling": params["autoscaling"],
    }
    if mask is not None:
        request["mask"] = mask
    out = lane.run_octave(
        "run_spa", "spa", X, y, request, seed, prepare=partial(_prepare, lane)
    )
    r = out["result"]
    out["result"] = {
        "selected": _ints(r["selected"]),
        "phase2_indices": _ints(r["selected_phase2"]),
        "chains": np.asarray(r["chains"], float).reshape(-1).tolist(),
        "elimination_order": _ints(r["elimination_order"]),
        "press": np.asarray(r["press"], float).reshape(-1).tolist(),
        "press_scree": np.atleast_1d(np.asarray(r["press_scree"], float)).tolist(),
        "press_critical": [float(r["press_critical"])],
    }
    out.pop("records", None)  # deterministic: no draws reach the native fit
    out["versions"]["source"] = SOURCE
    return out


def run_vip_spa(lane, X, y, params, seed):
    cal = ~np.asarray(params["validation"], bool)
    vip = run_r(
        lane,
        "variable_select",
        "plsVarSel",
        X[cal],
        y[cal],
        {
            "ncomp": params["ncomp"],
            "criterion": "vip",
            "solver": "kernelpls",
            "top_k": 1,
        },
        seed,
    )
    scores = np.asarray(vip["result"]["scores"], float)
    mask = scores > params["vip_threshold"]
    if not mask.any():
        mask[int(np.argmax(scores))] = True
    # The native VIP-SPA caps m_max at the SPA limit on the candidates.
    limit = min(int(cal.sum()) - (2 if cal.all() else 1), int(mask.sum()))
    spa_params = {**params, "m_max": min(params["m_max"], limit) or limit}
    out = run_spa(lane, X, y, spa_params, seed, mask=mask.astype(int).tolist())
    out["result"]["vip_scores"] = scores.tolist()
    out["result"]["vip_mask"] = mask.astype(float).tolist()
    out["versions"].update(vip["versions"])
    out["elapsed_ms"] = [
        a + b for a, b in zip(out.get("elapsed_ms") or [], vip.get("elapsed_ms") or [])
    ]
    return out


def native_view(fit: dict) -> dict:
    """Unevaluated chain lengths are +inf natively and -1 in the reference JSON;
    the phase-2 support is compared as a sorted set (native: chain order)."""
    press = np.asarray(fit.get("press", []), float)
    return {
        **fit,
        "phase2_indices": np.sort(np.asarray(fit.get("phase2_indices", []), float)),
        "press": np.where(np.isinf(press), -1.0, press),
        "press_critical": [
            float(np.asarray(fit.get("press_critical", np.nan)).reshape(-1)[0])
        ],
    }


def run_auswahl_spa(lane, X, y, params, seed):
    try:
        from auswahl import SPA
    except ModuleNotFoundError as exc:
        if exc.name == "auswahl":
            raise lane.SkipCell("Python package absent: auswahl") from exc
        raise
    from sklearn.cross_decomposition import PLSRegression

    model = SPA(
        n_features_to_select=params["top_k"],
        n_cv_folds=params["cv"],
        pls=PLSRegression(
            n_components=params["ncomp"], scale=False, tol=1e-12, max_iter=500
        ),
    ).fit(X, y)
    return {
        "result": {"selected": model.get_support(indices=True)},
        "versions": {p: version(p) for p in ("auswahl", "scikit-learn")},
    }


TRACES = ("chains", "press", "phase2_indices", "press_scree", "press_critical", "elimination_order")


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
                "octave::spa.m",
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
            # m_min 1: the VIP mask may keep a single candidate.
            vip_native = {
                **native,
                "m_min": 1,
                "n_components": ncomp,
                "vip_threshold": 1.0,
            }
            vip_reference = {
                **reference,
                "m_min": 1,
                "ncomp": ncomp,
                "vip_threshold": 1.0,
            }
            yield lane.Case(
                "selection.vip_spa",
                "plsVarSel::VIP+octave::spa.m",
                "VIPSPA",
                vip_native,
                vip_reference,
                partial(run_vip_spa, lane),
                [*traces, ("vip_scores", "vip_scores"), ("vip_mask", "vip_mask")],
                seed,
                (n, p),
                uses_draws=False,
                deterministic=True,
                reference_id="octave-spa-gui-vip",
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
            yield lane.Case(
                "selection.vip_spa",
                "auswahl::VIP_SPA",
                "VIPSPA",
                vip_native,
                {"ncomp": ncomp, "top_k": top_k, "cv": cv, "threshold": 0.3},
                partial(run_auswahl, lane),
                [],
                seed,
                (n, p),
                uses_draws=False,
            )
