# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stock deterministic-selector comparisons for the published selector lane."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np


def run_r(lane, method, package, X, y, params, seed):
    if shutil.which(lane.RSCRIPT) is None:
        raise lane.SkipCell(f"Rscript executable absent: {lane.RSCRIPT}")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        request, x_path, y_path, output = (
            root / name for name in ("request", "x", "y", "out")
        )
        request.write_text(
            json.dumps(
                {
                    "method": method,
                    "package": package,
                    "shape": X.shape,
                    "params": params,
                    "seed": seed,
                    "repeats": lane.TIME_REPEATS,
                }
            )
        )
        X.astype("<f8").tofile(x_path)
        y.astype("<f8").tofile(y_path)
        run = subprocess.run(
            [
                lane.RSCRIPT,
                "--vanilla",
                str(Path(__file__).with_suffix(".R")),
                str(request),
                str(x_path),
                str(y_path),
                str(output),
            ],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if run.returncode == 77:
            raise lane.SkipCell(f"R package absent: {package}")
        if run.returncode:
            raise RuntimeError(run.stderr.strip())
        return json.loads(output.read_text())


def run_auswahl(lane, X, y, params, seed):
    try:
        from auswahl import VIP_SPA
    except ModuleNotFoundError as exc:
        if exc.name == "auswahl":
            raise lane.SkipCell("Python package absent: auswahl") from exc
        raise
    from sklearn.cross_decomposition import PLSRegression

    model = VIP_SPA(
        n_features_to_select=params["top_k"],
        n_cv_folds=params["cv"],
        pls=PLSRegression(
            n_components=params["ncomp"], scale=False, tol=1e-12, max_iter=500
        ),
    ).fit(X, y)
    vip = model.vip.vips_
    return {
        "result": {
            "selected": model.get_support(indices=True),
            "vip_scores": vip,
            "vip_mask": vip > params["threshold"],
        },
        "versions": {
            package: version(package) for package in ("auswahl", "scikit-learn")
        },
    }


def interval_r2(fit: dict) -> dict:
    # See append_metrics_row in the native interval selector for column order.
    return {**fit, "r2": fit["metrics_matrix"][:, 3]}


def cases(lane):
    """Two profiles on each distinct seeded band design in the stochastic lane."""
    designs = sorted({(case.data_seed, case.shape) for case in lane.all_cases()})

    def case(
        method,
        role,
        package,
        function,
        params,
        reference,
        fields=(),
        project_native=None,
    ):
        runner = (
            partial(run_auswahl, lane)
            if package == "auswahl"
            else partial(run_r, lane, method, package)
        )
        identifier = {
            "wvc": "r-plsvarsel-wvc",
            "variable_select": "r-plsvarsel-variable-select",
        }.get(method)
        return lane.Case(
            f"selection.{method}",
            f"{package}::{function}",
            role,
            params,
            reference,
            runner,
            [(name, name) for name in fields],
            seed,
            shape,
            uses_draws=False,
            deterministic=True,
            reference_id=identifier,
            project_native=project_native,
        )

    for seed, shape in designs:
        n, p = shape
        for ncomp, cv, width, top_k, normalize in [
            (1, 3, 5, 2, False),
            (2, 4, 8, 3, True),
        ]:
            folds = (lane.contiguous_folds(n, cv) + 1).tolist()
            width = min(width, p // 2)
            bounds = [
                [start + 1, min(start + width, p)] for start in range(0, p, width)
            ]
            # Keep both the full model and at least one removal in each path.
            min_intervals = min(cv - 1, len(bounds) - 1)
            yield case(
                "bipls",
                "BiPLS",
                "mdatools",
                "ipls(backward)",
                {
                    "n_components": ncomp,
                    "cv": cv,
                    "interval_width": width,
                    "min_intervals": min_intervals,
                },
                {
                    "ncomp": ncomp,
                    "folds": folds,
                    "limits": bounds,
                    "direction": "backward",
                    "iterations": len(bounds) - min_intervals,
                },
                ("intervals", "rmse_path", "removed_intervals", "active_counts"),
            )
            starts = range(0, p - width + 1, ncomp)
            yield case(
                "interval_select",
                "IntervalSelect",
                "mdatools",
                "ipls(forward)",
                {
                    "n_components": ncomp,
                    "cv": cv,
                    "interval_width": width,
                    "interval_step": ncomp,
                },
                {
                    "ncomp": ncomp,
                    "folds": folds,
                    "limits": [[i + 1, i + width] for i in starts],
                    "direction": "forward",
                    "iterations": 1,
                },
                (
                    "intervals",
                    "rmse",
                    "r2",
                    "best_rmse",
                    "best_start",
                    "best_interval_index",
                ),
                project_native=interval_r2,
            )
            fraction = 0.2 if ncomp == 1 else 0.35
            min_features = ncomp + 1
            groups = np.array_split(np.arange(n), cv)
            shaving_folds = np.repeat(
                np.arange(cv), [len(group) for group in groups]
            ).tolist()
            yield case(
                "shaving",
                "Shaving",
                "plsVarSel",
                "shaving",
                {
                    "n_components": ncomp,
                    "cv": cv,
                    "n_steps": cv + 1,
                    "min_features": min_features,
                    "shave_fraction": fraction,
                    "fold_ids": shaving_folds,
                },
                {
                    "ncomp": ncomp,
                    "segments": cv,
                    "min_left": min_features,
                    "prop": fraction,
                },
                ("rmse_by_step", "retained_counts", "best_step", "best_rmse"),
            )
            yield case(
                "spa",
                "SPA",
                "plsVarSel",
                "spa_pls",
                {"n_components": ncomp, "top_k": top_k},
                {
                    "ncomp": ncomp,
                    "replicates": cv,
                    "qv": min(2 * top_k + 1, p),
                    "ratio": 0.8,
                    "threshold": 0.05,
                },
            )
            alpha = [0.2, 0.05] if ncomp == 1 else [0.3, 0.15, 0.1]
            yield case(
                "t2",
                "T2",
                "plsVarSel",
                "T2_pls",
                {
                    "n_components": ncomp + 1,
                    "cv": cv,
                    "min_selected": 5,
                    "alpha_thresholds": alpha,
                },
                {"ncomp": ncomp + 1, "folds": folds, "alpha": alpha},
                (
                    "t2_scores",
                    "ucl_by_alpha",
                    "selected_counts",
                    "rmse_by_alpha",
                    "selected_indices_min_set",
                    "best_rmse",
                    "min_set_rmse",
                ),
            )
            for criterion, function, solver in [
                ("coefficient", "RC", "simpls"),
                ("selectivity_ratio", "SR", "simpls"),
                ("vip", "VIP", "kernelpls"),
            ]:
                yield case(
                    "variable_select",
                    "VariableSelect",
                    "plsVarSel",
                    function,
                    {"n_components": ncomp, "rank_method": criterion, "top_k": top_k},
                    {
                        "ncomp": ncomp,
                        "criterion": criterion,
                        "solver": solver,
                        "top_k": top_k,
                    },
                    ("scores",),
                )
            yield case(
                "vip_spa",
                "VIPSPA",
                "auswahl",
                "VIP_SPA",
                {"n_components": ncomp, "top_k": top_k, "vip_threshold": 0.3},
                {"ncomp": ncomp, "top_k": top_k, "cv": cv, "threshold": 0.3},
                ("vip_scores", "vip_mask"),
            )
            yield case(
                "wvc",
                "WVC",
                "plsVarSel",
                "WVC_pls",
                {"n_components": ncomp, "top_k": top_k, "normalize": normalize},
                {
                    "ncomp": ncomp,
                    "top_k": top_k,
                    "normalize": normalize,
                    "threshold": None,
                },
                (
                    "weights_w",
                    "loadings_p",
                    "y_loadings_q",
                    "wvc_scores",
                    "final_scores",
                ),
            )
            threshold = 0.6 if ncomp == 1 else 0.4
            yield case(
                "wvc_threshold",
                "WVCThreshold",
                "plsVarSel",
                "WVC_pls(threshold)",
                {
                    "n_components": ncomp,
                    "normalize": normalize,
                    "score_threshold": threshold,
                    "threshold_factor": 0,
                    "min_selected": ncomp,
                },
                {"ncomp": ncomp, "normalize": normalize, "threshold": threshold},
                ("final_scores", "mean_score"),
            )
