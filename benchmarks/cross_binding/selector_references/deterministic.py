# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stock deterministic-selector comparisons for the published selector lane."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.published_references import runtime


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


def run_auswahl(lane, X, y, params, seed, *, operation="vip_spa"):
    # auswahl 0.9.0 calls the scikit-learn 1.4 estimator validation API.
    configured = os.environ.get("N4M_AUSWAHL_PYTHON")
    interpreter = configured or runtime.qualification_root() / "auswahl" / "bin" / "python"
    if not shutil.which(interpreter):
        raise lane.SkipCell(f"auswahl 0.9.0 reference interpreter absent: {interpreter}")
    run = runtime.run_python(
        "run_auswahl", operation, {"X": X, "y": y}, params, interpreter=interpreter
    )
    result = {name: values.ravel() for name, values in run.outputs.items()}
    result["selected"] = result["selected"].astype(np.int64)
    return {"result": result, "versions": run.versions}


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
        for ncomp, cv, width, top_k, normalize in [
            (1, 3, 5, 2, False),
            (2, 4, 8, 3, True),
        ]:
            # biPLS, iPLS and siPLS run against the iToolbox in itoolbox.py.
            # Shaving, T2 and thresholded WVC run in plsvarsel_selectors.py.
            # SPA and VIP-SPA run against the authors' spa.m in spa.py.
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
