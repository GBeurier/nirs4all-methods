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
    """Qualify the VIP profile with the package's own fitted selector."""
    designs = sorted({(case.data_seed, case.shape) for case in lane.all_cases()})
    for seed, shape in designs:
        for ncomp, top_k in ((1, 2), (2, 3)):
            params = {"n_components": ncomp, "rank_method": "vip", "top_k": top_k}
            yield lane.Case(
                "selection.variable_select", "auswahl::VIP", "VariableSelect", params,
                {"ncomp": ncomp, "top_k": top_k, "cv": 5},
                partial(run_auswahl, lane, operation="vip"),
                [("scores", "scores")], seed, shape,
                uses_draws=False, deterministic=True, reference_id="python-auswahl-vip",
            )
