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
