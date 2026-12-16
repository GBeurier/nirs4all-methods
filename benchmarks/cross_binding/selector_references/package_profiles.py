# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reference calls and draw exchange for auswahl and carsAlgo selector profiles."""

from __future__ import annotations

import os
import shutil
import subprocess
from itertools import pairwise

import numpy as np

from benchmarks.cross_binding.published_references import runtime


class PackageUnavailable(RuntimeError):
    """The published package or its dedicated interpreter is absent."""


def auswahl_interpreter() -> str:
    """Resolve the separate auswahl runtime with its compatible sklearn."""
    interpreter = os.environ.get(
        "N4M_AUSWAHL_PYTHON",
        str(runtime.qualification_root() / "auswahl" / "bin" / "python"),
    )
    if not shutil.which(interpreter):
        raise FileNotFoundError(
            f"auswahl 0.9.0 reference runtime absent: {interpreter}"
        )
    probe = subprocess.run(
        [
            interpreter,
            "-I",
            "-c",
            "from importlib.util import find_spec; raise SystemExit(find_spec('auswahl') is None)",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode == 1 and not probe.stderr:
        raise PackageUnavailable("auswahl is absent from the reference runtime")
    probe.check_returncode()
    return interpreter


def run_auswahl(method: str, x: np.ndarray, y: np.ndarray, params: dict) -> runtime.Run:
    """Map generic selector options to auswahl's stock estimator options."""
    opts = {
        "n_components": params["n_components"],
        "n_cv_folds": params.get("cv", params.get("n_folds", 5)),
        "scale": params.get("scale", params.get("pretreatment", "autoscaling") == "autoscaling"),
        "n_features_to_select": params.get("top_k") or None,
    }
    if method not in {"spa", "vip_spa"}:
        opts["seed"] = params["seed"]
    if method == "cars":
        opts.update(
            n_cars_runs=params["n_cars_runs"],
            n_sample_runs=params["n_sample_runs"],
            fit_samples_ratio=params.get("fit_samples_ratio", 0.9),
        )
    if method in {"random_frog", "irf"}:
        opts.update(
            n_iterations=params["n_iterations"],
            variance_factor=params.get("variance_factor", 0.3),
            acceptance_factor=params.get("acceptance_factor", 0.1),
            subset_expansion_factor=params.get("subset_expansion_factor", 3),
        )
        if method == "irf":
            del opts["n_features_to_select"]
            opts.update(
                n_intervals_to_select=params["n_intervals_to_select"],
                n_initial_intervals=params["initial_intervals"],
                interval_width=params["window_size"],
            )
        else:
            opts["n_initial_features"] = params["initial_size"]
    if method == "vissa":
        opts.update(
            n_submodels=params["n_submodels"],
            ratio_submodel_selection=params["ratio"],
            max_iter=params["max_iter"],
        )
    # The registered cutoff order is NumPy 1.26 scalar indirect quicksort.
    # AVX-512 argsort permutes exact ties differently on capable runners.
    env = os.environ.copy()
    if method in {"random_frog", "vissa", "irf"}:
        disabled = env.get("NPY_DISABLE_CPU_FEATURES", "")
        env["NPY_DISABLE_CPU_FEATURES"] = ",".join(filter(None, (disabled, "AVX512F,AVX512_SKX")))
    return runtime.run_python(
        "auswahl_profiles",
        method,
        {"X": x, "y": y},
        opts,
        interpreter=auswahl_interpreter(),
        env=env,
    )


def run_carsalgo(x: np.ndarray, y: np.ndarray, params: dict) -> runtime.Run:
    """Run CRAN carsAlgo with its own R sampling and per-run reseeding."""
    if not runtime.r_package_available("carsAlgo", "pls"):
        raise ModuleNotFoundError(
            "R carsAlgo or pls is absent from the reference runtime"
        )
    return runtime.run_r("carsalgo_profile", "cars", {"X": x, "y": y}, params)


def draws_from_run(run: runtime.Run) -> list[np.ndarray]:
    """Recover one array per package random call, including empty calls."""
    lengths = run.outputs.get("draw_lengths")
    if lengths is None:
        return []
    raw = run.outputs["draw_values"].ravel()
    offsets = np.concatenate(([0], np.cumsum(lengths.ravel(), dtype=np.int64)))
    if offsets[-1] != len(raw):
        raise ValueError(
            "Reference draw lengths do not account for all recorded values"
        )
    return [raw[a:b] for a, b in pairwise(offsets)]
