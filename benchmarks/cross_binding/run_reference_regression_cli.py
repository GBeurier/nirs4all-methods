# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the fresh SDK regression fixtures through standalone command-line methods."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from sklearn.model_selection import KFold

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import read_archives, write_json
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_prediction_qualification import (
    materialize_prediction_dataset,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
    sdk_model,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

MODULE = "benchmarks.cross_binding.run_reference_regression_cli"


def direct_reference(arguments: list[str], *, model_factory=sdk_model) -> int:
    """Invoke the independent Python method directly on the command-line inputs."""
    recipe, operands, output = map(Path, arguments)
    learner = json.loads(recipe.read_bytes())
    with np.load(operands, allow_pickle=False) as arrays:
        train, target, query = (arrays[key] for key in ("x_train", "y_train", "x_eval"))
        fit_inputs = {"sample_weight": arrays["sample_weight"]} if "sample_weight" in arrays else {}
        if "x_target" in arrays:
            fit_inputs["X_target"] = arrays["x_target"]
        if learner["operator"].startswith("n4m.roles."):
            fit_inputs.update({key: learner["params"][key] for key in ("blocks", "feature_groups")
                               if key in learner["params"]})
    started = perf_counter()
    model = model_factory(learner)
    values = np.asarray(model.fit(train, target, **fit_inputs).predict(query)).reshape(len(query), -1)
    write_json(output, {"elapsed_ms": (perf_counter() - started) * 1000, "values": values.tolist()})
    return 0


def run_direct_pair(method, params, learner, arrays, profile, revision, **fit_inputs):
    """Execute the two command lines with one materialized set of fit and query rows."""
    train, target, query = (arrays[key] for key in ("x_train", "y_train", "x_eval"))
    with TemporaryDirectory(prefix="methods-cli-") as directory:
        path = Path(directory)
        write_json(path / "reference.json", learner)
        np.savez(path / "operands.npz", **arrays)
        command = [sys.executable, "-m", MODULE, "--reference-worker", str(path / "reference.json"),
                   str(path / "operands.npz"), str(path / "prediction.json")]
        subprocess.run(command, check=True, capture_output=True, timeout=180)
        direct = json.loads((path / "prediction.json").read_bytes())
    actual, native_ms = probe_transform(
        profile["probe"], profile["library_path"], revision, profile["metadata"]["library_version"],
        method, params, train, query, target, None, False, env=profile["env"], threads=1,
        role="predict", sample_weights=arrays.get("sample_weight"), target_domain=arrays.get("x_target"), **fit_inputs,
    )
    return actual, np.asarray(direct["values"]), native_ms, direct["elapsed_ms"]


def run_case(method: str, fixture: dict, native: dict, reference: dict, profile: dict, revision: str,
             verify_folds: bool) -> dict:
    """Check fresh CLI outputs on the same materialized operands as the SDK."""
    scenario = fixture["id"]
    result = {"method": method, "scenario": scenario}
    if native["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{scenario}: the two SDK recipes used different fixtures")
    materialized, _ = materialize_prediction_dataset(scenario, native["dataset"], native["recipe"])
    arrays = prediction_fit_arrays(materialized)
    effective_inputs = prediction_fit_fingerprints(arrays)
    for record in (native, reference):
        if record["run"]["runtime"]["effective_input_sha256"] != effective_inputs:
            raise ValueError(f"{scenario}: CLI and SDK estimators received different operands")
    (expected,) = reference["result"]["outputs"]
    (actual_sdk,) = native["result"]["outputs"]
    ids = native["dataset"]["evaluate"]["sample_ids"]
    if expected["sample_ids"] != ids or actual_sdk["sample_ids"] != ids:
        raise ValueError(f"{scenario}: expected the same held-out sample order")
    splitter, learner = native["recipe"]["pipeline"]
    reference_splitter, reference_learner = reference["recipe"]["pipeline"]
    if splitter != reference_splitter or splitter["operator"] != "sklearn.model_selection.KFold":
        raise ValueError(f"{scenario}: expected the same declared calibration folds")
    if native["recipe"].get("target_domain") != reference["recipe"].get("target_domain"):
        raise ValueError(f"{scenario}: the two estimators declare different target domains")
    if native["recipe"].get("target_domain"):
        arrays["x_target"] = np.asarray(native["dataset"]["target_domain"]["x"], dtype=np.float64)
    params = dict(learner["params"])
    fit_inputs = {}
    for parameter, name in (("blocks", "block_sizes"), ("feature_groups", "feature_groups")):
        if parameter in params:
            fit_inputs[name] = np.asarray(params.pop(parameter))
    actual, oracle, native_ms, reference_ms = run_direct_pair(
        method, params, reference_learner, arrays, profile, revision, **fit_inputs,
    )
    tolerance = fixture["tolerance"]
    checks = {
        "cli_method_vs_cli_reference": reference_parity(actual, oracle, tolerance),
        "cli_reference_vs_sdk_reference": reference_parity(oracle, np.asarray(expected["values"]), tolerance),
        "cli_method_vs_sdk_method": reference_parity(actual, np.asarray(actual_sdk["values"]), tolerance),
    }
    folds = []
    if verify_folds:
        fit_ids = np.asarray(native["dataset"]["fit"]["sample_ids"])
        for train_rows, validation_rows in KFold(**splitter["params"]).split(fit_ids):
            fold_arrays = {"x_train": arrays["x_train"][train_rows], "y_train": arrays["y_train"][train_rows],
                           "x_eval": arrays["x_train"][validation_rows]}
            if "x_target" in arrays:
                fold_arrays["x_target"] = arrays["x_target"]
            left, right, _, _ = run_direct_pair(
                method, params, reference_learner, fold_arrays, profile, revision, **fit_inputs,
            )
            comparison = reference_parity(left, right, tolerance)
            folds.append({"fit_ids": fit_ids[train_rows].tolist(),
                          "validation_ids": fit_ids[validation_rows].tolist(),
                          "input_sha256": prediction_fit_fingerprints(fold_arrays),
                          "relative_rmse": comparison.rmse_rel,
                          "status": "pass" if comparison.ok else "fail"})
    status = "pass" if all(check.ok for check in checks.values()) and all(
        fold["status"] == "pass" for fold in folds
    ) else "fail"
    return {**result, "status": status, "dataset_sha256": native["datasetSha256"],
            "effective_input_sha256": prediction_fit_fingerprints(arrays), "sample_ids": ids,
            "reference_entry_point": reference_learner["operator"],
            "reference_command": [sys.executable, "-m", MODULE, "--reference-worker"],
            "cpp_executable": str(profile["probe"]), "reference_archive_sha256": reference["sha256"],
            "checks": {key: value.rmse_rel for key, value in checks.items()}, "tolerance": tolerance,
            "folds": folds, "cpp_compute_ms": native_ms, "reference_compute_ms": reference_ms}


def main() -> int:
    if sys.argv[1:2] == ["--reference-worker"]:
        return direct_reference(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "core-sdk", "build"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--verify-folds", action="store_true", help="Also compare every declared calibration fold")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    build = identify_build(args.build, "native_c_abi", "dev-release", args.revision)
    index = json.loads((args.source / "index.json").read_bytes())
    cases = [(method, case) for method, entry in sorted(index.items()) for case in entry["cases"]]
    records = read_archives(
        [args.source / case[role] for _, case in cases for role in ("native", "reference")],
        args.core_sdk, args.node,
    )

    def evaluate(item: tuple) -> dict:
        (method, fixture), native, reference = item
        try:
            return run_case(method, fixture, native, reference, build, args.revision, args.verify_folds)
        except (ArithmeticError, KeyError, OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
            reason = error.stderr if isinstance(error, subprocess.CalledProcessError) else str(error)
            return {"method": method, "scenario": fixture["id"], "status": "refused", "reason": str(reason)}

    report = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for record in executor.map(evaluate, zip(cases, records[::2], records[1::2], strict=True)):
            report.append(record)
            print(record["method"], record["scenario"], record["status"], flush=True)
    counts = dict(Counter(record["status"] for record in report))
    write_json(args.out / "summary.json", {
        "counts": counts, "observations": report, "workers": args.workers,
        "timing_host": execution_host(),
        "timing_scope": "Standalone estimator construction, fit and held-out prediction",
    })
    return int(any(status != "pass" for status in counts))


if __name__ == "__main__":
    raise SystemExit(main())
