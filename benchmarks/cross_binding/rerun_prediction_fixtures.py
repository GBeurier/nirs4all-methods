# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the archived Python regression pairs on their original inputs through DAG-ML."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import collect, read_archives, write_json
from benchmarks.cross_binding.qualify_predict import REFERENCE_TOLERANCE, reference_parity
from benchmarks.cross_binding.run_prediction_qualification import sdk_predictions
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

TIMING_SCOPE = "One nirs4all.run call including CV, calibration refit and prediction"
PYTHON_PREFIXES = (
    "sklearn.", "sklearn_reference.", "numpy_reference.", "scipy.", "ikpls_reference.",
    "mbpls_reference.", "tensorly_reference.", "diplslib.",
)


def supports_recipe(path: Path) -> bool:
    with ZipFile(path) as archive:
        recipe = json.loads(archive.read("recipe.json"))
    pipeline = recipe.get("pipeline", ())
    return (
        recipe.get("language") == "Python"
        and recipe.get("compute_dtype") == "float64"
        and len(pipeline) == 2
        and pipeline[0].get("operator") == "sklearn.model_selection.KFold"
    )


def measure_pair(method, scenario, records, runtime, archive_directory):
    binding, reference = records
    if (
        binding["datasetSha256"] != reference["datasetSha256"]
        or any(
            (rec["run"]["method"], rec["run"]["scenario"], rec["run"]["role"])
            != (method, scenario, role)
            for rec, role in zip(records, ("binding", "reference"), strict=True)
        )
    ):
        raise ValueError("Archived operands identify different data, scope or roles")
    inputs = binding["dataset"]
    archive_directory.mkdir(parents=True)
    runs = []
    for record in records:
        run = record["run"]
        recipe = {**record["recipe"], "engine": "dag-ml"}
        archive_path = archive_directory / f"{run['role']}.n4a"
        result = sdk_predictions(scenario, inputs, recipe, sdk_archive_path=archive_path)
        measured = {
            **runtime,
            "fixture_dataset_sha256": binding["datasetSha256"],
            "fixture_archive_sha256": record["sha256"],
            "source_recipe_engine": record["recipe"]["engine"],
            "engine_receipt": result.pop("engine_receipt"),
            "sdk_execution": {**result.pop("sdk_execution"), "archive_file": archive_path.name},
            "elapsed_ms": result.pop("elapsed_ms"),
            "timing_scope": TIMING_SCOPE,
        }
        runs.append({
            **result,
            "id": f"python-{run['role']}",
            "mode": "in-n4a",
            "role": run["role"],
            "recipe": recipe,
            "runtime": measured,
        })
    actual, expected = (np.asarray(run["outputs"][0]["values"]) for run in runs)
    comparison = reference_parity(actual, expected, REFERENCE_TOLERANCE)
    delta = {
        "left": runs[0]["id"],
        "right": runs[1]["id"],
        "metric": "rmse_rel",
        "value": comparison.rmse_rel,
        "max_absolute_difference": float(np.max(np.abs(actual - expected))),
        "tolerance": REFERENCE_TOLERANCE,
        "status": "pass" if comparison.ok else "fail",
    }
    return {"id": scenario, "inputs": inputs, "runs": runs, "comparisons": [delta]}


def summarize(cases):
    passing = [case for case in cases if case["comparisons"][0]["status"] == "pass"]
    if not passing:
        return None
    binding_ms = mean(case["runs"][0]["runtime"]["elapsed_ms"] for case in passing)
    reference_ms = mean(case["runs"][1]["runtime"]["elapsed_ms"] for case in passing)
    return {
        "paired_cases": [case["id"] for case in passing],
        "mean_binding_ms": binding_ms,
        "mean_reference_ms": reference_ms,
        "reference_over_binding": reference_ms / binding_ms,
        "mean_relative_rmse": mean(case["comparisons"][0]["value"] for case in passing),
        "max_absolute_difference": max(
            case["comparisons"][0]["max_absolute_difference"] for case in passing
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    index = json.loads((args.preview / "index.json").read_bytes())
    native, sdk = runtime_versions(Path(os.environ["N4M_LIB_PATH"]))
    runtime = {
        **native,
        **sdk,
        "engine": "dag-ml",
        "dag_ml": version("dag-ml"),
        "qualification_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "timing_host": execution_host(),
        "threads": dict.fromkeys(("openmp", "openblas", "mkl", "rayon"), 1),
    }
    if any(os.getenv(name) != "1" for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"
    )):
        parser.error("Set the four numeric execution thread limits to one before starting")
    observations = []
    timing = {}
    for method in sorted(args.method or (key for key in index if key.startswith("models."))):
        planned = []
        for case in index[method]["cases"]:
            if case["id"].endswith("-matched-routes"):
                continue
            paths = [args.preview / case[key] for key in ("native", "reference")]
            if all(supports_recipe(path) for path in paths):
                planned.append((case["id"], paths))
        cases = []
        for start in range(0, len(planned), 8):
            chunk = planned[start:start + 8]
            records = read_archives([path for _, paths in chunk for path in paths], args.core_sdk, args.node)
            for offset, (scenario, _) in enumerate(chunk):
                pair = records[2 * offset:2 * offset + 2]
                reference = pair[1]
                identity = {"method": method, "scenario": scenario}
                symbol = reference["recipe"]["pipeline"][-1].get("operator", "")
                if not symbol.startswith(PYTHON_PREFIXES):
                    observations.append({
                        **identity,
                        "status": "requires_reference_host",
                        "reason": f"Reference operator {symbol} requires its own reference lane",
                    })
                    continue
                try:
                    case = measure_pair(method, scenario, pair, runtime,
                                        args.out / "sdk-archives" / method / scenario)
                except (ArithmeticError, ImportError, KeyError, RuntimeError, TypeError, ValueError) as error:
                    observations.append({
                        **identity, "status": "refused",
                        "reason": f"{type(error).__name__}: {error}",
                    })
                    continue
                cases.append(case)
                observations.append({**identity, **case["comparisons"][0]})
        if cases:
            collect({"method_id": method, "cases": cases}, "learner", args.out / method,
                    args.core_sdk, args.node)
            timing[method] = summarize(cases)
        if planned:
            print(method, len(cases), "/", len(planned), flush=True)
            write_json(args.out / "summary.json", {
                "runtime": runtime,
                "counts": dict(Counter(row["status"] for row in observations)),
                "observations": observations,
                "paired_timing": timing,
            })
    return int(any(row["status"] in {"fail", "refused"} for row in observations))


if __name__ == "__main__":
    raise SystemExit(main())
