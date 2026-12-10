# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run independent Python regression pairs from input fixtures through the public SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import collect, write_json
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.run_prediction_qualification import sdk_predictions
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

TIMING_SCOPE = "One nirs4all.run call including CV, calibration refit and prediction"
PYTHON_PREFIXES = (
    "sklearn.", "sklearn_reference.", "numpy_reference.", "scipy.", "ikpls_reference.",
    "mbpls_reference.", "tensorly_reference.", "diplslib.",
)


def supports_recipe(recipe: dict) -> bool:
    pipeline = recipe.get("pipeline", ())
    return (
        recipe.get("language") == "Python"
        and recipe.get("compute_dtype") == "float64"
        and len(pipeline) == 2
        and pipeline[0].get("operator") == "sklearn.model_selection.KFold"
    )


def load_fixture(root: Path, fixture: dict) -> tuple[dict, dict]:
    """Load only the shared input data and per-side recipes for a fixture."""
    data = (root / fixture["dataset"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != fixture["dataset_sha256"]:
        raise ValueError(f"{fixture['id']}: dataset bytes differ from the fixture manifest")
    recipes = {role: json.loads((root / fixture[key]).read_bytes())
               for role, key in (("binding", "native"), ("reference", "reference"))}
    if not all(supports_recipe(recipe) for recipe in recipes.values()):
        raise ValueError(f"{fixture['id']}: expected binary64 Python regression recipes")
    if recipes["binding"]["pipeline"][0] != recipes["reference"]["pipeline"][0]:
        raise ValueError(f"{fixture['id']}: different calibration folds")
    return json.loads(data), recipes


def prediction_index(root: Path, reference_route: str = "reference") -> dict:
    """Select regression inputs from the complete campaign manifest or a dedicated index."""
    if not (root / "manifest.json").exists():
        return json.loads((root / "index.json").read_bytes())
    index = {}
    manifest = json.loads((root / "manifest.json").read_bytes())
    for scope in manifest["scenarios"]:
        if scope["operation"] not in (None, "prediction") or not scope["shared_primary_fixture"]:
            continue
        routes = {route["route"]: route for route in scope["routes"]}
        if reference_route not in routes:
            continue
        native, reference = (routes[arm] for arm in ("methods", reference_route))
        if native["dataset"]["sha256"] != reference["dataset"]["sha256"]:
            raise ValueError(f"{scope['scenario']}: {reference_route} uses a different dataset")
        index.setdefault(scope["method"], {"cases": []})["cases"].append({
            "id": scope["scenario"], "dataset": native["dataset"]["path"],
            "dataset_sha256": native["dataset"]["sha256"], "native": native["recipe"]["path"],
            "reference": reference["recipe"]["path"], "tolerance": scope["tolerance"],
        })
    return index


def measure_pair(fixture, inputs, recipes, runtime, archive_directory):
    scenario = fixture["id"]
    archive_directory.mkdir(parents=True)
    runs = []
    for role, source_recipe in recipes.items():
        recipe = {**source_recipe, "engine": "dag-ml"}
        archive_path = archive_directory / f"{role}.n4a"
        result = sdk_predictions(scenario, inputs, recipe, record_refit_inputs=True, sdk_archive_path=archive_path)
        measured = {
            **runtime,
            "fixture_dataset_sha256": fixture["dataset_sha256"],
            "effective_input_sha256": result.pop("effective_input_sha256"),
            "engine_receipt": result.pop("engine_receipt"),
            "sdk_execution": {**result.pop("sdk_execution"), "archive_file": archive_path.name},
            "elapsed_ms": result.pop("elapsed_ms"),
            "timing_scope": TIMING_SCOPE,
        }
        runs.append({
            **result,
            "id": f"python-{role}",
            "mode": "in-n4a",
            "role": role,
            "recipe": recipe,
            "runtime": measured,
        })
    if runs[0]["runtime"]["effective_input_sha256"] != runs[1]["runtime"]["effective_input_sha256"]:
        raise ValueError(f"{scenario}: the two SDK estimators received different operands")
    actual, expected = (np.asarray(run["outputs"][0]["values"]) for run in runs)
    tolerance = fixture["tolerance"]
    comparison = reference_parity(actual, expected, tolerance)
    delta = {
        "left": runs[0]["id"],
        "right": runs[1]["id"],
        "metric": "rmse_rel",
        "value": comparison.rmse_rel,
        "max_absolute_difference": float(np.max(np.abs(actual - expected))),
        "tolerance": tolerance,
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
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--reference-route", default="reference")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    index = prediction_index(args.fixtures, args.reference_route)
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
    fresh_index = {}
    for method in sorted(args.method or index):
        planned = index[method]["cases"]
        cases = []
        for fixture in planned:
            scenario = fixture["id"]
            identity = {"method": method, "scenario": scenario}
            try:
                inputs, recipes = load_fixture(args.fixtures, fixture)
                if recipes["binding"].get("fit_influence"):
                    observations.append({
                        **identity, "status": "requires_weighted_sdk",
                        "reason": "Experimental-unit influence requires the weighted fixture driver",
                    })
                    continue
                symbol = recipes["reference"]["pipeline"][-1]["operator"]
                if symbol == recipes["binding"]["pipeline"][-1]["operator"]:
                    observations.append({
                        **identity, "status": "self_consistency_only",
                        "reason": f"Both recipes use {symbol}",
                    })
                    continue
                if not symbol.startswith(PYTHON_PREFIXES):
                    observations.append({
                        **identity,
                        "status": "requires_reference_host",
                        "reason": f"Reference operator {symbol} requires its own reference lane",
                    })
                    continue
                case = measure_pair(fixture, inputs, recipes, runtime, args.out / "sdk-archives" / method / scenario)
            except (ArithmeticError, AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                observations.append({
                    **identity, "status": "refused",
                    "reason": f"{type(error).__name__}: {error}",
                })
                continue
            cases.append(case)
            observations.append({**identity, **case["comparisons"][0],
                                 "fixture_sha256": fixture["dataset_sha256"],
                                 "elapsed_ms": {run["role"]: run["runtime"]["elapsed_ms"] for run in case["runs"]}})
        if cases:
            collect({"method_id": method, "cases": cases}, "learner", args.out / method,
                    args.core_sdk, args.node)
            comparison_index = json.loads((args.out / method / "comparison-index.json").read_bytes())
            entries = []
            for record in comparison_index["cases"]:
                archives = {run["role"]: run["archive"] for run in record["runs"]}
                (comparison,) = record["comparisons"]
                entries.append({
                    "id": record["id"],
                    "native": f"{method}/{archives['binding']}",
                    "reference": f"{method}/{archives['reference']}",
                    "tolerance": comparison["tolerance"],
                })
            fresh_index[method] = {"cases": entries}
            write_json(args.out / "index.json", fresh_index)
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
