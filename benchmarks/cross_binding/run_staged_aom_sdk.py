"""Archive and replay staged AOM screening in the public nirs4all.run path."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import dag_ml
import numpy as np
from n4m import library_path

from benchmarks.cross_binding import python_sdk
from benchmarks.cross_binding.pipeline_qualification import (
    SDK_ENGINE,
    collect,
    raw_f64le_sha256,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.run_aom_sdk_qualification import (
    STANDALONE,
    compare,
    prediction,
    preview_entry,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions
from benchmarks.cross_binding.staged_aom_estimator import StagedCampaign, fit_campaign

CONTROLLER = f"{StagedCampaign.__module__}.{StagedCampaign.__name__}"


def execute(ids, x, y, request, query):
    """Call the installed DAG-ML scheduler and the Methods numerical controller."""
    outcome, fitted = fit_campaign(ids, x, y, request)
    return outcome, fitted.predict(query)


def sdk_run(name, data, step):
    dataset = python_sdk.dataset(name, data)
    fit = data["fit"]
    estimator = StagedCampaign(
        step["params"]["request"],
        fit["sample_ids"],
        raw_f64le_sha256(fit["x"]),
        raw_f64le_sha256(fit["y"]),
    )
    StagedCampaign.fitted = None
    result, receipt, elapsed = python_sdk.run([python_sdk.one_fold(dataset), estimator], dataset, random_state=0)
    values = python_sdk.aligned([python_sdk.final_row(result)], data["evaluate"]["sample_ids"]).ravel()
    return (
        StagedCampaign.fitted.outcome_,
        values,
        {
            "engine_receipt": receipt,
            "execution_engine": receipt["engine"],
            "elapsed_ms": elapsed,
        },
    )


def run_recipe(name, data, recipe):
    fit, query = data["fit"], data["evaluate"]
    (step,) = recipe["pipeline"]
    if step["qualification_route"] == "sdk":
        outcome, values, runtime = sdk_run(name, data, step)
        perturbed = {
            **data,
            "evaluate": {
                **query,
                "y": [[128.0 - 8 * value] for (value,) in query["y"]],
            },
        }
        changed, altered, _ = sdk_run(name, perturbed, step)
        if outcome != changed or not np.array_equal(altered, values):
            raise ValueError(
                "Held-out targets affected the candidate selection or predictions"
            )
    else:
        outcome, values = execute(
            fit["sample_ids"],
            np.asarray(fit["x"]),
            np.asarray(fit["y"]).ravel(),
            step["params"]["request"],
            np.asarray(query["x"]),
        )
        runtime = {}
    result = prediction(np.asarray(values).reshape(-1, 1), query)
    result["metrics"]["campaign"] = outcome
    return result, runtime


def case_from_fixture(fixture, native, sdk):
    request = fixture["request"]
    if "method_id" in request:
        method = request["method_id"]
        screening = request["stages"][0]["pls_score_mode"]
        profile = "public-"
    else:
        method = (
            "aom_pop.aom_staged_chain_campaign"
            if len(request["screens"]) > 1
            else "aom_pop.aom_chain_screen_refit"
        )
        screening = request["screens"][0]["policy"]["pls_score_mode"]
        profile = ""
    shape = len(fixture["x"]), len(fixture["x"][0])
    name = f"{profile}{shape[0]}x{shape[1]}-{screening}-v1"
    fit_ids = fixture["calibration_ids"]
    query = np.asarray(fixture["holdout"])
    targets = (0.8 * query[:, 2] - 0.6 * query[:, 3]).astype(np.float32)
    data = {
        "fit": {
            "sample_ids": fit_ids,
            "x": fixture["x"],
            "x_dtype": "float32",
            "y": [[value] for value in fixture["y"]],
        },
        "evaluate": {
            "sample_ids": [f"sample:query-{row}" for row in range(len(query))],
            "x": fixture["holdout"],
            "x_dtype": "float32",
            "y": targets[:, None].tolist(),
        },
    }
    runs = []
    for role, route in (("reference", STANDALONE), ("binding", "sdk")):
        recipe = {
            "language": "Python",
            "engine": SDK_ENGINE,
            "compute_dtype": "float64",
            "pipeline": [
                {
                    "id": "learner",
                    "method": method,
                    "operator": CONTROLLER
                    if route == "sdk"
                    else "dag_ml.execute_staged_selection_json",
                    "params": {"request": request},
                    "qualification_route": route,
                }
            ],
        }
        result, runtime = run_recipe(name, data, recipe)
        expected = {
            key: value for key, value in fixture["outcome"].items() if key != "model"
        }
        if result["metrics"]["campaign"] != expected:
            raise ValueError(
                "Candidate decisions differ from the qualified original campaign"
            )
        np.testing.assert_array_equal(
            np.asarray(result["outputs"][0]["values"]).ravel(), fixture["predictions"]
        )
        runs.append(
            {
                **result,
                "id": f"python-{role}",
                "role": role,
                "mode": "in-n4a",
                "recipe": recipe,
                "runtime": {
                    **native,
                    **(sdk if route == "sdk" else {}),
                    **runtime,
                    "entrypoint": "nirs4all.run"
                    if route == "sdk"
                    else "dag_ml.execute_staged_selection_json",
                    "operator": recipe["pipeline"][0]["operator"],
                    "evidence_basis": STANDALONE,
                },
            }
        )
    reference, binding = runs
    return method, {
        "id": name,
        "inputs": data,
        "runs": runs,
        "comparisons": [compare(binding, reference, 1e-12, STANDALONE)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dag-source", type=Path, required=True)
    parser.add_argument("--dag-examples", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--fixtures", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay", type=Path, nargs="+")
    options = parser.parse_args()
    sys.path.insert(0, str(options.dag_examples.resolve()))
    if options.replay:
        for archive in options.replay:
            evidence = read_archive(archive, options.core_sdk, options.node)
            result, _ = run_recipe(
                evidence["run"]["scenario"], evidence["dataset"], evidence["recipe"]
            )
            if result != evidence["result"]:
                raise ValueError(f"{archive}: replay differs from saved result")
        print(json.dumps({"replayed": len(options.replay), "status": "pass"}))
        return
    if options.fixtures is None or options.out is None:
        parser.error("--fixtures and --out are required for collection")
    native, sdk = runtime_versions(Path(library_path()).resolve())
    extension = Path(dag_ml._dag_ml.__file__).resolve()
    native.update(
        dag_version=version("dag-ml"),
        dag_git_commit=subprocess.check_output(
            ["git", "-C", str(options.dag_source), "rev-parse", "HEAD"], text=True
        ).strip(),
        dag_binding_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
    )
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    cases_by_method = {}
    for fixture in json.loads(options.fixtures.read_text(encoding="utf-8")):
        method, case = case_from_fixture(fixture, native, sdk)
        cases_by_method.setdefault(method, []).append(case)
    options.out.mkdir(parents=True, exist_ok=False)
    preview = {}
    for method, cases in cases_by_method.items():
        collect(
            {"method_id": method, "cases": cases},
            "learner",
            options.out / method,
            options.core_sdk,
            options.node,
        )
        preview[method] = preview_entry(method, cases)
        for scenario in preview[method]["scenarios"]:
            scenario["basisNote"] = (
                "The standalone DAG and Methods route controls the same original selection "
                "executed by nirs4all.run. Both routes use the archived calibration FoldSet."
            )
    write_json(options.out / "index.json", preview)


if __name__ == "__main__":
    main()
