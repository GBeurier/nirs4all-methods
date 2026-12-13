# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the declared feature-selection fixtures in the language SDKs."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as direct
from benchmarks.cross_binding.method_operations import role_method
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_archived_selection_hosts import (
    native_manifest,
    run_r,
    run_wasm,
)
from benchmarks.cross_binding.selection_host_evidence import expected_inputs, host_steps

ENTRY_POINTS = {
    "r": "nirs4all::nirs4all_fit_role_recipe / nirs4all_preprocess",
    "js_wasm": "nirs4all.N4mRolePipeline.fit / transform",
    "rust_linked": "nirs4all::N4mRolePipeline::fit_recipe_with_inputs / transform",
    "rust_dynamic": "nirs4all::N4mRolePipeline::fit_recipe_with_inputs / transform",
}


def stage(args):
    inventory = native_manifest(args.native_library)
    jobs = {}
    for root in args.fixtures:
        for scope in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            if scope["operation"] != "selection":
                continue
            method, scenario = scope["method"], scope["scenario"]
            route = next(
                route for route in scope["routes"] if route["route"] == "methods"
            )
            step = read_record(root, route["recipe"])["pipeline"][0]
            role = role_method(method, step)
            entry = inventory.get(role, {})
            if "selector" not in entry.get("roles", ()):
                continue
            dataset = read_record(root, route["dataset"])
            for name in ("fit", "evaluate"):
                partition = dataset[name]
                partition["x"] = np.asarray(partition["x"], dtype=np.float32).tolist()
                partition["y"] = (
                    np.asarray(partition["y"], dtype=np.float32)
                    .reshape(len(partition["x"]), -1)
                    .tolist()
                )
            fit = dataset["fit"]
            if entry["inputs"].get("fold_ids", "none") == "none":
                fit.pop("fold_ids", None)
            fold_ids = "fold_ids" in fit
            directory = args.out / method / scenario
            directory.mkdir(parents=True)
            input_path, recipe = directory / "dataset.json", directory / "pipeline.json"
            write_json(input_path, dataset)
            write_json(recipe, {"pipeline": host_steps(role, step["params"])})
            jobs[f"{method}/{scenario}"] = (
                input_path,
                recipe,
                fold_ids,
                dataset,
                route["dataset"]["sha256"],
            )
    return jobs


def rust_results(args, executable, jobs, family):
    env = {key: value for key, value in os.environ.items() if key != "N4M_LIBRARY_PATH"}
    for label, (dataset, recipe, _, _, _) in jobs.items():
        try:
            raw = subprocess.check_output(
                (
                    executable,
                    "--selector",
                    dataset,
                    recipe,
                    args.native_library,
                    args.revision,
                ),
                env=env,
                text=True,
                timeout=120,
                stderr=subprocess.PIPE,
            )
            result = json.loads(raw)
            if (
                result["recipe_sha256"]
                != hashlib.sha256(recipe.read_bytes()).hexdigest()
                or result["dataset_sha256"]
                != hashlib.sha256(dataset.read_bytes()).hexdigest()
                or result["library_sha256"] != args.library_sha
            ):
                raise ValueError(
                    f"{family}: the executed recipe, input or library bytes differ"
                )
            yield {**result, "id": label}
        except subprocess.CalledProcessError as error:
            yield {"id": label, "refusal": error.stderr.strip()}


def observation(args, jobs, result, family):
    method, scenario = result["id"].split("/", 1)
    _, recipe, folds, dataset, digest = jobs[result["id"]]
    row = {
        "method": method,
        "scenario": scenario,
        "fixture_sha256": digest,
        "mode": "sdk",
        "build": args.build,
        "binding_route": family,
    }
    if result.get("refusal"):
        return {**row, "status": "error", "reason": result["refusal"]}
    recipe_sha = hashlib.sha256(recipe.read_bytes()).hexdigest()
    if result["recipe_sha256"] != recipe_sha:
        raise ValueError(f"{result['id']}: the SDK executed different recipe bytes")
    if "effective_input_raw_f64le_sha256" in result:
        expected = expected_inputs(dataset, folds)
        if result["effective_input_raw_f64le_sha256"] != expected["sha256"]:
            raise ValueError(
                f"{result['id']}: the SDK consumed different calibration or query data"
            )
    ids = dataset["evaluate"]["sample_ids"]
    columns = sorted(result["selection_order"])
    values = np.asarray(result["values"], dtype=np.float64).reshape(result["shape"])
    if (
        ids != result["sample_ids"]
        or len(columns) != len(set(columns))
        or not np.array_equal(np.asarray(dataset["evaluate"]["x"])[:, columns], values)
    ):
        raise ValueError(
            f"{result['id']}: the selected columns do not match the returned query spectra"
        )
    return {
        **row,
        "status": "ok",
        "output": {
            "name": "selected-spectra",
            "sample_ids": ids,
            "values": values.tolist(),
            "selected_columns": columns,
        },
        "elapsed_ms": result["elapsed_ms"],
        "timing_scope": "Language SDK role pipeline fit and selected spectra capture",
        "sdk_execution": {
            "entry_point": ENTRY_POINTS[family],
            "recipe_format": "json",
            "recipe_sha256": recipe_sha,
        },
    }


def direct_observations(args, jobs):
    inventory = native_manifest(args.native_library)
    requests = []
    families = ["octave"] if args.octave_sdk else args.cli_family
    mode = "sdk" if args.octave_sdk else "cli"
    for label, (source, recipe, folds, data, digest) in jobs.items():
        steps = json.loads(recipe.read_bytes())["pipeline"]
        selector, terminal = steps
        role = selector["class"].removeprefix("n4m:")
        fit, query = (data[key] for key in ("fit", "evaluate"))
        cell = {
            "method": role,
            "scenario": {"id": label, "parameters": selector["params"]},
        }
        try:
            request, _ = direct.write_array_request(
                args.out / "inputs",
                cell,
                inventory[role],
                {
                    "X": np.asarray(fit["x"]),
                    "y": np.asarray(fit["y"]),
                    "X_eval": np.asarray(query["x"]),
                },
            )
        except (KeyError, ValueError) as error:
            method, scenario = label.split("/", 1)
            for family in families:
                yield {
                    "method": method,
                    "scenario": scenario,
                    "fixture_sha256": digest,
                    "mode": mode,
                    "build": args.build,
                    "binding_route": family.replace("-", "_"),
                    "status": "error",
                    "reason": str(error),
                }
            continue
        if folds:
            request["fit_inputs"] = {"fold_ids": fit["fold_ids"]}
        request["operation"] = "transform"
        if args.octave_sdk:
            target = source.with_name("octave.pipeline.json")
            write_json(
                target,
                {
                    "pipeline": [
                        {
                            "operator": role,
                            "params": {
                                "selector": selector["params"],
                                "terminal": {
                                    "method_id": terminal["class"].removeprefix("n4m:"),
                                    "params": terminal["params"],
                                },
                            },
                        }
                    ]
                },
            )
            request.update(sdk_recipe=str(target), sdk_path=str(args.octave_sdk))
        requests.append(request)
    if not requests:
        return
    settings = vars(args) | {
        "timeout": 300,
        "library": args.native_library,
        "wasm_package": args.methods_sdk.parent,
        "rust_linked": args.cli_rust_linked,
        "rust_dynamic": args.cli_rust_dynamic,
        "expect_wasm_sha256": hashlib.sha256(
            (args.methods_sdk.parent / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    results = direct.run_hosts(
        settings,
        args.out / "direct-results",
        requests,
        families,
        direct.terminal_step(inventory),
    )
    for family, result in results.items():
        records = {row["id"]: row for row in result["cases"]}
        for request in requests:
            method, scenario = request["id"].split("/", 1)
            _, _, _, dataset, digest = jobs[request["id"]]
            row = {
                "method": method,
                "scenario": scenario,
                "fixture_sha256": digest,
                "mode": mode,
                "build": args.build,
                "binding_route": family.replace("-", "_"),
            }
            raw = records.get(request["id"])
            output = direct.host_output(raw, direct.output_path(request, family))
            if isinstance(output, str):
                yield {**row, "status": "error", "reason": output}
                continue
            evaluate = dataset["evaluate"]
            targets = np.asarray(evaluate["x"])
            matches = np.all(targets[:, :, None] == output[:, None, :], axis=0)
            if not np.all(matches.sum(axis=0) == 1):
                yield {
                    **row,
                    "status": "error",
                    "reason": "The held-out values do not identify a unique source column for each selected column.",
                }
                continue
            cols = matches.argmax(axis=0).tolist()
            values = output[:, np.argsort(cols)].tolist()
            row.update(
                status="ok",
                output={
                    "name": "selected-spectra",
                    "sample_ids": evaluate["sample_ids"],
                    "values": values,
                    "selected_columns": sorted(cols),
                },
                elapsed_ms=raw["elapsed_ms"],
                timing_scope="Selector fit and projection through the language binding",
            )
            if args.octave_sdk:
                sha = hashlib.sha256(
                    Path(request["sdk_recipe"]).read_bytes()
                ).hexdigest()
                if sha != raw["recipe_sha256"]:
                    raise ValueError(
                        f"{method}/{scenario}: the Octave SDK executed different recipe bytes"
                    )
                row.update(
                    timing_scope="Public Octave SDK recipe and selected spectra capture",
                    sdk_execution={
                        "entry_point": "nirs4all.runHostPipeline",
                        "recipe_format": "json",
                        "recipe_sha256": sha,
                    },
                )
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, action="append", required=True)
    parser.add_argument("--native-library", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--build", default="dev-release")
    for option in (
        "r-sdk-source",
        "r-library",
        "rscript",
        "wasm-core-sdk",
        "methods-sdk",
        "rust-linked",
        "rust-dynamic",
    ):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--r-sdk-revision")
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--cli-family",
        action="append",
        default=[],
        choices=("python", *direct.ROUTES.values()),
    )
    for option in (
        "cli-rust-linked",
        "cli-rust-dynamic",
        "octave-home",
        "octave-package",
        "octave-sdk",
    ):
        parser.add_argument(f"--{option}", type=Path)
    args = parser.parse_args()
    args.native_library = args.native_library.resolve(strict=True)
    args.library_sha = hashlib.sha256(args.native_library.read_bytes()).hexdigest()
    args.out.mkdir(parents=True)
    jobs = stage(args)
    shared = [(label, *job[:3]) for label, job in jobs.items()]
    results = {}
    if args.r_sdk_source:
        _, results["r"] = run_r(args, shared, args.out)
    if args.wasm_core_sdk:
        runtime, results["js_wasm"] = run_wasm(args, shared, args.out)
        if runtime["methods_revision"] != args.revision:
            raise ValueError("Core WASM loaded a different Methods source revision")
    for family, executable in (
        ("rust_linked", args.rust_linked),
        ("rust_dynamic", args.rust_dynamic),
    ):
        if executable:
            results[family] = list(rust_results(args, executable, jobs, family))
    write_json(args.out / "results.json", results)
    observations = [
        observation(args, jobs, result, family)
        for family, rows in results.items()
        for result in rows
    ]
    if args.cli_family or args.octave_sdk:
        observations.extend(direct_observations(args, jobs))
    write_json(args.out / "summary.json", {"observations": observations})


if __name__ == "__main__":
    main()
