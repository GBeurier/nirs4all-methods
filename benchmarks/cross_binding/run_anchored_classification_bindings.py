# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure classifier bindings on the declared calibration folds and held-out rows."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.standalone_classification_bindings import (
    OPERATIONS,
    observation,
)


def direct_requests(out, fixture, entry):
    dataset, step, folds = fixture["dataset"], fixture["estimator"], fixture["folds"]
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    y = np.asarray(fit["y"], dtype=np.float64)
    query = np.asarray(evaluate["x"], dtype=np.float32).astype(np.float64)
    cases = [(x[fold["train"]], y[fold["train"]], x[fold["test"]]) for fold in folds]
    cases.append((x, y, query))
    requests = []
    for i, (train, target, test) in enumerate(cases):
        for field in fixture["fields"]:
            cell = {
                "method": fixture["method"],
                "scenario": {
                    "id": f"{fixture['method']}/{fixture['scenario']}/{i}/{field}",
                    "parameters": step["params"],
                },
            }
            request, _ = hosts.write_array_request(
                out, cell, entry, {"X": train, "y": target, "X_eval": test}
            )
            requests.append({**request, "operation": OPERATIONS[field]})
    return requests


def wasm_observation(args, fixture):
    method, scenario = fixture["method"], fixture["scenario"]
    out = args.out / method / scenario
    out.mkdir(parents=True)
    plan, dataset_path = out / "pipeline.json", out / "dataset.json"
    write_json(dataset_path, fixture["dataset"])
    recipe = {
        "language": "JavaScript",
        "inputProfile": "matched-float32-class-codes-v1",
        "pipeline": [
            {"class": f"n4m:{method}", "params": fixture["estimator"]["params"]}
        ],
    }
    write_json(
        plan,
        [
            {
                "id": "wasm",
                "role": "binding",
                "recipe": recipe,
                "calibrationFolds": fixture["folds"],
            }
        ],
    )
    raw = subprocess.check_output(
        (
            args.node,
            Path(__file__).with_name("run_pipeline_qualification.mjs"),
            "--core-sdk",
            args.core_sdk,
            "--methods-sdk",
            args.wasm_package / "index.js",
            "--plan",
            plan,
            "--dataset",
            dataset_path,
            "--method",
            method,
            "--scenario",
            scenario,
            "--operation",
            "classify",
        ),
        timeout=120,
    )
    (out / "result.json").write_bytes(raw)
    [case] = json.loads(raw)["cases"]
    [run] = case["runs"]
    runtime = run["runtime"]
    digest = hashlib.sha256(plan.read_bytes()).hexdigest()
    if (
        runtime["methods_revision"] != args.revision
        or runtime["recipe_sha256"] != digest
        or runtime["methodsWasmSha256"] != args.wasm_sha
    ):
        raise ValueError(f"{method}/{scenario}: WASM used another binary or recipe")
    return {
        "status": "ok",
        "output": [row for row in run["outputs"] if row["name"] in fixture["fields"]],
        "elapsed_ms": runtime["elapsed_ms"],
        "timing_scope": "Core WASM calibration folds, refit and prediction",
        "sdk_execution": {
            "entry_point": runtime["entrypoint"],
            "recipe_format": "json",
            "recipe_sha256": digest,
        },
    }


def rust_observation(args, fixture, linkage, executable):
    out = args.out / f"rust-{linkage}" / fixture["method"] / fixture["scenario"]
    out.mkdir(parents=True)
    path = out / "pipeline.json"
    method = fixture["method"]
    write_json(
        path,
        {
            "recipe": {
                "pipeline": [
                    {"class": f"n4m:{method}", "params": fixture["estimator"]["params"]}
                ]
            },
            "dataset": fixture["dataset"],
            "calibrationFolds": fixture["folds"],
            "fields": [
                field for field in fixture["fields"] if field != "prediction_labels"
            ],
        },
    )
    env = {key: value for key, value in os.environ.items() if key != "N4M_LIBRARY_PATH"}
    raw = subprocess.check_output(
        (executable, "--classification-recipe", path, args.library, args.revision),
        timeout=120,
        env=env,
    )
    (out / "result.json").write_bytes(raw)
    row = json.loads(raw)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        row["core_revision"],
        row["linkage"],
        row["recipe_sha256"],
        row["library_sha256"],
    ) != (args.rust_core_revision, linkage, digest, args.library_sha):
        raise ValueError(
            "Core revision, native linkage, recipe or library digest differs from the requested route"
        )
    return {
        "status": "ok",
        "output": row["outputs"],
        "elapsed_ms": row["elapsed_ms"],
        "timing_scope": "Core Rust calibration folds, refit and prediction",
        "sdk_execution": {
            "entry_point": "nirs4all::N4mRolePipeline::fit_recipe",
            "recipe_format": "json",
            "recipe_sha256": digest,
        },
    }


def sdk_requests(args, fixture, family):
    out = args.out / family / fixture["method"] / fixture["scenario"]
    out.mkdir(parents=True)
    path = out / "pipeline.json"
    step = fixture["estimator"]
    params = step["params"]
    operator = step["method"]
    node = {"class": f"n4m:{operator}"} if family == "r" else {"operator": operator}
    write_json(path, {"pipeline": [{**node, "params": params}]})
    return [
        {
            **request,
            "sdk_recipe": str(path),
            "classes": fixture["dataset"]["classes"],
            **({"sdk_path": str(args.octave_sdk)} if family == "octave" else {}),
        }
        for request in fixture["requests"][family]
    ]


def native_host_results(args, fixtures, available, family, mode):
    settings = vars(args) | {
        "timeout": 300,
        "node": str(args.node),
        "expect_wasm_sha256": args.wasm_sha,
    }
    requests = [r for fixture in fixtures for r in fixture["requests"][family]]
    result = hosts.run_hosts(
        settings,
        args.out / f"work-{mode}-{family}",
        requests,
        [family],
        hosts.terminal_step(available),
    )[family]
    rows = {r["id"]: r for r in result["cases"]}
    for fixture in fixtures:
        base = {key: fixture[key] for key in ("method", "scenario", "fixture_sha256")}
        row = {
            **base,
            "mode": mode,
            "binding_route": family.replace("-", "_"),
            "build": args.build,
        }
        dataset = fixture["dataset"]
        try:
            outputs, elapsed = [], 0.0
            requests = fixture["requests"][family]
            digest = (
                hashlib.sha256(Path(requests[0]["sdk_recipe"]).read_bytes()).hexdigest()
                if mode == "sdk"
                else None
            )
            for request in requests:
                raw = rows.get(request["id"])
                values = hosts.host_output(raw, hosts.output_path(request, family))
                if isinstance(values, str):
                    raise TypeError(values)
                if mode == "sdk" and raw["recipe_sha256"] != digest:
                    raise ValueError("The SDK executed different recipe bytes")
                elapsed += raw["elapsed_ms"]
                if request["id"].split("/")[-2] == str(len(fixture["folds"])):
                    field = request["id"].rsplit("/", 1)[-1]
                    outputs.append(
                        observation(
                            {
                                "name": field,
                                "sample_ids": dataset["evaluate"]["sample_ids"],
                                "classes": dataset["classes"],
                            },
                            values,
                        )
                    )
            row.update(
                status="ok",
                output=outputs,
                elapsed_ms=elapsed,
                timing_scope=f"{mode.upper()} calibration folds, refit separately for each reported field",
            )
            if mode == "sdk":
                api = (
                    "nirs4all::nirs4all_fit_role_recipe"
                    if family == "r"
                    else "nirs4all.runHostPipeline"
                )
                row["sdk_execution"] = {
                    "entry_point": api,
                    "recipe_format": "json",
                    "recipe_sha256": digest,
                }
        except (KeyError, OSError, TypeError, ValueError) as error:
            row.update(status="error", reason=str(error))
        yield row


def main():
    from n4m.roles import manifest

    parser = argparse.ArgumentParser(description=__doc__)
    for path in (
        "fixtures",
        "out",
        "node",
        "library",
        "wasm-package",
        "octave-home",
        "octave-package",
        "r-library",
    ):
        parser.add_argument(f"--{path}", required=True, type=Path)
    for path in ("rust-linked", "rust-dynamic", "core-sdk"):
        parser.add_argument(f"--{path}", type=Path)
    parser.add_argument(
        "--family", action="append", default=[], choices=("python", *hosts.ROUTES.values())
    )
    parser.add_argument(
        "--r-sdk",
        action="store_true",
        help="Use the nirs4all SDK installed in --r-library",
    )
    parser.add_argument("--octave-sdk", type=Path, help="Core MATLAB/Octave SDK root")
    parser.add_argument("--rust-sdk-linked", type=Path)
    parser.add_argument("--rust-sdk-dynamic", type=Path)
    parser.add_argument("--rust-core-revision")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--build", default="dev-release")
    args = parser.parse_args()
    if (args.rust_sdk_linked or args.rust_sdk_dynamic) and not args.rust_core_revision:
        parser.error("The Rust SDK lane requires --rust-core-revision")
    args.library = args.library.resolve(strict=True)
    args.library_sha = hashlib.sha256(args.library.read_bytes()).hexdigest()
    args.wasm_sha = hashlib.sha256(
        (args.wasm_package / "n4m.wasm").read_bytes()
    ).hexdigest()
    args.out.mkdir(parents=True)
    available = {row["method_id"]: row for row in manifest()["methods"]}
    routes = {family: "cli" for family in args.family}
    for family, sdk in (("r", args.r_sdk), ("octave", args.octave_sdk)):
        if sdk:
            if family in routes:
                parser.error(
                    f"Run {family} CLI and SDK with separate output directories"
                )
            routes[family] = "sdk"
    fixtures = []
    for scope in json.loads((args.fixtures / "manifest.json").read_bytes())[
        "scenarios"
    ]:
        if scope["operation"] != "classification":
            continue
        route = next(route for route in scope["routes"] if route["route"] == "methods")
        dataset = read_record(args.fixtures, route["dataset"])
        for partition in ("fit", "evaluate"):
            dataset[partition]["x"] = np.asarray(
                dataset[partition]["x"], dtype=np.float32
            ).tolist()
        cv, estimator = read_record(args.fixtures, route["recipe"])["pipeline"]
        fit = dataset["fit"]
        folds = [
            {"train": train.tolist(), "test": test.tolist()}
            for train, test in StratifiedKFold(**cv["params"]).split(fit["x"], fit["y"])
        ]
        fields = tuple(dict.fromkeys(("prediction_labels", estimator["observation"])))
        fixture = {
            "method": scope["method"],
            "scenario": scope["scenario"],
            "fixture_sha256": route["dataset"]["sha256"],
            "dataset": dataset,
            "estimator": estimator,
            "fields": fields,
            "folds": folds,
        }
        fixture["requests"] = {
            family: direct_requests(
                args.out / "inputs" / family, fixture, available[scope["method"]]
            )
            for family in routes
        }
        for family, mode in routes.items():
            if mode == "sdk":
                fixture["requests"][family] = sdk_requests(args, fixture, family)
        fixtures.append(fixture)
    observations = [
        row
        for family, mode in routes.items()
        for row in native_host_results(args, fixtures, available, family, mode)
    ]
    for fixture in fixtures:
        base = {key: fixture[key] for key in ("method", "scenario", "fixture_sha256")}
        if args.core_sdk:
            row = {
                **base,
                "mode": "sdk",
                "binding_route": "js_wasm",
                "build": "dev-release",
            }
            try:
                row.update(wasm_observation(args, fixture))
            except (KeyError, OSError, subprocess.SubprocessError, ValueError) as error:
                row.update(status="error", reason=str(error))
            observations.append(row)
        for linkage, executable in (
            ("linked", args.rust_sdk_linked),
            ("dynamic", args.rust_sdk_dynamic),
        ):
            if executable:
                row = {
                    **base,
                    "mode": "sdk",
                    "binding_route": f"rust_{linkage}",
                    "build": args.build,
                }
                try:
                    row.update(rust_observation(args, fixture, linkage, executable))
                except (
                    KeyError,
                    OSError,
                    subprocess.SubprocessError,
                    ValueError,
                ) as error:
                    row.update(status="error", reason=str(error))
                observations.append(row)
    write_json(args.out / "summary.json", {"observations": observations})


if __name__ == "__main__":
    main()
