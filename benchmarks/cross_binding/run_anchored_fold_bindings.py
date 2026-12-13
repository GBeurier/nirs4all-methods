# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run standalone splitter bindings on the campaign's calibration rows."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import splitter_host_routes as hosts
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_splitter_cohort import (
    holdout_fraction,
    host_output,
    r_native_route,
    run_r,
)
from benchmarks.cross_binding.standalone_fold_bindings import ROUTES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixtures",
        "out",
        "library",
        "node",
        "wasm-package",
        "octave-home",
        "octave-package",
        "r-library",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--build", default="dev-release")
    parser.add_argument(
        "--family",
        action="append",
        choices=("python", *(family for family, _ in ROUTES.values())),
    )
    parser.add_argument(
        "--r-sdk", action="store_true", help="Run JSON splitter recipes in the R SDK"
    )
    parser.add_argument("--octave-sdk", type=Path, help="Core MATLAB/Octave SDK root")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    settings = vars(args) | {
        "library": args.library.resolve(strict=True),
        "timeout": 300,
        "node": str(args.node),
        "expect_wasm_sha256": hashlib.sha256(
            (args.wasm_package / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    requests, fixtures, r_jobs = [], {}, []
    for scope in json.loads((args.fixtures / "manifest.json").read_bytes())[
        "scenarios"
    ]:
        if scope["operation"] != "folds":
            continue
        route = next(arm for arm in scope["routes"] if arm["route"] == "methods")
        dataset = read_record(args.fixtures, route["dataset"])
        fit = dataset["fit"]
        step = read_record(args.fixtures, route["recipe"])["pipeline"][0]
        method, scenario = scope["method"], scope["scenario"]
        short = method.rsplit(".", 1)[-1]
        group_by = bool(step.get("group_by"))
        fit = {
            **fit,
            "y": np.asarray(fit["y"], dtype=np.float64).reshape(len(fit["x"]), -1),
        }
        written = hosts.write_inputs(
            args.out / "inputs" / method / scenario, fit, short, groups=group_by
        )
        label = f"{method}/{scenario}"
        requests.append(
            {
                "id": label,
                "method_id": method,
                **written,
                "probe": False,
                "operation": "split",
                "params": hosts.typed_params(short, step["params"]),
                **(
                    {"groups_decimal": [str(g) for g in fit["groups"]]}
                    if group_by
                    else {}
                ),
            }
        )
        fixtures[label] = {
            "method": method,
            "scenario": scenario,
            "fixture_sha256": route["dataset"]["sha256"],
            "sample_ids": fit["sample_ids"],
            "y_cols": written["y_cols"],
        }
        if args.r_sdk:
            params = step["params"]
            if short == "kennard_stone" and "n_train" in params:
                params = {
                    "test_size": holdout_fraction(len(fit["x"]), params["n_train"])
                }
            workflow = r_native_route(short, params)
            node = workflow["recipe"]["pipeline"][0]
            path = args.out / "inputs" / method / scenario / "r.pipeline.json"
            recipe = {
                "kind": node["r_kind"],
                "params": node["r_params"],
                "fold_count": params.get("n_splits", 1),
            }
            write_json(
                path,
                {
                    "pipeline": [
                        {
                            "model": {
                                "class": "r.qualification.splitter",
                                "params": recipe,
                            }
                        }
                    ]
                },
            )
            node.update(workflow="recipe_split", pipeline_source=str(path))
            r_jobs.append((label, dataset, workflow))
    observations = []
    drivers = {**hosts.SPLITTER_DRIVERS, "r": "direct_spectral.R", "python": "direct_spectral.py"}
    for route, (family, role) in {**ROUTES, "python": ("python", "python")}.items():
        if family not in (args.family or ()):
            continue
        try:
            result = hosts.run_family(
                family, settings, args.out, requests, drivers=drivers
            )
        except (OSError, RuntimeError, ValueError) as error:
            observations.extend(
                {
                    **case,
                    "binding_route": route,
                    "status": "error",
                    "reason": str(error),
                }
                for case in fixtures.values()
            )
            continue
        for row in result["cases"]:
            case = fixtures[row["id"]]
            entry = (
                "js-wasm-split-native"
                if family == "js-wasm" and case["y_cols"] > 1
                else role
            )
            if row.get("route", role) != entry:
                continue
            observation = {**case, "binding_route": route, "status": row["status"]}
            if row["status"] == "ok":
                observation.update(
                    output=host_output(case["sample_ids"], row["folds"]),
                    elapsed_ms=row["elapsed_ms"],
                )
            else:
                observation["reason"] = row["reason"]
            observations.append(observation)
    if args.octave_sdk:
        sdk_work = args.out / "octave-sdk"
        sdk_work.mkdir()
        sdk_requests = []
        for request in requests:
            path = args.out / "inputs" / request["id"] / "octave.pipeline.json"
            write_json(
                path,
                {
                    "pipeline": [
                        {
                            "operator": request["method_id"],
                            "params": {"entries": request["params"]},
                        }
                    ]
                },
            )
            sdk_requests.append({**request, "sdk_recipe": str(path)})
        execution = hosts.run_family(
            "octave",
            settings,
            sdk_work,
            sdk_requests,
            extra={"octave_sdk": str(args.octave_sdk)},
        )
        results = {row["id"]: row for row in execution["cases"]}
        for request in sdk_requests:
            case = fixtures[request["id"]]
            raw = results.get(
                request["id"], {"status": "error", "reason": str(execution["process"])}
            )
            row = {
                **case,
                "binding_route": "octave",
                "mode": "sdk",
                "status": raw["status"],
            }
            if raw["status"] == "ok":
                digest = hashlib.sha256(
                    Path(request["sdk_recipe"]).read_bytes()
                ).hexdigest()
                if digest != raw["recipe_sha256"]:
                    raise ValueError(
                        f"{case['scenario']}: the Octave SDK executed different recipe bytes"
                    )
                ids = case["sample_ids"]
                values = np.asarray(raw["fold_ranks"], dtype=np.int64).reshape(
                    len(ids), -1
                )
                output = [
                    {
                        "name": f"fold-{i}",
                        "input_partition": "fit",
                        "sample_ids": ids,
                        "values": ranks.tolist(),
                    }
                    for i, ranks in enumerate(values.T)
                ]
                row.update(
                    output=output,
                    elapsed_ms=raw["elapsed_ms"],
                    timing_scope="Public Octave SDK JSON recipe and fold capture",
                    sdk_execution={
                        "entry_point": "nirs4all.runHostPipeline",
                        "recipe_format": "json",
                        "recipe_sha256": digest,
                    },
                )
            else:
                row["reason"] = raw["reason"]
            observations.append(row)
    if r_jobs:
        library = settings["library"]
        r = {
            "rscript": str(args.octave_home / "bin/Rscript"),
            "env": {
                **os.environ,
                "LD_PRELOAD": str(library),
                "R_LIBS": str(args.r_library),
                "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(library),
            },
        }
        for label, inputs, workflow in r_jobs:
            row = {**fixtures[label], "binding_route": "r", "mode": "sdk"}
            try:
                [run] = run_r(r, inputs, [workflow])["runs"]
                runtime = run["runtime"]
                recipe = Path(workflow["recipe"]["pipeline"][0]["pipeline_source"])
                if (
                    runtime["sdk_execution"]["recipe_sha256"]
                    != hashlib.sha256(recipe.read_bytes()).hexdigest()
                ):
                    raise ValueError(
                        f"{label}: the R SDK executed different recipe bytes"
                    )
                row.update(
                    status="ok",
                    output=run["outputs"],
                    elapsed_ms=runtime["elapsed_ms"],
                    sdk_execution=runtime["sdk_execution"],
                    timing_scope="Public R SDK JSON recipe and fold capture",
                )
            except (
                OSError,
                RuntimeError,
                subprocess.SubprocessError,
                ValueError,
            ) as error:
                row.update(status="error", reason=str(error))
            observations.append(row)
    write_json(
        args.out / "summary.json",
        {"observations": [{**row, "build": args.build} for row in observations]},
    )


if __name__ == "__main__":
    main()
