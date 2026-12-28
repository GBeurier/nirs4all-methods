# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the matched splitter pipelines in the Rust SDK on the same fixtures as WASM."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_splitter_cohort import leakage_audit, ranks


def observe(args, item, pipeline, seed, record):
    label = item["id"]
    method, scenario = label.split("/", 1)
    dataset = item["dataset"]
    if read_record(args.fixtures, record) != dataset:
        raise ValueError(f"{label}: Rust request has a different fixture dataset")
    fit = dataset["fit"]
    ids = fit["sample_ids"]
    responses = [row if isinstance(row, list) else [row] for row in fit["y"]]
    splitter = item["splitter"]
    split = {"class": f"n4m:{splitter['method_id']}", "params": splitter["params"]}
    rows = {
        "name": "dataset",
        "sources": [{"name": "spectra"}],
        "sample_ids": ids,
        "targets": list(zip(*responses, strict=True)),
        "target_names": [f"target_{i}" for i in range(len(responses[0]))],
        **({"groups": [str(group) for group in fit["groups"]]} if "groups" in fit else {}),
    }
    path = args.out / method / scenario / "pipeline.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        path,
        {
            "cases": [
                {
                    "id": label,
                    "dataset": {"rows": rows, "matrices": [fit["x"]]},
                    "pipeline": {"pipeline": [{"split": split}, *pipeline]},
                    "random_state": seed,
                }
            ]
        },
    )
    row = {
        "method": method,
        "scenario": scenario,
        "fixture_sha256": record["sha256"],
        "mode": "sdk",
        "binding_route": f"rust_{args.linkage}",
    }
    try:
        raw = subprocess.check_output((args.driver, path, args.library), timeout=90)
        path.with_suffix(".result.json").write_bytes(raw)
        result = json.loads(raw)
        [run] = result["cases"]
        if (result["core_revision"], result["linkage"], run["id"]) != (
            args.core_revision,
            args.linkage,
            label,
        ):
            raise ValueError(
                "Core revision, native linkage or fixture differs from the requested route"
            )
        if run["status"] != "ok":
            raise ValueError(run["reason"])
        output = [
            {
                "name": f"fold-{i}",
                "input_partition": "fit",
                "sample_ids": ids,
                "values": ranks(
                    ids, fold["train_sample_ids"], fold["validation_sample_ids"]
                ),
            }
            for i, fold in enumerate(run["result"]["fold_set"]["folds"])
        ]
        if not leakage_audit(method.removeprefix("splitters."), dataset, output)[
            "passed"
        ]:
            raise ValueError("The Core fold set failed the leakage audit")
        row.update(
            status="ok",
            output=output,
            elapsed_ms=run["elapsed_ms"],
            timing_scope="Core Rust splitter, fold validation and SDK fit",
            sdk_execution={
                "entry_point": "nirs4all::pipeline_workflow::run_pipeline",
                "recipe_format": "json",
                "recipe_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
        )
    except (KeyError, OSError, subprocess.SubprocessError, ValueError) as error:
        row.update(status="error", reason=str(error))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("fixtures", "wasm-requests", "driver", "library", "out"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument("--core-revision", required=True)
    parser.add_argument("--build", default="dev-release")
    parser.add_argument("--linkage", required=True, choices=("linked", "dynamic"))
    args = parser.parse_args()
    args.library = args.library.resolve(strict=True)
    args.out.mkdir(parents=True)
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    records = {
        f"{scope['method']}/{scope['scenario']}": next(
            route["dataset"] for route in scope["routes"] if route["route"] == "methods"
        )
        for scope in manifest["scenarios"]
        if scope["operation"] == "folds"
    }
    observations = []
    requests = sorted(args.wasm_requests.glob("*.request.json"))
    for request in requests:
        batch = json.loads(request.read_bytes())
        for item in batch["cases"]:
            observations.append(
                observe(
                    args,
                    item,
                    batch["pipelines"][item["profile"]],
                    batch["seed"],
                    records[item["id"]],
                )
            )
    if len(observations) != len(records):
        raise ValueError(
            "The Rust and WASM plans do not cover the same declared fold fixtures"
        )
    write_json(
        args.out / "summary.json",
        {"observations": [{**row, "build": args.build} for row in observations]},
    )


if __name__ == "__main__":
    main()
