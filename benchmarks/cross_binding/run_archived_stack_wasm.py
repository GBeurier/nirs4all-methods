# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce the portable stack schedules through the DAG-ML and Methods WASM SDKs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.pipeline_qualification import read_archives, write_json
from benchmarks.cross_binding.run_archived_stack_dag import (
    METHODS,
    compare_stack_outputs,
    digest,
    process_json,
    seal_stack_rows,
)
from benchmarks.cross_binding.stack_host_evidence import stack_recordings
from benchmarks.cross_binding.stack_sdk_evidence import TOLERANCE

DRIVER = Path(__file__).with_name("qualification_drivers") / "archived_stack_wasm.mjs"


def plan_for(recordings, method, case_id):
    paths = recordings.get((method, case_id), ())
    if len(paths) != 1:
        raise ValueError(
            f"{method}/{case_id}: expected one sealed host stack schedule, found {len(paths)}"
        )
    return paths[0]


def execute(args, folder, archive, campaigns, tolerance):
    workload = folder / "workload.json"
    dataset = archive["dataset"]
    write_json(workload, {"dataset": dataset, "campaigns": campaigns})
    result = process_json(
        [
            args.node,
            DRIVER,
            args.dag_wasm.resolve(),
            args.methods_wasm.resolve(),
            workload,
        ]
    )
    observations = result["observations"]
    if len(observations) != len(campaigns) or any(
        row["sample_ids"] != plan["prediction_sample_ids"]
        for row, plan in zip(observations, campaigns, strict=True)
    ):
        raise ValueError("The WASM stack returned a different prediction partition")
    final = observations[-1]
    if final["sample_ids"] != dataset["evaluate"]["sample_ids"]:
        raise ValueError("The WASM refit returned a different evaluation cohort")
    matrices = {
        key: final["values"]
        for key in ("prediction", "heldout_prediction", "heldout_response_values")
    }
    matrices["oof_base_predictions"] = final["calibration"]
    if len(observations) > 1:
        placed = {}
        for observed in observations[:-1]:
            for sid, row in zip(
                observed["sample_ids"], observed["values"], strict=True
            ):
                if sid in placed:
                    raise ValueError(
                        f"{sid}: WASM produced more than one out-of-fold prediction"
                    )
                placed[sid] = row
        if placed.keys() != set(dataset["fit"]["sample_ids"]):
            raise ValueError(
                "WASM out-of-fold predictions cover a different calibration cohort"
            )
        matrices["oof_prediction"] = [
            placed[sid] for sid in dataset["fit"]["sample_ids"]
        ]
    outputs, error = compare_stack_outputs(archive, matrices, tolerance)
    runtime = {
        key: result[key] for key in ("revision", "methods_version", "sdk_version")
    }
    replayed = [
        {**plan, "meta_alpha": observed["meta_alpha"]}
        if "meta_search" in plan
        else plan
        for plan, observed in zip(campaigns, observations, strict=True)
    ]
    return outputs, runtime, error, replayed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preview", "out", "core-sdk", "dag-wasm", "methods-wasm"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument(
        "--plans",
        type=Path,
        required=True,
        action="append",
        help="Cold-replayed native host recordings",
    )
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--case", action="append")
    parser.add_argument("--node", default="node")
    parser.add_argument("--standalone", action="store_true", help="Run the raw WASM bindings without sealing a pipeline")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    catalog = json.loads((args.preview / "index.json").read_bytes())
    cases = [
        (method, case)
        for method in dict.fromkeys(args.method or METHODS)
        for case in catalog[method]["cases"]
        if not args.case or case["id"] in args.case
    ]
    if not cases or args.case and set(args.case) != {case["id"] for _, case in cases}:
        parser.error("Select existing stack SDK scenarios")
    primary = read_archives(
        [args.preview / case["native"] for _, case in cases], args.core_sdk, args.node
    )
    recordings = stack_recordings(args.plans)
    plans = read_archives(
        [plan_for(recordings, method, case["id"]) for method, case in cases],
        args.core_sdk,
        args.node,
    )
    wasm_identity = {
        "methodsWasmSha256": digest(args.methods_wasm / "n4m.wasm"),
        "dagWasmSha256": digest(args.dag_wasm / "dag_ml_wasm_bg.wasm"),
        "dagControllerSha256": digest(args.dag_wasm / "n4m_controller.mjs"),
    }
    rows = []
    for (method, case), archive, host in zip(cases, primary, plans, strict=True):
        run = host["run"]
        source = archive["run"]["runtime"]
        if (
            (run["method"], run["scenario"], run["role"], run["mode"])
            != (method, case["id"], "binding", "in-n4a")
            or run["runtime"]["input_archive_sha256"] != archive["sha256"]
            or run["runtime"]["cold_replay"] is not True
            or host["datasetSha256"] != archive["datasetSha256"]
            or host["recipe"]["pipeline"] != archive["recipe"]["pipeline"]
        ):
            raise ValueError(
                f"{case['id']}: the reusable stack schedule has different inputs or tested nodes"
            )
        tolerance = case.get("tolerance", TOLERANCE)
        campaigns = host["recipe"]["dag_campaigns"]
        with TemporaryDirectory(prefix="stack-wasm-") as work:
            outputs, runtime, delta, campaigns = execute(
                args, Path(work), archive, campaigns, tolerance
            )
        if (runtime["revision"], runtime["methods_version"]) != (
            source["library_revision"],
            source["methods_version"],
        ):
            raise ValueError(
                f"{case['id']}: the WASM Methods release differs from the archived baseline"
            )
        recipe = {
            **archive["recipe"],
            "language": "JavaScript",
            "engine": "dag-ml",
            "dag_campaigns": campaigns,
        }
        entrypoint = (
            "execute_nested_response_stack_selection_json"
            if len(campaigns[-1]["response_names"]) > 1
            else "execute_nested_stack_selection_json"
        )
        evidence = {
            "id": "dag-stack-wasm",
            "role": "binding",
            "mode": "out-n4a" if args.standalone else "in-n4a",
            "recipe": recipe,
            "outputs": outputs,
            "runtime": {
                **runtime,
                **wasm_identity,
                "host": "wasm",
                "sdk": "dag-ml",
                "entrypoint": entrypoint,
                "plan_archive_sha256": host["sha256"],
                "input_archive_sha256": archive["sha256"],
                "library_revision": runtime["revision"],
                **({} if args.standalone else {"cold_replay": True}),
            },
        }
        rows.append(
            (
                method,
                {
                    "id": case["id"],
                    "inputs": archive["dataset"],
                    "runs": [evidence],
                    "comparisons": [
                        {
                            "tolerance": tolerance,
                            "max_abs_errors": delta,
                            "status": "pass",
                        }
                    ],
                },
            )
        )
        print(case["id"], delta, flush=True)
    if args.standalone:
        args.out.mkdir()
        write_json(args.out / "standalone-stacks.json", rows)
        return
    with TemporaryDirectory(prefix="stack-wasm-evidence-", dir=args.out.parent) as work:
        ready = Path(work) / "ready"
        for sealed in seal_stack_rows(rows, ready, args.core_sdk, args.node):
            with TemporaryDirectory(prefix="stack-wasm-cold-") as replay:
                outputs, runtime, _, campaigns = execute(
                    args, Path(replay), sealed, sealed["recipe"]["dag_campaigns"], 0
                )
            if (
                outputs != sealed["result"]["outputs"]
                or campaigns != sealed["recipe"]["dag_campaigns"]
                or any(
                    sealed["run"]["runtime"][field] != value
                    for field, value in runtime.items()
                )
            ):
                raise ValueError(
                    f"{sealed['run']['scenario']}: the WASM stack did not reproduce its sealed results"
                )
        ready.rename(args.out)


if __name__ == "__main__":
    main()
