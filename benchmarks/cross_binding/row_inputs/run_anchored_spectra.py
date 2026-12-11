# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure EPO and spectral encoding using the public typed SDK routes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.row_inputs.run_row_input_hosts import (
    ENCODING,
    EPO,
    case_document,
    execute,
    file_sha,
    role_params,
    sha,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("core-index", "methods-index", "native-library", "out", "r-home"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("rust-dynamic", "rust-linked"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("r-libs", "revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--fixtures", type=Path, action="append", required=True)
    parser.add_argument(
        "--family", choices=("r", "wasm", "rust-dynamic", "rust-linked"), required=True
    )
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    args.out = args.out.resolve()
    binary = (
        args.methods_index.with_name("n4m.wasm")
        if args.family == "wasm"
        else args.native_library
    )
    binary_sha = file_sha(binary)
    observations = []
    for root in args.fixtures:
        cells = json.loads((root / "manifest.json").read_bytes())["scenarios"]
        for cell in cells:
            method, scenario = cell["method"], cell["scenario"]
            if method not in {EPO, ENCODING}:
                continue
            route = next(
                route for route in cell["routes"] if route["route"] == "methods"
            )
            data = read_record(root, route["dataset"])
            recipe = read_record(root, route["recipe"])
            step = recipe["pipeline"][0]
            params = role_params(method, step["operator"], step["params"])
            output = "spectra" if method == EPO else "component_scores"
            document = case_document(method, scenario, data, params, output, "archived")
            folder = args.out / method / scenario
            started = perf_counter()
            result = execute(document, args.family, folder, args)
            elapsed_ms = (perf_counter() - started) * 1000
            if result["status"] != "ran":
                raise ValueError(f"{method}/{scenario}: {result.get('message')}")
            report = json.loads((folder / "stdout.json").read_text().splitlines()[-1])
            runtime = report["runtime"]
            revision = runtime.get("methods_revision", runtime.get("library_revision"))
            digest = runtime.get(
                "methods_wasm_sha256", runtime.get("native_library_sha256")
            )
            if revision != args.revision or digest != binary_sha:
                raise ValueError(
                    f"{method}/{scenario}: the SDK used a different Methods binary"
                )
            if report["case_sha256"] != result["case_sha256"]:
                raise ValueError(
                    f"{method}/{scenario}: the SDK read a different recipe document"
                )
            measured = result["output"]
            if measured["sample_ids"] != data["evaluate"]["sample_ids"]:
                raise ValueError(f"{method}/{scenario}: held-out sample IDs differ")
            recipe_bytes = json.dumps(
                {"pipeline": document["steps"]}, separators=(",", ":")
            ).encode()
            (folder / "pipeline.json").write_bytes(recipe_bytes)
            observations.append(
                {
                    "method": method,
                    "scenario": scenario,
                    "fixture_sha256": route["dataset"]["sha256"],
                    "output": measured,
                    "elapsed_ms": elapsed_ms,
                    "timing_scope": "CLI process running the SDK calibration and held-out projection recipe",
                    "sdk_execution": {
                        "entry_point": result["api"],
                        "recipe_format": "json",
                        "recipe_sha256": sha(recipe_bytes),
                    },
                }
            )
    write_json(
        args.out / "typed-spectral-runs.json",
        {"library_sha256": binary_sha, "observations": observations},
    )


if __name__ == "__main__":
    main()
