# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure specialized diagnostics in their binding and the public Core SDK."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZipFile

from benchmarks.cross_binding.host_diagnostic_charts import (
    METHODS,
    chart_output,
    read_json,
    workload,
)
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.run_anchored_raw_diagnostics import read_anchors

DRIVER = (
    Path(__file__).with_name("qualification_drivers")
    / "core_wasm_diagnostic_charts.mjs"
)


def observe(args, row, job, mode, times, anchors):
    method, scenario = row["method"], row["id"]
    digest = job["dataset"]["fingerprint"]
    base = {
        "method": method,
        "scenario": scenario,
        "fixture_sha256": digest,
        "mode": mode,
        "binding_route": args.family,
        "build": args.build,
    }
    if "error" in row:
        return {**base, "status": "error", "reason": row["error"].splitlines()[0]}
    template = anchors[method, scenario, digest][mode]
    result = {
        **base,
        "status": "ok",
        "output": chart_output(row["outputs"], template, job["ids"]),
        "elapsed_ms": times[method, scenario],
        "timing_scope": "Direct Methods binding diagnostic"
        if mode == "cli"
        else "Public Core SDK diagnostic recipe",
    }
    if mode == "sdk":
        archive = args.out / "initial-archives" / f"{scenario}.n4a"
        if hashlib.sha256(archive.read_bytes()).hexdigest() != row["archive_sha256"]:
            raise ValueError(f"{method}/{scenario}: the SDK archive bytes differ")
        with ZipFile(archive) as package:
            recipe = package.read("recipe/dsl.json")
        if recipe != job["dsl"].encode():
            raise ValueError(f"{method}/{scenario}: the SDK sealed a different recipe")
        result["sdk_execution"] = {
            "entry_point": "nirs4all.runProcedureCharts"
            if args.family == "js_wasm"
            else "nirs4all::run_procedure_charts_with_host",
            "recipe_format": "json",
            "recipe_sha256": hashlib.sha256(recipe).hexdigest(),
        }
    elif row["input_sha256"] != job["sha"]:
        raise ValueError(
            f"{method}/{scenario}: the binding received different input bytes"
        )
    if args.family != "js_wasm" and row.get("library_sha256") != args.library_sha:
        raise ValueError(
            f"{method}/{scenario}: the Rust chart loaded different Methods bytes"
        )
    if (
        args.family != "js_wasm"
        and mode == "sdk"
        and row["linkage"] != args.family.removeprefix("rust_")
    ):
        raise ValueError(f"{method}/{scenario}: the Rust chart used another linkage")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "dag-source", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("core-wasm-dir", "rust-driver", "native-library"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--anchors", required=True, action="append", type=Path)
    parser.add_argument("--method", choices=METHODS, required=True, action="append")
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--family",
        choices=("js_wasm", "rust_linked", "rust_dynamic"),
        default="js_wasm",
    )
    parser.add_argument("--build", default="dev-release")
    args = parser.parse_args()
    if args.family == "js_wasm" and args.core_wasm_dir is None:
        parser.error("--core-wasm-dir is required for JS/WASM")
    if args.family != "js_wasm" and not (args.rust_driver and args.native_library):
        parser.error("--rust-driver and --native-library are required for Rust")
    if args.native_library:
        args.library_sha = hashlib.sha256(args.native_library.read_bytes()).hexdigest()
    args.out.mkdir(parents=True)
    anchors = read_anchors(args.anchors)
    jobs = workload(
        args.preview,
        args.out,
        args.dag_source / "scripts",
        args.family,
        tuple(args.method),
    )
    for job in jobs:
        if (job["method"], job["id"], job["dataset"]["fingerprint"]) not in anchors:
            raise ValueError(
                f"{job['method']}/{job['id']}: missing portable C++ anchor on these input bytes"
            )
    by_id = {(job["method"], job["id"]): job for job in jobs}
    if len(by_id) != len(jobs) or len({job["id"] for job in jobs}) != len(jobs):
        raise ValueError("The named diagnostics require distinct fixture IDs")
    write_json(args.out / "initial-workload.json", jobs)
    rows = []
    for mode, route in (("cli", "direct"), ("sdk", "run")):
        if args.family == "js_wasm":
            chart = (
                args.core_wasm_dir / "node_modules/dag-ml-wasm/n4m_procedure_chart.mjs"
            )
            command = [args.node, DRIVER, args.core_wasm_dir, args.out, route, chart]
        else:
            command = [args.rust_driver, args.out, args.native_library, route]
        log_path = args.out / f"{route}.log"
        with log_path.open("w") as log:
            process = subprocess.run(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        result_path = args.out / f"initial-{route}.json"
        if process.returncode and not result_path.is_file():
            raise RuntimeError(
                f"{args.family} {mode} exited with {process.returncode}. See {log_path}."
            )
        results = read_json(result_path)
        result_keys = [(row["method"], row["id"]) for row in results]
        if len(result_keys) != len(jobs) or set(result_keys) != by_id.keys():
            raise ValueError(
                f"{args.family} {mode} did not record every staged fixture"
            )
        times = {
            (row["method"], row["id"]): row["elapsed_ms"]
            for row in read_json(args.out / f"initial-{route}-timing.json")
        }
        rows.extend(
            observe(args, row, by_id[row["method"], row["id"]], mode, times, anchors)
            for row in results
        )
    write_json(args.out / "summary.json", {"observations": rows})


if __name__ == "__main__":
    main()
