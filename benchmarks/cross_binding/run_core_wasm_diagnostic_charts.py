# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce the Preflight and Tree SHAP qualification through the Core WASM SDK."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from benchmarks.cross_binding.host_diagnostic_charts import (
    DEFAULT_METHODS,
    METHODS,
    collect_receipts,
    independently_compare,
    read_json,
    workload,
)
from benchmarks.cross_binding.pipeline_qualification import write_json

DRIVER = Path(__file__).with_name("qualification_drivers") / "core_wasm_diagnostic_charts.mjs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preview", "dag-source", "dag-chart", "core-root", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", choices=METHODS, action="append", help="Diagnostic method ID, repeatable")
    parser.add_argument("--native-evidence", type=Path, help="Verified standalone Preflight and Tree SHAP results")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    jobs = workload(args.preview, args.out, args.dag_source / "scripts", "js_wasm", tuple(args.method or DEFAULT_METHODS))
    write_json(args.out / "initial-workload.json", jobs)
    for mode in ("run", "replay"):
        with (args.out / f"initial-{mode}.log").open("w") as log:
            subprocess.run([args.node, str(DRIVER), str(args.core_root.resolve()), str(args.out.resolve()), mode,
                            str(args.dag_chart.resolve())], stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = independently_compare(args.preview, args.native_evidence, args.out, jobs, args.core_root / "src/index.js", args.node)
    write_json(args.out / "initial-independent.json", rows)
    passing = sum(all(field["status"] == "pass" for fields in row["checks"].values() for field in fields) for row in rows)
    if passing == len(rows):
        wasm = args.core_root / "node_modules/@nirs4all/methods/dist/n4m.wasm"
        runtime = {"dag_version": read_json(args.dag_chart.with_name("package.json"))["version"],
                   "methodsWasmSha256": hashlib.sha256(wasm.read_bytes()).hexdigest(),
                   "hostModuleSha256": hashlib.sha256(DRIVER.read_bytes() + args.dag_chart.read_bytes()).hexdigest(),
                   "host_description": "Core WASM with the Methods diagnostic controller"}
        collect_receipts(args.preview, args.out, args.core_root, args.node, jobs, "js_wasm", runtime)
    print(json.dumps({"executed": len(rows), "passing": passing}))
    return int(passing != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
