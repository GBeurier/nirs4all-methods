# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and reproduce the Preflight and Tree SHAP pipelines through one Core Rust linkage."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import tomllib

from benchmarks.cross_binding.host_diagnostic_charts import (
    DEFAULT_METHODS,
    METHODS,
    collect_receipts,
    independently_compare,
    read_json,
    workload,
)
from benchmarks.cross_binding.pipeline_qualification import write_json


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("preview", "dag-source", "core-root", "methods-library", "driver", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", choices=METHODS, action="append", help="Diagnostic method ID, repeatable")
    parser.add_argument("--native-evidence", type=Path, help="Verified standalone Preflight and Tree SHAP results")
    parser.add_argument("--linkage", choices=("dynamic", "linked"), required=True)
    args = parser.parse_args()
    binding = f"rust_{args.linkage}"
    args.out.mkdir(parents=True)
    jobs = workload(args.preview, args.out, args.dag_source / "scripts", binding, tuple(args.method or DEFAULT_METHODS))
    write_json(args.out / "initial-workload.json", jobs)
    for mode in ("run", "replay"):
        with (args.out / f"initial-{mode}.log").open("w") as log:
            subprocess.run([str(args.driver.resolve()), str(args.out.resolve()), str(args.methods_library.resolve()), mode],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        results = read_json(args.out / f"initial-{mode}.json")
        if any(result["linkage"] != args.linkage for result in results):
            raise ValueError(f"Expected a {args.linkage} Core build")
    rows = independently_compare(args.preview, args.native_evidence, args.out, jobs, args.core_root / "src/index.js", args.node)
    write_json(args.out / "initial-independent.json", rows)
    passing = sum(all(field["status"] == "pass" for fields in row["checks"].values() for field in fields) for row in rows)
    if passing == len(rows):
        dag = tomllib.loads((args.dag_source / "Cargo.toml").read_text())
        runtime = {"dag_version": dag["workspace"]["package"]["version"],
                   "native_library_sha256": sha256(args.methods_library), "hostModuleSha256": sha256(args.driver),
                   "methods_binding_linkage": args.linkage,
                   "host_description": f"Core Rust SDK with the Methods diagnostic controller ({args.linkage})"}
        collect_receipts(args.preview, args.out, args.core_root, args.node, jobs, binding, runtime)
    print(json.dumps({"linkage": args.linkage, "executed": len(rows), "passing": passing}))
    return int(passing != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
