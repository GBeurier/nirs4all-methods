# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Extend staged classifier cases with both Core Rust linkages and fresh replay."""

import argparse
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.dag_classification_evidence import (
    BINDING_TOLERANCE,
    RUST_RUNS,
    verify_rust_classifier,
)
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.rust_pls_qualification.collect_rust import sha


def run_host(binary, source, library, revision, environment):
    child = subprocess.run([binary, source, library, revision], check=True, capture_output=True,
                           timeout=120, env=environment)
    return json.loads(child.stdout)


def stable_runtime(runtime):
    """Keep the attestation while ignoring the unique private snapshot path in each process."""
    if runtime["methods_binding_linkage"] == "linked":
        return runtime
    attestation = runtime["runtime_attestation"]
    mapping = runtime["loaded_libn4m"]
    if mapping["after_run"] != [attestation["library_path"]]:
        raise ValueError("The dynamic Rust controller did not map its attested image")
    return {
        **runtime,
        "runtime_attestation": {key: value for key, value in attestation.items() if key != "library_path"},
        "loaded_libn4m": {key: value for key, value in mapping.items() if key != "after_run"},
    }


def qualify(args):
    index = json.loads((args.preview / "index.json").read_bytes())
    batches = {method: index[method] for method in dict.fromkeys(args.method)}
    hosts = {"dynamic": args.dynamic, "linked": args.linked}
    fingerprints = {key: sha(binary.read_bytes()) for key, binary in hosts.items()}
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args.out.mkdir()
    count = 0
    with TemporaryDirectory(prefix="rust-classifiers-") as tmp, ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = Path(tmp)
        for method, entry in batches.items():
            cases = [case for case in entry["cases"] if case["kind"] == "classification"]
            if not cases:
                raise ValueError(f"{method}: no archived classifier scenarios")
            paths = [args.preview / member for case in cases for member in
                     (case["native"], (case.get("cppNative") or case["cppReference"])["archive"], case["reference"])]
            operands = iter(read_archives(paths, args.core_sdk, args.node))
            shutil.copytree(args.preview / method, args.out / method)
            for case in cases:
                portable, cpp, reference = next(operands), next(operands), next(operands)
                source = args.preview / case["native"]
                existing = {run["id"] for run in case.get("classificationHostRuns", ())}
                missing = {key: binary for key, binary in hosts.items()
                           if f"rust-core-{key}-dev-release" not in existing}
                if not missing:
                    continue
                jobs = {key: pool.submit(run_host, binary, source, args.native_library, args.revision, environment)
                        for key, binary in missing.items()}
                runs = [future.result() for future in jobs.values()]
                for run in runs:
                    linkage = RUST_RUNS[run["id"]]
                    run["runtime"]["rust_executable_sha256"] = fingerprints[linkage]
                sealed_dir = work / method / case["id"]
                sealed_dir.parent.mkdir(exist_ok=True)
                collect({"method_id": method, "cases": [{"id": case["id"], "inputs": portable["dataset"], "runs": runs}]},
                        "learner", sealed_dir, args.core_sdk, args.node)
                staged = [sealed_dir / case["id"] / f"{run['id']}.n4a" for run in runs]
                verified = read_archives(staged, args.core_sdk, args.node)
                replay = {key: pool.submit(run_host, binary, source, args.native_library, args.revision, environment)
                          for key, binary in missing.items()}
                tolerance = max((field.get("atol", 0.0) for field in case["classOutputs"]), default=0.0)
                for path, run, record in zip(staged, runs, verified, strict=True):
                    run_id = run["id"]
                    linkage = RUST_RUNS[run_id]
                    fresh = replay[linkage].result()
                    fresh["runtime"]["rust_executable_sha256"] = fingerprints[linkage]
                    if (fresh["recipe"] != record["recipe"] or fresh["outputs"] != record["result"]["outputs"]
                            or stable_runtime(fresh["runtime"]) != stable_runtime(record["run"]["runtime"])):
                        raise ValueError(f"{method}/{case['id']}/{run_id}: fresh Rust execution differs from the archive")
                    relative = Path(method) / case["id"] / "hosts" / path.name
                    match = {"id": run_id, "archive": relative.as_posix(), "sha256": record["sha256"],
                             "replay": {"archiveSha256": record["sha256"], "exactReplay": True}}
                    verify_rust_classifier(record, portable, cpp, match)
                    for expected, threshold, name in ((portable, BINDING_TOLERANCE, "python"),
                                                       (cpp, 0.0, "cpp"), (reference, tolerance, "reference")):
                        if classification_check(record["result"], expected["result"], threshold, run_id, name)["status"] != "pass":
                            raise ValueError(f"{method}/{case['id']}/{run_id}: differs from {name}")
                    target = args.out / relative
                    target.parent.mkdir(exist_ok=True)
                    shutil.copyfile(path, target)
                    case.setdefault("classificationHostRuns", []).append(match)
                    count += 1
    write_json(args.out / "index.json", batches)
    print(f"Sealed and cold-replayed {count} Core Rust classifier comparisons")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "native-library", "core-sdk", "linked", "dynamic", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--method", action="append", required=True, help="Classifier catalog ID, repeatable")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--workers", type=int, default=4)
    qualify(parser.parse_args())


if __name__ == "__main__":
    main()
