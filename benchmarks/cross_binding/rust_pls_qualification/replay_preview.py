# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay portable prediction and classification archives in the linked Core SDK."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.pipeline_qualification import collect, read_archives, write_json
from benchmarks.cross_binding.rust_pls_qualification.collect_rust import prepare_case, sha


def sources(preview, methods):
    for method, entry in sorted(json.loads((preview / "index.json").read_bytes()).items()):
        if methods and method not in methods:
            continue
        paths = [
            preview / case["native"] for case in entry["cases"]
            if case.get("kind") in {"prediction", "classification"} and case.get("matchedReceipt")
            and Path(case["native"]).stem == "python-dev-release"
        ]
        if paths:
            yield method, paths


def replay(args):
    library = args.native_library.resolve(strict=True)
    binary = args.rust_executable.resolve(strict=True)
    library_sha, executable_sha = (sha(path.read_bytes()) for path in (library, binary))
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args.out.mkdir(parents=True)

    def execute_case(job):
        source, path = job
        with TemporaryDirectory(prefix="rust-preview-") as directory:
            process = subprocess.run(
                [binary, path, library, args.revision], capture_output=True, text=True, timeout=120,
                env=environment | {"TMPDIR": directory}, check=False,
            )
        if process.returncode:
            return None, process.stderr.strip() or f"Rust exited with status {process.returncode}"
        result = json.loads(process.stdout)
        if result["runtime"].get("core_feature") != "methods-linked":
            raise ValueError(f"{path}: expected the exclusive Rust linked runtime")
        try:
            _, case = prepare_case(source, path, result, library, library_sha, executable_sha)
        except ValueError as error:
            return None, str(error)
        return case, None

    counts, failures = {}, []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for method, paths in sources(args.preview, args.method):
            records = read_archives(paths, args.core_sdk, args.node)
            cases = []
            executed = executor.map(execute_case, zip(records, paths, strict=True))
            for path, (case, error) in zip(paths, executed, strict=True):
                if error:
                    failures.append({"method": method, "scenario": path.parent.name, "error": error})
                    continue
                cases.append(case)
                if (comparison := case["comparisons"][0])["status"] != "pass":
                    failures.append({"method": method, "scenario": path.parent.name, "comparison": comparison})
            if not cases:
                continue
            output = args.out / method
            collect({"method_id": method, "cases": cases}, "learner", output, args.core_sdk, args.node)
            runs = [case["runs"][0] for case in cases]
            archives = [output / case["id"] / f"{run['id']}.n4a" for case, run in zip(cases, runs, strict=True)]
            sealed = read_archives(archives, args.core_sdk, args.node)
            for record, run in zip(sealed, runs, strict=True):
                runtime = run["runtime"]
                if (record["datasetSha256"] != runtime["dataset_sha256"]
                        or record["run"]["runtime"] != runtime or record["result"]["outputs"] != run["outputs"]):
                    raise ValueError(f"{method}/{record['run']['scenario']}: sealed result differs from the Rust run")
            counts[method] = len(cases)
    summary = {"revision": args.revision, "library_sha256": library_sha, "executable_sha256": executable_sha,
               "methods": counts, "compared": sum(counts.values()), "failures": failures}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({"compared": summary["compared"], "methods": len(counts), "failures": len(failures)}))
    return 1 if failures or not counts else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "native-library", "rust-executable", "core-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Methods revision of the portable source and linked host")
    parser.add_argument("--node", default="node")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--method", action="append", help="Restrict the batch to these catalog method IDs")
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
