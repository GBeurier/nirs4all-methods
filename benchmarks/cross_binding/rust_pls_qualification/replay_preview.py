# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay portable prediction and classification archives in either Core Rust runtime."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.cross_binding.archived_prediction_sources import (
    PORTABLE_RUN,
    archived_cases,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.rust_pls_qualification.collect_rust import (
    prepare_case,
    sha,
)


def sources(preview, methods, retry, source_run=PORTABLE_RUN, matched=True, cases=None):
    index = json.loads((preview / "index.json").read_bytes())
    selected = {}
    kinds = {"prediction", "classification"} if matched else {"prediction", "classification", None}
    for method, case in archived_cases(index, methods=methods, cases=cases, source_run=source_run, matched=matched, kinds=kinds):
        if retry is None or (method, Path(case["native"]).parent.name) in retry:
            selected.setdefault(method, []).append(preview / case["native"])
    yield from selected.items()


def recapture_weight_replay(source, path):
    if not source["recipe"].get("fit_influence"):
        return None
    from benchmarks.cross_binding.run_prediction_qualification import (
        archived_refit_sample_weight,
    )

    with ZipFile(path) as archive:
        raw = archive.read("dataset.json")
    if sha(raw) != source["datasetSha256"]:
        raise ValueError(f"{path}: dataset bytes differ from the verified archive")
    weights, attestation = archived_refit_sample_weight(source, json.loads(raw))
    return {"weights": weights, "attestation": attestation}


def replay(args):
    library = args.native_library.resolve(strict=True)
    binary = args.rust_executable.resolve(strict=True)
    library_sha, executable_sha = (sha(path.read_bytes()) for path in (library, binary))
    environment = {key: value for key, value in os.environ.items()
                   if key not in {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}}
    environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    args.out.mkdir(parents=True)
    sdk_runtime = None
    if args.attest_python_refit:
        from benchmarks.cross_binding.run_transform_qualification import (
            runtime_versions,
        )

        native_runtime, sdk_runtime = runtime_versions(library)
        if native_runtime["native_library_sha256"] != library_sha or native_runtime["library_revision"] != args.revision:
            raise ValueError("The Python qualification environment loaded another Methods library")

    def execute_case(job):
        source, path, weights = job
        with TemporaryDirectory(prefix="rust-preview-") as directory:
            argv = [binary, path, library, args.revision]
            if weights is not None:
                sidecar = Path(directory) / "weight-replay.json"
                write_json(sidecar, weights)
                argv.append(sidecar)
            process = subprocess.run(
                argv, capture_output=True, text=True, timeout=120,
                env=environment | {"TMPDIR": directory}, check=False,
            )
        if process.returncode:
            return None, process.stderr.strip() or f"Rust exited with status {process.returncode}"
        result = json.loads(process.stdout)
        if result["runtime"].get("core_feature") != f"methods-{args.linkage}":
            raise ValueError(f"{path}: expected the exclusive Rust {args.linkage} runtime")
        try:
            _, case = prepare_case(source, path, result, library, library_sha, executable_sha, weights,
                                   sdk_runtime=sdk_runtime, source_run=None if args.source_run == PORTABLE_RUN else args.source_run)
        except ValueError as error:
            return None, str(error)
        return case, None

    counts, failures = {}, []
    retry = None
    if args.retry_from:
        retry = {(row["method"], row["scenario"])
                 for row in json.loads(args.retry_from.read_bytes())["failures"]}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for method, paths in sources(args.preview, args.method, retry, args.source_run, not args.unmatched, args.case):
            records = read_archives(paths, args.core_sdk, args.node)
            cases = []
            jobs, ready = [], []
            for record, path in zip(records, paths, strict=True):
                try:
                    weights = recapture_weight_replay(record, path)
                except ValueError as error:
                    failures.append({"method": method, "scenario": path.parent.name, "error": str(error)})
                    continue
                jobs.append((record, path, weights))
                ready.append(path)
            executed = executor.map(execute_case, jobs)
            for path, (case, error) in zip(ready, executed, strict=True):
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
    parser.add_argument("--revision", required=True, help="Methods revision of the portable source and Rust host")
    parser.add_argument("--linkage", choices=("linked", "dynamic"), default="linked")
    parser.add_argument("--node", default="node")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--method", action="append", help="Restrict the batch to these catalog method IDs")
    parser.add_argument("--case", action="append", metavar="METHOD/SCENARIO", help="Restrict to these cases")
    parser.add_argument("--retry-from", type=Path, help="Prior batch summary that identifies the cases to repeat")
    parser.add_argument("--source-run", default=PORTABLE_RUN, help="Run name of the archived Python operand (default python-dev-release)")
    parser.add_argument("--unmatched", action="store_true", help="Also replay cases without a matched receipt")
    parser.add_argument("--attest-python-refit", action="store_true",
                        help="Replay the Python refit of archives that recorded no effective inputs (pinned SDK runtime)")
    return replay(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
