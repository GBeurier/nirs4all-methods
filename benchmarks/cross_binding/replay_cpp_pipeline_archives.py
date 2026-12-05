# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay sealed portable C++ SDK pipeline archives of a staged preview in a fresh process.

``run_cpp_pipeline_reference`` verifies each archive it seals with the same code. This entry point repeats that check
later, from the sealed ``.n4a`` files alone: the SDK reruns the recorded recipe on the recorded dataset through the same
native route and must return the sealed outputs exactly.
"""

import argparse
import json
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import read_archives
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_transform_qualification import runtime_versions


def sealed_cases(preview: Path, methods: set[str] | None):
    """(method, case, receipt) of every case that carries a sealed portable C++ archive."""
    index = json.loads((preview / "index.json").read_bytes())
    for method, entry in sorted(index.items()):
        if methods and method not in methods:
            continue
        for case in entry["cases"]:
            for key in ("cppNative", "cppReference"):
                if key in case:
                    yield method, case, key, case[key]


def replay_spectra(method, primary, record, build, sdk_runtime, as_reference):
    from benchmarks.cross_binding.cpp_pipeline_spectral import run_spectral_pipeline

    replay = run_spectral_pipeline(method, primary, record["dataset"], build, sdk_runtime, as_reference=as_reference)
    if (replay["outputs"] != record["result"]["outputs"] or replay["recipe"] != record["recipe"]
            or replay["runtime"]["estimator_calls"] != record["run"]["runtime"]["estimator_calls"]):
        raise ValueError(f"{method}/{record['run']['scenario']}: the C++ spectra archive failed exact replay")


def replay(args) -> list[dict]:
    preview = args.preview.resolve(strict=True)
    build = (identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
             if args.kind == "spectra" else {})
    sdk_runtime = runtime_versions(build["library_path"])[1] if build else {}
    results = []
    for method, case, key, receipt in sealed_cases(preview, set(args.method or ())):
        path = preview / receipt["archive"]
        if path.parent.name != "native-cpp":
            raise ValueError(f"{method}/{case['id']}: {receipt['archive']} is not a sealed C++ archive")
        [record] = read_archives([path], args.core_sdk, args.node)
        [primary] = read_archives([preview / case["native"]], args.core_sdk, args.node)
        runtime = record["run"]["runtime"]
        if runtime.get("source_archive_sha256") != primary["sha256"] or runtime.get("dataset_sha256") != record["datasetSha256"]:
            raise ValueError(f"{method}/{case['id']}: the sealed C++ run does not belong to its matched archive")
        if args.kind == "diagnostics":
            from benchmarks.cross_binding import cpp_pipeline_diagnostics

            cpp_pipeline_diagnostics.verify_replay(record, args.build_root, args.revision, args.cpp_role_runner)
        else:
            replay_spectra(method, primary, record, build, sdk_runtime, key == "cppReference")
        results.append({"method": method, "case": case["id"], "archive": receipt["archive"], "replay": "exact"})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--kind", choices=("spectra", "diagnostics"), required=True)
    parser.add_argument("--method", action="append")
    parser.add_argument("--cpp-role-runner", type=Path)
    args = parser.parse_args()
    if args.cpp_role_runner:
        args.cpp_role_runner = args.cpp_role_runner.resolve(strict=True)
    results = replay(args)
    print(json.dumps({"replayed": len(results), "cases": results}, indent=2))
    return int(not results)


if __name__ == "__main__":
    raise SystemExit(main())
