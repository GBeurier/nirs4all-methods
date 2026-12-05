# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived Python SDK spectral recipes on the documented CPU builds."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import (
    MIXED_CALIBRATION,
    SDK_MIXTURE_CAPTURE,
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_matched_transform_routes import BUILD_TOLERANCE, PORTABLE, PRESETS, run_worker


SDK_IDENTITY = ("python", "numpy", "sdk", "sdk_version", "sdk_git_commit", "sdk_source_dirty")
RECORDED_BUILD = "python-binding"


def supports_capture(recipe):
    steps = recipe["pipeline"]
    return (len(steps) == 2 and steps[-1].get("operator") == "qualification_capture_spectra"
            or len(steps) == 3 and steps[-1].get("operator") in {
                "qualification_capture_augmented_calibration", "qualification_capture_mixed_calibration",
                SDK_MIXTURE_CAPTURE,
            })


def supports_retention(recipe):
    """A calibration exclusion recipe: one filter step observed by the retained-sample capture."""
    steps = recipe["pipeline"]
    return len(steps) == 2 and steps[-1].get("operator") == "qualification_capture_retained_samples"


def transform_scopes(index: dict, kinds: tuple[str, ...], methods=(), *, matched_generated=False):
    """Select the portable archives for a spectral build replay."""
    for method, entry in index.items():
        if methods and method not in methods:
            continue
        for case in entry["cases"]:
            if case.get("kind") not in kinds:
                continue
            native = Path(case["native"]).stem
            if matched_generated:
                if (case.get("partition") in {"generated_calibration", MIXED_CALIBRATION} and case.get("matchedReceipt")
                        and native == "python-sdk-methods"):
                    yield method, case
            elif native == RECORDED_BUILD:
                yield method, case


def plan(args, baseline_sha, kinds=("spectra",), *, matched_generated=False):
    """The archived Python SDK recipes of the given case kinds, read and checked against the portable library."""
    index = json.loads((args.preview / "index.json").read_bytes())
    members = [(method, case, args.preview / case["native"]) for method, case in
               transform_scopes(index, kinds, args.method, matched_generated=matched_generated)]
    if not members:
        raise ValueError("No archived Python SDK recipes selected")
    records = read_archives([path for _, _, path in members], args.core_sdk, args.node)
    observations = []
    tested_nodes = {}
    for (method, item, path), record in zip(members, records, strict=True):
        run = record["run"]
        runtime = run["runtime"]
        if (run["method"] != method or run["mode"] != "in-n4a" or record["recipe"]["language"].casefold() != "python"
                or runtime["native_library_sha256"] != baseline_sha or runtime["library_revision"] != args.revision):
            raise ValueError(f"{method}/{item['id']}: different archive or portable Methods source")
        # Node's JSON round trip may omit the trailing .0 of integral doubles.
        with ZipFile(path) as archive:
            raw = archive.read("dataset.json")
        if sha256(raw).hexdigest() != record["datasetSha256"]:
            raise ValueError(f"{path}: dataset bytes differ from the Core manifest")
        steps = record["recipe"]["pipeline"]
        if not (supports_retention if item["kind"] == "retention" else supports_capture)(record["recipe"]):
            raise ValueError(f"{method}/{item['id']}: unsupported Python {item['kind']} capture recipe")
        node = steps[-2]["id"]
        if tested_nodes.setdefault(method, node) != node:
            raise ValueError(f"{method}/{item['id']}: different tested node within the method's archive cohort")
        observations.append({"scenario": run["scenario"], "inputs": json.loads(raw), "recipe": record["recipe"]})
    return members, records, observations, tested_nodes


def replay(args):
    builds = {}
    for key, preset in PRESETS.items():
        builds[preset] = {**identify_build(args.build_root, key, preset, args.revision), "preset": preset}
    members, records, inputs, tested_nodes = plan(args, builds[PORTABLE]["metadata"]["library_sha256"])
    args.out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="workers-", dir=args.out) as folder:
        results = {preset: run_worker(Path(folder), preset, build, inputs, args, record_case_errors=True)
                   for preset, build in builds.items()}
    for data in results.values():
        if len(data["results"]) != len(members):
            raise ValueError("An SDK worker returned an incomplete case list")
    by_method = defaultdict(list)
    counts = defaultdict(Counter)
    failures = []
    for position, ((method, item, _), source, design) in enumerate(zip(members, records, inputs, strict=True)):
        label = f"{item['id']}-cpu-build-replay"
        baseline = results[PORTABLE]["results"][position]
        (expected,) = source["result"]["outputs"]
        if baseline.get("output") != expected:
            failures.append({"method": method, "scenario": item["id"], "build": PORTABLE,
                             "error": baseline.get("error", "Portable SDK replay differs from the archived result")})
            continue
        runs, comparisons = [], []
        for preset, data in results.items():
            runtime = data["runtime"]
            if any(runtime.get(key) != source["run"]["runtime"].get(key) for key in SDK_IDENTITY):
                raise ValueError(f"{method}/{item['id']}: SDK identity changed during the {preset} replay")
            if preset == PORTABLE:
                continue
            measured = data["results"][position]
            if error := measured.get("error"):
                counts[preset]["execution_error"] += 1
                failures.append({"method": method, "scenario": item["id"], "build": preset, "error": error})
                continue
            if measured["inputs"] != baseline["inputs"]:
                counts[preset]["input_mismatch"] += 1
                failures.append({"method": method, "scenario": item["id"], "build": preset,
                                 "error": "Build received different estimator inputs"})
                continue
            run = f"python-transform-{preset}"
            outputs = [measured["output"]]
            try:
                check = edge({run: {"outputs": outputs}, RECORDED_BUILD: source["result"]}, run, RECORDED_BUILD,
                             "sdk_build_replay_vs_portable", BUILD_TOLERANCE)
            except ValueError as error:
                counts[preset]["output_mismatch"] += 1
                failures.append({"method": method, "scenario": item["id"], "build": preset, "error": str(error)})
                continue
            counts[preset][check["status"]] += 1
            if check["status"] != "pass":
                failures.append({"method": method, "scenario": item["id"], "build": preset, "comparison": check})
            comparisons.append({**check, "right_archive_sha256": source["sha256"]})
            runs.append({"id": run, "role": "variant", "mode": "in-n4a", "recipe": design["recipe"], "outputs": outputs,
                         "runtime": {**runtime, "build_profile": preset, "dataset_sha256": source["datasetSha256"],
                                     "input_archive_sha256": source["sha256"], "input_trace": measured["inputs"],
                                     "engine_receipt": measured["route"]}})
        if runs:
            by_method[method].append({"id": label, "inputs": design["inputs"], "runs": runs, "comparisons": comparisons})
    for method, cases in by_method.items():
        collect({"method_id": method, "cases": cases}, tested_nodes[method], args.out / method,
                args.core_sdk, args.node)
    summary = {"selected_cases": len(members), "compared_cases": sum(len(cases) for cases in by_method.values()),
               "methods": len(by_method), "builds": dict(counts), "failures": failures}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "failures"}, indent=2))
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preview", "build-root", "core-sdk", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append", help="Restrict to these method IDs (repeatable)")
    args = parser.parse_args()
    return replay(args)


if __name__ == "__main__":
    raise SystemExit(main())
