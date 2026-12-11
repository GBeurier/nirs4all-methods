# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure supplemental diagnostic fixtures directly in R and through its SDK."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from benchmarks.cross_binding import sdk_diagnostic_profiles
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_anchored_raw_diagnostics import read_anchors
from benchmarks.cross_binding.run_r_diagnostic_cohort import (
    ROLE_FIT,
    ROUTED,
    effective_input_audit,
    r_recipe,
    r_settings,
    run_r,
    typed_output,
)
from benchmarks.cross_binding.sdk_diagnostic_supplements import COX


def source_cases(args):
    if args.fixtures:
        manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
        for scope in manifest["scenarios"]:
            method = scope["method"]
            if scope["operation"] != "diagnostics" or (args.method and method not in args.method):
                continue
            route = next(route for route in scope["routes"] if route["route"] == "methods")
            [node] = read_record(args.fixtures, route["recipe"])["pipeline"]
            data = read_record(args.fixtures, route["dataset"])
            yield method, scope["scenario"], route["dataset"]["sha256"], node, data
        return
    index = json.loads((args.preview / "index.json").read_bytes())
    for method, entry in index.items():
        if args.method and method not in args.method:
            continue
        for item in entry["cases"]:
            path = args.preview / item["native"]
            with ZipFile(path) as archive:
                dataset_bytes = archive.read("dataset.json")
                [node] = json.loads(archive.read("recipe.json"))["pipeline"]
            digest = hashlib.sha256(dataset_bytes).hexdigest()
            yield method, item["id"], digest, node, json.loads(dataset_bytes)


def stage(args, anchors):
    jobs = {}
    for method, case, digest, node, dataset in source_cases(args):
        if node["entry"] not in ROUTED:
            continue
        anchor = anchors.get((method, case, digest))
        if anchor is None:
            raise ValueError(
                f"{method}/{case}: the source dataset differs from the native anchor"
            )
        if method == COX:
            node = {
                **node,
                "comparison_tolerance": anchor["sdk"]["comparison_tolerance"],
            }
            suite = "survival"
        elif (node["entry"], node["label"]) in sdk_diagnostic_profiles.profiles():
            suite = "extended"
        elif node["entry"] in {"fanova", "mixed"} or method in {
            "diagnostics.preflight_qualification", "diagnostics.explain.tree_shap",
        }:
            suite = "initial"
        else:
            suite = "supplemental"
        identifier = f"{method}/{case}"
        source = args.out / method / case / "pipeline.json"
        source.parent.mkdir(parents=True)
        jobs[identifier] = {
            "id": identifier,
            "recipe": r_recipe(suite, node, "binding"),
            "measure": True,
            "pipeline_source": str(source),
            "fixture_sha256": digest,
            "dataset": dataset,
        }
    return jobs


def observe(args, mode, job, row, library_sha):
    method, scenario = job["id"].split("/", 1)
    base = {
        "method": method,
        "scenario": scenario,
        "fixture_sha256": job["fixture_sha256"],
        "mode": mode,
        "binding_route": "r",
        "build": args.build,
    }
    if row.get("refused") is not None:
        return {**base, "status": "error", "reason": str(row["refused"])}
    [node] = job["recipe"]["pipeline"]
    receipt = {}
    if mode == "sdk":
        runtime = row["runtime"]
        if runtime["native_sha256"] != library_sha:
            raise ValueError(f"{job['id']}: R SDK loaded different Methods bytes")
        execution = runtime["sdk_execution"]
        recipe = hashlib.sha256(Path(job["pipeline_source"]).read_bytes()).hexdigest()
        if execution["recipe_sha256"] != recipe:
            raise ValueError(f"{job['id']}: the R SDK executed different recipe bytes")
        audit = effective_input_audit(job["dataset"], node["sdk_y"], row["observations"], node)
        if not audit["passed"]:
            rejected = sorted(key for key, value in audit.items() if value is False)
            raise ValueError(f"{job['id']}: R SDK input audit failed for {rejected}")
        elapsed = runtime["elapsed_ms"]
        receipt["sdk_execution"] = {
            **execution,
            "entry_point": ROLE_FIT if method == COX else "nirs4all::nirs4all_r_pipeline_from_recipe / nirs4all_fit",
        }
    else:
        if row["fit_ids"] != job["dataset"]["fit"]["sample_ids"]:
            raise ValueError(
                f"{job['id']}: the direct binding changed the input identities"
            )
        elapsed = row["elapsed_ms"]
    if method == COX and mode == "cli":
        if row["evaluate_ids"] != job["dataset"]["evaluate"]["sample_ids"]:
            raise ValueError(f"{job['id']}: the binding changed the evaluation identities")
        row = {**row, "observations": {"predict_ids": row["evaluate_ids"]}}
    output = typed_output(
        node["suite"], node["entry"], node["label"], row,
        tolerance=node.get("comparison_tolerance"),
    )
    return {
        **base,
        **receipt,
        "status": "ok",
        "output": output,
        "elapsed_ms": elapsed,
        "timing_scope": "Direct R binding diagnostic"
        if mode == "cli"
        else "Public R SDK diagnostic recipe",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--preview", type=Path)
    source.add_argument("--fixtures", type=Path)
    parser.add_argument("--method", action="append")
    for name in ("out", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--anchors", required=True, action="append", type=Path)
    for name in ("rscript", "r-libs", "r-sdk-revision", "build"):
        parser.add_argument(f"--{name}", required=True)
    args = parser.parse_args()
    args.native_library = args.native_library.resolve(strict=True)
    args.out.mkdir(parents=True)
    library_sha = hashlib.sha256(args.native_library.read_bytes()).hexdigest()
    jobs = stage(args, read_anchors(args.anchors))
    settings = r_settings(args)
    observations = []
    for mode, kind in (("cli", "standalone"), ("sdk", "campaign")):
        measured = run_r(
            settings, {"kind": kind, "routes": list(jobs.values()), "timing_repeats": 3}
        )
        write_json(args.out / f"{mode}.json", measured)
        if (
            len(measured["runs"]) != len(jobs)
            or {row["id"] for row in measured["runs"]} != jobs.keys()
        ):
            raise ValueError(f"R {mode} did not return every staged fixture")
        observations.extend(
            observe(args, mode, jobs[row["id"]], row, library_sha)
            for row in measured["runs"]
        )
    write_json(args.out / "summary.json", {"observations": observations})


if __name__ == "__main__":
    main()
