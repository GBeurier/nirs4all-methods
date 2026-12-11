# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure multiblock fit observations through R and the public R SDK."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_anchored_raw_diagnostics import read_anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fixtures", "anchors", "out", "library"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--build", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    fixtures = json.loads((args.fixtures / "manifest.json").read_bytes())["scenarios"]
    anchors, jobs = read_anchors([args.anchors]), {}
    for cell in fixtures:
        method, scenario = cell["method"], cell["scenario"]
        route = next(route for route in cell["routes"] if route["route"] == "methods")
        [step] = read_record(args.fixtures, route["recipe"])["pipeline"]
        digest = route["dataset"]["sha256"]
        identifier = f"{method}/{scenario}"
        jobs[identifier] = {
            "id": identifier,
            "method": method,
            "scenario": scenario,
            "fixture_sha256": digest,
            "parameters": step["params"],
            "blocks": step["blocks"],
            "observation": step["operation"],
            "data": read_record(args.fixtures, route["dataset"]),
            "recipe": str(args.out / f"{len(jobs)}-pipeline.json"),
        }
    plan, rows = args.out / "plan.json", []
    write_json(plan, list(jobs.values()))
    driver = (
        Path(__file__).with_name("qualification_drivers") / "r_multiblock_binding.R"
    )
    library = args.library.resolve(strict=True)
    library_sha = hashlib.sha256(library.read_bytes()).hexdigest()
    env = os.environ | {"LD_PRELOAD": str(library), "N4M_LIB_PATH": str(library)}
    for mode in ("cli", "sdk"):
        path = args.out / f"{mode}.json"
        subprocess.run(
            [args.rscript, "--vanilla", driver, mode, plan, path], check=True, env=env
        )
        report = json.loads(path.read_bytes())
        if report["library_sha256"] != library_sha:
            raise ValueError(f"R {mode} loaded different Methods bytes")
        for item, job in zip(report["rows"], jobs.values(), strict=True):
            key = job["method"], job["scenario"], job["fixture_sha256"]
            portable = anchors[key][mode]
            if item["id"] != job["id"] or item["sample_ids"] != portable["sample_ids"]:
                raise ValueError(f"{job['id']}: R used different sample identities")
            row = {k: job[k] for k in ("method", "scenario", "fixture_sha256")}
            row.update(
                mode=mode,
                binding_route="r",
                build=args.build,
                status="ok",
                output={**portable, "values": item["values"]},
                elapsed_ms=item["elapsed_ms"],
                timing_scope="Calibration fit and declared multiblock observation",
            )
            if mode == "sdk":
                sha = hashlib.sha256(Path(job["recipe"]).read_bytes()).hexdigest()
                if item["recipe_sha256"] != sha:
                    raise ValueError(f"{job['id']}: the SDK used a different recipe")
                row["sdk_execution"] = {
                    "entry_point": "nirs4all_r_pipeline_from_recipe / nirs4all_fit",
                    "recipe_format": "json",
                    "recipe_sha256": sha,
                }
            rows.append(row)
    write_json(args.out / "summary.json", {"observations": rows})


if __name__ == "__main__":
    main()
