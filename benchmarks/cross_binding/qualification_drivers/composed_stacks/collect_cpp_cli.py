# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Normalize successful workflow runs for the campaign projection."""

import json
import sys
from pathlib import Path

from benchmarks.cross_binding.collect_portable_aom import measured_versions

base, release, dag_library, target = map(Path, sys.argv[1:])
manifest = json.loads((base / "complete-fixtures/manifest.json").read_bytes())
rows = []
builds = ["dev-release", "blas-on", "omp-on", "blas-omp", "cuda-on"]
_, host_version = measured_versions(
    [release / f"build/{build}/cpp/src/libn4m.so.2" for build in builds], dag_library
)
campaign_methods = {
    "aom_pop.aom_chain_screen_refit",
    "aom_pop.aom_staged_chain_campaign",
}
stack_methods = {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}

for scope in manifest["scenarios"]:
    method, scenario = scope["method"], scope["scenario"]
    if method not in campaign_methods | stack_methods:
        continue
    dataset = scope["routes"][0]["dataset"]["sha256"]
    key = f"{method}-{scenario}"
    runs = []
    for build in builds:
        if method in campaign_methods:
            path = (
                base
                / f"native-composed-aom-v2-{build}"
                / key
                / "heldout/measurement.json"
            )
        else:
            suffix = "" if build == "dev-release" else f"-{build}"
            path = base / f"native-composed-current-cli-v1{suffix}" / f"{key}.json"
        if not path.is_file():
            continue
        result = json.loads(path.read_bytes())
        assert result["fixture_sha256"] == dataset
        if result.get("status", "pass") != "pass":
            continue
        if method in campaign_methods:
            data = json.loads(
                (
                    base / "complete-fixtures" / scope["routes"][0]["dataset"]["path"]
                ).read_bytes()
            )
            output = [
                {
                    "name": "prediction",
                    "sample_ids": data["evaluate"]["sample_ids"],
                    "values": result["prediction"],
                }
            ]
            timing = "CLI elapsed time for calibration folds and held-out refit"
        else:
            output = result["outputs"]
            timing = "CLI elapsed time for the declared nested stack schedule"
        runs.append(
            {
                "id": f"cli-cpp-composed-{build}",
                "mode": "cli",
                "role": "native" if build == "dev-release" else "variant",
                "implementation": "C++ Methods roles with DAG-ML scheduling",
                "language": "C++",
                "build": build,
                "version": host_version,
                "elapsed_ms": result["elapsed_ms"],
                "timing_scope": timing,
                "output": output,
            }
        )
    rows.append(
        {
            "method": method,
            "scenario": scenario,
            "fixture_sha256": dataset,
            "runs": {"cli": runs},
            "tolerance": scope["tolerance"],
            "gaps": [],
        }
    )
assert len(rows) == 15
target.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
