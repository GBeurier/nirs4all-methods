# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure alternate selection definitions through their declared library and R SDK."""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding import r_typed_reference
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_reference_typed_fixtures import direct_selection
from benchmarks.cross_binding.run_selector_qualification import sdk_select


def compare(scope: dict, job: dict, measurements: dict, baseline: dict) -> dict:
    row = {key: scope[key] for key in ("method", "scenario", "operation")}
    row.update(variant=job["variant"], fixture_sha256=job["fixture_sha256"])
    if "error" in measurements:
        return {**row, "status": "error", "reason": measurements["error"]}
    edges = []
    host = "pyswarms" if job["variant"] == "pyswarms SDK archive" else "r-library"
    actual = {f"{mode}-{host}": run["values"] for mode, run in measurements.items()}
    for mode in ("cli", "sdk"):
        actual[f"{mode}-canonical"] = baseline[f"{mode}-reference"]["output"]
    for left, right in (
        (f"cli-{host}", f"sdk-{host}"),
        (f"cli-{host}", "cli-canonical"),
        (f"sdk-{host}", "sdk-canonical"),
    ):
        a, b = actual[left], actual[right]
        delta = len(set(a["selected_columns"]) ^ set(b["selected_columns"]))
        if left.startswith("cli") and right.startswith("sdk"):
            agrees = delta == 0 and np.array_equal(a["values"], b["values"])
            status = "pass" if agrees else "fail"
        else:
            status = "measured"
        edges.append(
            {
                "left": left,
                "right": right,
                "membership_differences": delta,
                "status": status,
            }
        )
    return {
        **row,
        "status": "fail"
        if any(edge["status"] == "fail" for edge in edges)
        else "measured",
        "comparisons": edges,
        "elapsed_ms": {
            **{
                f"{mode}-{host}": run["elapsed_ms"]
                for mode, run in measurements.items()
            },
            **{
                f"{mode}-canonical": baseline[f"{mode}-reference"]["elapsed_ms"]
                for mode in ("cli", "sdk")
            },
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "canonical", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--pyswarms", action="store_true")
    parser.add_argument(
        "--direct-pyswarms-worker", action="store_true", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    recipes = args.out / "recipes"
    recipes.mkdir()
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    work = []
    for scope in manifest["scenarios"]:
        if scope["operation"] != "selection":
            continue
        fixture = scope["routes"][0]["dataset"]
        for alternative in scope["routes"][2:]:
            recipe = read_record(args.fixtures, alternative["recipe"])
            step = recipe["pipeline"][0]
            if args.pyswarms:
                if step.get("alternative") != "pyswarms":
                    continue
                if alternative["dataset"]["sha256"] != fixture["sha256"]:
                    raise ValueError(
                        f"{scope['scenario']}: the alternate selector declares different input bytes"
                    )
                work.append(
                    (
                        scope,
                        {
                            "variant": alternative["route"],
                            "fixture_sha256": fixture["sha256"],
                            "recipe": recipe,
                            "inputs": read_record(args.fixtures, fixture),
                        },
                    )
                )
                continue
            if step.get("alternative") not in r_typed_reference.R_SELECTOR_ALTERNATIVES:
                continue
            if alternative["dataset"]["sha256"] != fixture["sha256"]:
                raise ValueError(
                    f"{scope['scenario']}: the alternate R selector declares different input bytes"
                )
            job = r_typed_reference.plan(
                scope["scenario"], read_record(args.fixtures, fixture), recipe, recipes
            )
            job.update(variant=alternative["route"], fixture_sha256=fixture["sha256"])
            work.append((scope, job))
    if args.direct_pyswarms_worker:
        outputs = []
        for _, job in work:
            started = perf_counter()
            measured = direct_selection(job["inputs"], job["recipe"])
            outputs.append(
                {"values": measured, "elapsed_ms": (perf_counter() - started) * 1000}
            )
        write_json(args.out / "cli.json", outputs)
        return 0
    if args.pyswarms:
        direct = args.out / "direct"
        subprocess.run(
            [
                sys.executable,
                "-m",
                __spec__.name,
                "--fixtures",
                str(args.fixtures),
                "--canonical",
                str(args.canonical),
                "--out",
                str(direct),
                "--pyswarms",
                "--direct-pyswarms-worker",
            ],
            check=True,
        )
        cli = json.loads((direct / "cli.json").read_bytes())
        observed = {}
        for (scope, job), measured in zip(work, cli, strict=True):
            output, runtime, elapsed = sdk_select(
                scope["scenario"], job["inputs"], job["recipe"]
            )
            if "sdk_execution" not in runtime:
                raise ValueError(
                    "The selector did not execute a JSON file in the Python SDK"
                )
            job["recipe"] = scope["scenario"]
            observed[job["recipe"]] = {
                "cli": measured,
                "sdk": {"values": output, "elapsed_ms": elapsed, "runtime": runtime},
            }
        write_json(args.out / "sdk.json", observed)
    else:
        observed = r_typed_reference.run(
            [job for _, job in work], recipes, args.rscript
        )
    results = []
    for scope, job in work:
        filename = (
            f"{job['fixture_sha256'][:12]}-{scope['method']}-{scope['scenario']}.json"
        )
        baseline = json.loads((args.canonical / filename).read_bytes())
        results.append(compare(scope, job, observed[job["recipe"]], baseline))
    counts = dict(Counter(row["status"] for row in results))
    write_json(args.out / "summary.json", {"counts": counts, "observations": results})
    print(json.dumps(counts))
    return int(set(counts) != {"measured"})


if __name__ == "__main__":
    raise SystemExit(main())
