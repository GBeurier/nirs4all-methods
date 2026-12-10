# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure the standalone and SDK observations of OnPLS and SO-PLS."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.run_domain_cli_pairs import routes, unpack
from benchmarks.cross_binding.run_multiblock_observation_sdk import OPERATIONS, observe
from benchmarks.cross_binding.run_transform_qualification import compare, spectra

DRIVER = Path(__file__).with_name("qualification_drivers") / "r_sopls_reference.R"


def standalone(data, config):
    partition, field, unit = OPERATIONS[config["operation"]]
    fit, query = data["fit"], data[partition]
    x, evaluate = (np.asarray(block["x"], dtype=np.float64) for block in (fit, query))
    target = np.asarray(
        fit["y"] if fit["y"] is not None else np.zeros(len(x)), dtype=np.float64
    )
    started = perf_counter()
    values, _ = observe(x, target.reshape(-1, 1), evaluate, config)
    elapsed = (perf_counter() - started) * 1000
    return spectra(
        query["sample_ids"], np.arange(values.shape[1]), values, "Declared columns"
    ) | {
        "name": field,
        "axis_unit": unit,
        "input_partition": partition,
    }, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--cli", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    planned = list(routes(args.source))
    if args.cli:
        results = []
        for method, case in planned:
            record = {}
            for run in case["runs"]:
                if run["role"] == "third_party":
                    continue
                data, recipe, _, _ = unpack(args.source / method / run["archive"])
                [step] = recipe["pipeline"]
                if step["operator"] != "multiblock.sopls":
                    record[
                        "cli-methods" if run["role"] == "binding" else "cli-reference"
                    ] = standalone(data, step)
            results.append(record)
        write_json(args.out, results)
        return 0
    args.out.mkdir(parents=True)
    cli_path = args.out / "cli.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            __spec__.name,
            "--source",
            str(args.source),
            "--out",
            str(cli_path),
            "--cli",
        ],
        check=True,
    )
    work, r_jobs = [], []
    for (method, case), cli in zip(
        planned, json.loads(cli_path.read_bytes()), strict=True
    ):
        operands, checksums = dict(cli), set()
        for run in case["runs"]:
            if run["role"] == "third_party":
                continue
            data, recipe, result, checksum = unpack(
                args.source / method / run["archive"]
            )
            checksums.add(checksum)
            [step] = recipe["pipeline"]
            if step["operator"] == "multiblock.sopls" or (
                method == "models.multiblock.so_pls" and run["role"] == "reference"
            ):
                r_jobs.append(
                    {
                        "id": case["id"],
                        "recipe": str(args.out / f"{case['id']}-r.json"),
                        "data": data,
                        "widths": step["blocks"],
                        "components": step["params"]["n_components_per_block"],
                        "calibration": step["operation"] == "calibration_fitted",
                    }
                )
            if step["operator"] != "multiblock.sopls":
                key = "sdk-methods" if run["role"] == "binding" else "sdk-reference"
                operands[key] = (result, run["runtime"]["elapsed_ms"])
        [digest] = checksums
        work.append((method, case, operands, digest))
    r_reports = {}
    if r_jobs:
        plan = args.out / "r-plan.json"
        write_json(plan, r_jobs)
        for mode in ("cli", "sdk"):
            out = args.out / f"r-{mode}.json"
            subprocess.run(
                [args.rscript, "--vanilla", str(DRIVER), mode, str(plan), str(out)],
                check=True,
            )
            r_reports[mode] = {row["id"]: row for row in json.loads(out.read_bytes())}
    rows = []
    for method, case, arms, digest in work:
        scenario = case["id"]
        tolerance = case["comparisons"][0]["atol"]
        template = arms["sdk-methods"][0]
        if scenario in r_reports.get("sdk", {}):
            for mode in ("cli", "sdk"):
                raw = r_reports[mode][scenario]
                if raw["sample_ids"] != template["sample_ids"]:
                    raise ValueError(f"{scenario}: the R reference sample IDs differ")
                if mode == "sdk":
                    path = args.out / f"{scenario}-r.json"
                    if (
                        hashlib.sha256(path.read_bytes()).hexdigest()
                        != raw["recipe_sha256"]
                    ):
                        raise ValueError(f"{scenario}: the R SDK recipe changed")
                value = template | {
                    "values": np.asarray(raw["values"], dtype=np.float64)
                    .reshape(template["shape"])
                    .tolist()
                }
                target = (
                    "reference"
                    if "sdk-reference" not in arms
                    or scenario.startswith("R-calibration")
                    else "stock-r"
                )
                arms[f"{mode}-{target}"] = (value, raw["elapsed_ms"])
        edges = [
            ("cli-methods", "cli-reference"),
            ("sdk-methods", "sdk-reference"),
            ("cli-methods", "sdk-methods"),
            ("cli-reference", "sdk-reference"),
        ]
        if "sdk-stock-r" in arms:
            edges.extend(
                (
                    ("cli-stock-r", "sdk-stock-r"),
                    ("cli-methods", "cli-stock-r"),
                    ("sdk-methods", "sdk-stock-r"),
                )
            )
        comparisons = [
            {
                "left": left,
                "right": right,
                **compare(
                    arms[left][0],
                    arms[right][0],
                    "Declared multiblock observation",
                    tolerance,
                    record_failure=True,
                ),
            }
            for left, right in edges
        ]
        for comparison in comparisons:
            if comparison["right"].endswith("stock-r") and comparison["left"].endswith(
                "methods"
            ):
                comparison.update(
                    status="measured",
                    atol=None,
                    rtol=None,
                    reason="Stock multiblock predict differs from the sequential-projection held-out operation",
                )
        status = "fail" if any(c["status"] == "fail" for c in comparisons) else "pass"
        rows.append(
            {
                "method": method,
                "scenario": scenario,
                "operation": "diagnostics",
                "status": status,
                "fixture_sha256": digest,
                "comparisons": comparisons,
                "elapsed_ms": {
                    arm: observation[1] for arm, observation in arms.items()
                },
                "timing_scope": "Standalone fit and observation. SDK dispatch, fit and observation",
            }
        )
        print(method, scenario, status, flush=True)
    write_json(args.out / "summary.json", {"observations": rows})
    return int(any(row["status"] != "pass" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
