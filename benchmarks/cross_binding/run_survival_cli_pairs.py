# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure PLS-Cox with the R binding and the R SDK, including the stock reference."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.run_domain_cli_pairs import routes
from benchmarks.cross_binding.run_r_diagnostic_cohort import r_settings, run_r


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rscript", required=True)
    parser.add_argument("--r-libs", required=True)
    parser.add_argument("--r-sdk-revision", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    args.native_library = args.native_library.resolve(strict=True)
    jobs = []
    fixtures = {}
    for method, case in routes(args.source):
        [run] = [run for run in case["runs"] if run["role"] == "binding"]
        with ZipFile(args.source / method / run["archive"]) as archive:
            raw = archive.read("dataset.json")
            dataset = json.loads(raw)
            [node] = json.loads(archive.read("recipe.json"))["pipeline"]
        fixture = fixtures[case["id"]] = {
            "method": method,
            "scenario": case["id"],
            "operation": "diagnostics",
            "fixture_sha256": hashlib.sha256(raw).hexdigest(),
            "timing_scope": "R calibration fit and held-out risk prediction",
        }
        definition = case["comparisons"][0]
        fixture["tolerance"] = definition["rtol"]
        for role in ("binding", "reference"):
            key = f"{case['id']}-{role}"
            jobs.append(
                {
                    "id": key,
                    "dataset": dataset,
                    "recipe": {
                        "pipeline": [
                            {
                                **node,
                                "suite": "survival",
                                "role": role,
                                "operator": f"n4m:{method}",
                            }
                        ]
                    },
                    "pipeline_source": str(args.out / f"{key}.json"),
                }
            )
    settings = r_settings(args)
    raw = {}
    for mode, kind in (("cli", "standalone"), ("sdk", "sdk")):
        result = run_r(settings, {"kind": kind, "routes": jobs})
        write_json(args.out / f"{mode}.json", result)
        raw[mode] = {run["id"]: run for run in result["runs"]}
    observations = []
    for case, fixture in fixtures.items():
        operands, elapsed_ms = {}, {}
        for role, arm in (("binding", "methods"), ("reference", "reference")):
            key = f"{case}-{role}"
            cli, sdk = (raw[mode][key] for mode in ("cli", "sdk"))
            if (
                cli["fit_ids"] != sdk["observations"]["fit_ids"]
                or cli["evaluate_ids"] != sdk["observations"]["predict_ids"]
            ):
                raise ValueError(f"{key}: calibration or evaluation identities differ")
            digest = hashlib.sha256((args.out / f"{key}.json").read_bytes()).hexdigest()
            if sdk["runtime"]["sdk_execution"]["recipe_sha256"] != digest:
                raise ValueError(f"{key}: the R SDK used a different pipeline")
            for mode, row, elapsed in (
                ("cli", cli, cli["elapsed_ms"]),
                ("sdk", sdk, sdk["runtime"]["elapsed_ms"]),
            ):
                operands[f"{mode}-{arm}"] = np.asarray(
                    [
                        float.fromhex(x) if isinstance(x, str) else x
                        for x in row["fields"]["linear_risk"]["values"]
                    ]
                )
                elapsed_ms[f"{mode}-{arm}"] = elapsed
        edges = []
        for left, right in (
            ("cli-methods", "cli-reference"),
            ("sdk-methods", "sdk-reference"),
            ("cli-methods", "sdk-methods"),
            ("cli-reference", "sdk-reference"),
        ):
            parity = reference_parity(
                operands[left], operands[right], fixture["tolerance"]
            )
            edges.append(
                {
                    "left": left,
                    "right": right,
                    "tolerance": fixture["tolerance"],
                    "relative_rmse": parity.rmse_rel,
                    "status": "pass" if parity.ok else "fail",
                }
            )
        row = {
            **fixture,
            "comparisons": edges,
            "elapsed_ms": elapsed_ms,
            "status": "pass"
            if all(edge["status"] == "pass" for edge in edges)
            else "fail",
        }
        observations.append(row)
        print(fixture["method"], case, row["status"], flush=True)
    write_json(args.out / "summary.json", {"observations": observations})
    return int(any(row["status"] != "pass" for row in observations))


if __name__ == "__main__":
    raise SystemExit(main())
