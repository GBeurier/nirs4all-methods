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


def project_against_portable(case, fixture, raw, out):
    if case["fixture_sha256"] != fixture["fixture_sha256"]:
        raise ValueError(
            f"{case['scenario']}: the portable run used different input bytes"
        )
    old_reference = {
        r["id"]
        for runs in case["runs"].values()
        for r in runs
        if r["role"] == "reference"
    }
    case["comparisons"] = [
        edge
        for edge in case["comparisons"]
        if old_reference.isdisjoint((edge["left"], edge["right"]))
    ]
    for mode, observations in case["runs"].items():
        observations[:] = [run for run in observations if run["role"] != "reference"]
        [anchor] = [run for run in observations if run["role"] == "native"]
        expected = anchor["output"]["fields"]["linear_risk"]
        expected_ids = anchor["output"]["field_sample_ids"]["linear_risk"]
        for role, name in (
            ("reference", "survival::coxph (Breslow) + pls::oscorespls.fit"),
            ("binding", "n4m · R"),
        ):
            key = f"{case['scenario']}-{role}"
            observed = raw[mode][key]
            ids = (
                observed["evaluate_ids"]
                if mode == "cli"
                else observed["observations"]["predict_ids"]
            )
            if expected_ids != ids:
                raise ValueError(
                    f"{key}: the portable and R runs predicted on different rows"
                )
            values = [
                float.fromhex(v) if isinstance(v, str) else v
                for v in observed["fields"]["linear_risk"]["values"]
            ]
            identifier = f"{mode}-r-{role}"
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": name,
                "role": role,
                "language": "R",
                "output": {"linear_risk": values, "sample_ids": ids},
                "timing_scope": fixture["timing_scope"],
                "elapsed_ms": observed["elapsed_ms"]
                if mode == "cli"
                else observed["runtime"]["elapsed_ms"],
            }
            if role == "binding":
                run["binding_route"] = "r"
            if mode == "sdk":
                receipt = observed["runtime"]["sdk_execution"]
                if (
                    receipt["recipe_sha256"]
                    != hashlib.sha256((out / f"{key}.json").read_bytes()).hexdigest()
                ):
                    raise ValueError(
                        f"{key}: the R SDK executed different recipe bytes"
                    )
                run["sdk_execution"] = {
                    **receipt,
                    "entry_point": observed["runtime"]["entrypoint"],
                }
            observations.append(run)
            external = role == "reference"
            tolerance = fixture["tolerance"] if external else 1e-10
            native_values = np.asarray(expected["values"])
            other_values = np.asarray(values)
            check = (
                reference_parity(native_values, other_values, tolerance)
                if external
                else reference_parity(other_values, native_values, tolerance)
            )
            left, right = (anchor, run) if external else (run, anchor)
            case["comparisons"].append(
                {
                    "mode": mode,
                    "left": left["id"],
                    "right": right["id"],
                    "metric": "Relative RMSE",
                    "delta": check.rmse_rel,
                    "atol": tolerance,
                    "status": "pass" if check.ok else "fail",
                }
            )
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rscript", required=True)
    parser.add_argument("--r-libs", required=True)
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--portable-runs", type=Path)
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
    if args.portable_runs:
        for index, path in enumerate(
            sorted(args.portable_runs.glob("[0-9][0-9][0-9][0-9].json"))
        ):
            case = json.loads(path.read_bytes())
            write_json(
                args.out / f"{index:04}.json",
                project_against_portable(
                    case, fixtures[case["scenario"]], raw, args.out
                ),
            )
    return int(any(row["status"] != "pass" for row in observations))


if __name__ == "__main__":
    raise SystemExit(main())
