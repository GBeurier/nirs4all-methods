# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Join backend witnesses to same-fixture CLI and public Python SDK predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.report_reference_campaign import read

SYMBOLS = re.compile(r"cublasDgem[mv]_v2|cblas_dgem[mv]|GOMP_parallel")
PROFILES = (
    ("BLAS + OpenMP", "blas-omp", 2),
    ("OpenMP", "omp-on", 2),
    ("BLAS", "blas-on", 1),
    ("CUDA", "cuda-on", 1),
)


def operands(path: Path) -> tuple[str, dict, dict]:
    with ZipFile(path) as archive:
        dataset = hashlib.sha256(archive.read("dataset.json")).hexdigest()
        recipe = json.loads(archive.read("recipe.json"))
        [prediction] = json.loads(archive.read("result.json"))["outputs"]
    return dataset, recipe, prediction


def aligned(prediction: dict, expected_ids: list) -> np.ndarray:
    values = dict(zip(prediction["sample_ids"], prediction["values"], strict=True))
    if set(values) != set(expected_ids) or len(values) != len(expected_ids):
        raise ValueError("Prediction sample identities differ")
    return np.asarray([values[sample] for sample in expected_ids]).reshape(
        len(expected_ids), -1
    )


def paired_row(
    scope: dict,
    route: dict,
    profile: str,
    threads: int,
    record: dict,
    args,
    cli_positions,
) -> dict | None:
    if scope["operation"] not in (None, "prediction"):
        return None
    method = scope["method"]
    root = args.sdk / method
    runs = {run["id"]: run for run in record["runs"]}
    sdk = runs[f"python-{profile}"]
    reference = runs["python-reference"]
    runtime = sdk["runtime"]
    fixture = scope["routes"][0]
    dataset, recipe, sdk_values = operands(root / sdk["archive"])
    expected = read(args.fixtures / fixture["recipe"]["path"])
    expected["engine"] = "dag-ml"
    if dataset != fixture["dataset"]["sha256"] or recipe != expected:
        return None
    if (
        runtime["entrypoint"] != "nirs4all.run"
        or runtime["openmp_requested_threads"] != threads
    ):
        raise ValueError(f"{method}/{record['id']}: unexpected SDK runtime")
    cuda = runtime["cuda_device"]
    if cuda and cuda["name"] not in route["route"]:
        return None
    ref_dataset, _, ref_values = operands(root / reference["archive"])
    if dataset != ref_dataset:
        raise ValueError(f"{method}/{record['id']}: different SDK reference data")
    cli_root = args.campaign / (
        f"native-prediction-{profile}-confirmed/python"
        if threads == 1
        else f"python-direct-two-threads-{profile}"
    )
    key = f"{method}/{record['id']}"
    cli = read(cli_root / f"{cli_positions[key]:03d}-result.json")
    if cli["id"] != key:
        raise ValueError(f"{key}: CLI fixture identity differs")
    ids = sdk_values["sample_ids"]
    sdk_arr = aligned(sdk_values, ids)
    comparisons = []
    for left, right, actual, target in (
        ("cli-methods", "sdk-methods", aligned(cli, ids), sdk_arr),
        ("sdk-methods", "sdk-reference", sdk_arr, aligned(ref_values, ids)),
    ):
        result = reference_parity(actual, target, scope["tolerance"])
        comparisons.append(
            {
                "left": left,
                "right": right,
                "relative_rmse": result.rmse_rel,
                "max_absolute_difference": float(np.max(np.abs(actual - target))),
                "tolerance": scope["tolerance"],
                "status": "pass" if result.ok else "fail",
            }
        )
    return {
        "method": method,
        "scenario": scope["scenario"],
        "fixture_sha256": dataset,
        "variant": route["route"],
        "status": "pass" if all(c["status"] == "pass" for c in comparisons) else "fail",
        "comparisons": comparisons,
        "elapsed_ms": {
            "cli-methods": cli["elapsed_ms"],
            "sdk-methods": runtime["elapsed_ms"],
            "sdk-reference": reference["runtime"]["elapsed_ms"],
        },
        "timing_scope": f"CLI fit and held-out prediction. SDK CV, refit and prediction. Methods OpenMP threads: {threads}",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "fixtures", "sdk", "dispatch", "sdk-inputs", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scopes = read(args.fixtures / "manifest.json")["scenarios"]
    cli_positions = {
        row["id"]: idx for idx, row in enumerate(read(args.sdk_inputs / "cases.json"))
    }
    index = {
        path.parent.name: read(path)["cases"]
        for path in args.sdk.glob("*/comparison-index.json")
    }
    profiles = {
        profile: read(args.dispatch / f"{profile}-dispatch.json")
        for _, profile, _ in PROFILES
    }
    witnesses = {
        build: {rec["scenario"]: rec for rec in audit["observations"]}
        for build, audit in profiles.items()
    }
    rows = []
    for scope in scopes:
        for route in scope["routes"][2:]:
            label = route["route"]
            symbols = set(SYMBOLS.findall(label))
            if not symbols:
                continue
            profile, threads = next(
                (build, threads)
                for title, build, threads in PROFILES
                if label.startswith(title)
            )
            for record in index.get(scope["method"], ()):
                trace = witnesses[profile].get(record["id"])
                if not trace or trace["max_abs_vs_timed"] != 0.0:
                    continue
                calls = [call for call in trace["calls"] if call["symbol"] in symbols]
                if symbols != {call["symbol"] for call in calls}:
                    continue
                [runtime] = [
                    run["runtime"]
                    for run in record["runs"]
                    if run["id"] == f"python-{profile}"
                ]
                if (
                    profiles[profile]["library_sha256"]
                    != runtime["native_library_sha256"]
                ):
                    raise ValueError(
                        f"{profile}/{record['id']}: witness and SDK loaded different libraries"
                    )
                row = paired_row(
                    scope, route, profile, threads, record, args, cli_positions
                )
                if row is not None:
                    rows.append(
                        row
                        | {
                            "calls": calls,
                            "library_sha256": runtime["native_library_sha256"],
                        }
                    )
                    break
    counts = dict(Counter(row["status"] for row in rows))
    (args.out / "summary.json").write_text(
        json.dumps({"counts": counts, "observations": rows}, indent=2)
    )
    print(json.dumps(counts))
    return int(bool(counts.get("fail")))


if __name__ == "__main__":
    raise SystemExit(main())
