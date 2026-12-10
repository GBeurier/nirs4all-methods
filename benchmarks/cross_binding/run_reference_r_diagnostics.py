# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the declared independent R diagnostic libraries through the CLI and R SDK."""

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import sdk_diagnostic_profiles
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_r_diagnostic_cohort import run_r


def packed_fields(raw: dict, reference: dict, step: dict) -> dict:
    if "packed" not in raw:
        return raw["fields"]
    case = sdk_diagnostic_profiles.profiles()[step["entry"], step["label"]]
    values = np.asarray(raw["packed"], dtype=np.float64)
    fields = sdk_diagnostic_profiles.unpack(case, values)
    return {
        name: {"shape": array.shape, "values": array.reshape(-1).tolist()}
        for name, array in fields.items()
        if name in reference["fields"]
    }


def measure(scope, host, cli, sdk, python):
    row = {key: scope[key] for key in ("method", "scenario", "operation")}
    row.update(fixture_sha256=host["fixture_sha256"], variant=host["variant"])
    if sdk.get("refused") is not None:
        return {**row, "status": "error", "reason": sdk["refused"]}
    source = Path(host["pipeline_source"])
    if (
        sdk["runtime"]["sdk_execution"]["recipe_sha256"]
        != hashlib.sha256(source.read_bytes()).hexdigest()
    ):
        raise ValueError(
            f"{scope['scenario']}: the R SDK executed different recipe bytes"
        )
    step = host["recipe"]["pipeline"][0]
    primary = "sdk-reference" if step["role"] == "reference" else "sdk-methods"
    baseline = python[primary]["output"]
    decoded = {
        mode: packed_fields(result, baseline, step)
        for mode, result in (("cli-r", cli), ("sdk-r", sdk))
    }
    decoded["sdk-python-reference"] = baseline["fields"]
    if (
        cli["fit_ids"] != sdk["observations"]["fit_ids"]
        or cli["fit_ids"] != host["dataset"]["fit"]["sample_ids"]
    ):
        raise ValueError(
            f"{scope['scenario']}: misaligned R diagnostic calibration inputs"
        )
    tolerance = baseline.get("comparison_tolerance") or {}
    edges = []
    for left, right in (
        ("cli-r", "sdk-r"),
        ("cli-r", "sdk-python-reference"),
        ("sdk-r", "sdk-python-reference"),
    ):
        for name, field in decoded[left].items():
            if name not in decoded[right]:
                continue
            observed = np.asarray(field["values"], dtype=np.float64)
            expected = np.asarray(decoded[right][name]["values"], dtype=np.float64)
            bounds = tolerance.get("field_overrides", {}).get(name, tolerance)
            atol = bounds.get("atol", 0) if right != "sdk-r" else 0
            rtol = bounds.get("rtol", 0) if right != "sdk-r" else 0
            present = np.isfinite(observed) & np.isfinite(expected)
            delta = float(
                np.max(np.abs(observed[present] - expected[present]), initial=0)
            )
            passed = np.allclose(
                observed, expected, atol=atol, rtol=rtol, equal_nan=True
            )
            edges.append(
                {
                    "left": left,
                    "right": right,
                    "field": name,
                    "max_abs_error": delta,
                    "atol": atol,
                    "rtol": rtol,
                    "status": "pass" if passed else "fail",
                }
            )
    if not edges:
        return {**row, "status": "error", "reason": "No shared output fields"}
    return {
        **row,
        "status": "pass" if all(edge["status"] == "pass" for edge in edges) else "fail",
        "comparisons": edges,
        "elapsed_ms": {
            "cli-r": cli["elapsed_ms"],
            "sdk-r": sdk["runtime"]["elapsed_ms"],
            "sdk-python-reference": python[primary]["elapsed_ms"],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "current-python", "out", "native-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument(
        "--binding",
        action="store_true",
        help="Measure the published Methods R binding recipes",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    recipes = args.out / "recipes"
    recipes.mkdir()
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    work = []
    for scope in manifest["scenarios"]:
        if scope["operation"] != "diagnostics":
            continue
        fixture = scope["routes"][0]["dataset"]
        for entry in scope["routes"][2:]:
            if (
                entry["language"] != "R"
                or (entry["route"] == "Methods R binding (n4m)") != args.binding
            ):
                continue
            recipe = read_record(args.fixtures, entry["recipe"])
            if recipe.get("profile") != "r-sdk-diagnostics-v1":
                continue
            if entry["dataset"]["sha256"] != fixture["sha256"]:
                raise ValueError(
                    f"{scope['scenario']}: the R reference declares different input bytes"
                )
            identifier = f"{scope['method']}-{scope['scenario']}"
            work.append(
                (
                    scope,
                    {
                        "id": identifier,
                        "recipe": recipe,
                        "variant": entry["route"],
                        "measure": True,
                        "pipeline_source": str(recipes / f"{identifier}.json"),
                        "fixture_sha256": fixture["sha256"],
                        "dataset": read_record(args.fixtures, fixture),
                    },
                )
            )
    library = args.native_library.resolve(strict=True)
    settings = {
        "rscript": args.rscript,
        "env": {
            **os.environ,
            "LD_PRELOAD": str(library),
            "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(library),
        },
    }
    measured = {}
    for mode, kind in (("cli", "standalone"), ("sdk", "campaign")):
        measured[mode] = run_r(
            settings,
            {"kind": kind, "routes": [host for _, host in work], "timing_repeats": 3},
        )
        write_json(args.out / f"{mode}.json", measured[mode])
    results = []
    for (scope, job), cli, sdk in zip(
        work, measured["cli"]["runs"], measured["sdk"]["runs"], strict=True
    ):
        filename = f"{job['fixture_sha256'][:12]}-{job['id']}.json"
        candidates = sorted(args.current_python.glob(f"typed-diagnostics*/{filename}"))
        baseline = next(
            json.loads(p.read_bytes())
            for p in candidates
            if "sdk-reference" in json.loads(p.read_bytes())
        )
        results.append(measure(scope, job, cli, sdk, baseline))
    counts = dict(Counter(row["status"] for row in results))
    write_json(args.out / "summary.json", {"counts": counts, "observations": results})
    print(json.dumps(counts))
    return int(set(counts) != {"pass"})


if __name__ == "__main__":
    raise SystemExit(main())
