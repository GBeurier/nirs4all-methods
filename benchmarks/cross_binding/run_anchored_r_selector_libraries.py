# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure declared selector alternatives in R and the public R SDK."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from benchmarks.cross_binding import r_typed_reference
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_selector_qualification import true_shape_recipe
from benchmarks.cross_binding.selector_library_evidence import (
    EXPECTED_VERSIONS,
    alternatives,
)
from benchmarks.parity_timing import registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, action="append", required=True)
    parser.add_argument("--alternative", action="append", required=True)
    parser.add_argument("--method", action="append")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    jobs = []
    for root in args.fixtures:
        manifest = json.loads((root / "manifest.json").read_bytes())
        for scope in manifest["scenarios"]:
            if scope["operation"] != "selection":
                continue
            method, scenario = scope["method"], scope["scenario"]
            if args.method and method not in args.method:
                continue
            routes = {route["route"]: route for route in scope["routes"]}
            native, reference = (routes[role] for role in ("methods", "reference"))
            recipe = read_record(root, reference["recipe"])
            step = recipe["pipeline"][0]
            declared = alternatives(method, step["registry_id"])
            keys = sorted(set(args.alternative) & declared.keys())
            if not keys:
                continue
            dataset = read_record(root, native["dataset"])
            fit = dataset["fit"]["x"]
            spec = registry.get_method(step["registry_id"])
            for key in keys:
                package, symbol, language, reason = declared[key]
                if language != "R":
                    continue
                operand = {
                    **recipe,
                    "pipeline": [
                        {
                            **step,
                            "operator": symbol,
                            "alternative": key,
                            "operand": "third_party",
                        },
                        *recipe["pipeline"][1:],
                    ],
                }
                case = SimpleNamespace(
                    reference_parameters=step["params"],
                    seed=int(scenario.rsplit("-", 1)[-1]),
                )
                operand, _ = true_shape_recipe(
                    operand, spec, case, (len(fit), len(fit[0]))
                )
                planned = r_typed_reference.plan(scenario, dataset, operand, args.out)
                jobs.append(
                    (
                        planned,
                        {
                            "method": method,
                            "scenario": scenario,
                            "fixture_sha256": native["dataset"]["sha256"],
                            "role": "third_party",
                            "implementation": symbol,
                            "difference": reason,
                            "binding_route": "r",
                            "build": "dev-release",
                        },
                        package,
                        key,
                    )
                )
    runs = r_typed_reference.run([job for job, *_ in jobs], args.out, args.rscript)
    rows = []
    for job, base, package, key in jobs:
        result = runs[job["recipe"]]
        if "error" in result:
            raise ValueError(f"{job['scenario']}: {key} {result['error']}")
        if result["cli"]["values"] != result["sdk"]["values"]:
            raise ValueError(
                f"{job['scenario']}: {key} selected different values in the R SDK"
            )
        for mode, record in result.items():
            versions = {**record["runtime"]["packages"], "R": record["runtime"]["R"]}
            if versions != EXPECTED_VERSIONS[key]:
                raise ValueError(
                    f"{job['scenario']}: unexpected package versions {versions}"
                )
            row = {
                **base,
                "mode": mode,
                "status": "ok",
                "version": f"{package} {versions[package]} · R {versions['R']}",
                "elapsed_ms": record["elapsed_ms"],
                "output": {**record["values"], "sample_ids": record["sample_ids"]},
                "timing_scope": "Stock variable selection and held-out projection",
            }
            if mode == "sdk":
                row["sdk_execution"] = record["receipt"]["sdk_execution"]
            rows.append(row)
    write_json(args.out / "summary.json", {"observations": rows})


if __name__ == "__main__":
    main()
