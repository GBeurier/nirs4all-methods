# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run typed calibration and split fixtures in Python with one pinned native build."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.run_reference_typed_fixtures import (
    DIRECT,
    OPERATIONS,
    operands,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions


def main():
    from n4m._ffi import library_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--build", required=True)
    parser.add_argument(
        "--operation",
        required=True,
        choices=("folds", "classification", "selection", "diagnostics", "retention"),
    )
    args = parser.parse_args()
    library = Path(library_path()).resolve(strict=True)
    if library != args.library.resolve(strict=True):
        raise ValueError(f"Python loaded {library}, expected {args.library}")
    native, sdk = runtime_versions(library)
    if (
        native["library_revision"] != args.revision
        or native["native_library_sha256"]
        != hashlib.sha256(library.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "The direct library receipt differs from the requested library"
        )
    args.out.mkdir(parents=True)
    observations = []
    for scope in json.loads((args.fixtures / "manifest.json").read_bytes())[
        "scenarios"
    ]:
        if scope["operation"] != args.operation:
            continue
        method, scenario = scope["method"], scope["scenario"]
        record = next(route for route in scope["routes"] if route["route"] == "methods")
        inputs, recipes = operands(scope, args.fixtures)
        recipe = recipes["methods"]
        for mode in ("cli", "sdk"):
            row = {
                "method": method,
                "scenario": scenario,
                "fixture_sha256": record["dataset"]["sha256"],
                "binding_route": "python",
                "mode": mode,
                "build": args.build,
            }
            try:
                if mode == "cli":
                    started = perf_counter()
                    output = DIRECT[args.operation](inputs, recipe)
                    elapsed = (perf_counter() - started) * 1000
                    boundary = "Direct Python binding and output capture"
                else:
                    output, receipt, elapsed = OPERATIONS[args.operation](
                        scenario, inputs, recipe
                    )
                    row["sdk_execution"] = receipt["sdk_execution"]
                    boundary = "Public Python SDK recipe and output capture"
                row.update(
                    status="ok",
                    output=output,
                    elapsed_ms=elapsed,
                    timing_scope=boundary,
                )
            except (
                ArithmeticError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                row.update(status="error", reason=str(error))
            if args.operation == "retention":
                observation = {
                    key: row[key] for key in ("method", "scenario", "fixture_sha256")
                }
                if row["status"] == "ok":
                    observation["runs"] = [
                        {
                            **row,
                            "id": f"{mode}-retention-python-{args.build}",
                            "implementation": "n4m · python",
                            "role": "binding",
                        }
                    ]
                else:
                    observation.update(variant=f"{mode} Python {args.build}", reason=row["reason"])
                observations.append(observation)
            else:
                observations.append(row)
    write_json(
        args.out / "summary.json",
        {"observations": observations, "runtime": {**native, **sdk}},
    )


if __name__ == "__main__":
    main()
