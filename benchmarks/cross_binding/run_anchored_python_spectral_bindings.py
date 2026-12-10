# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Capture the Python binding for a single build and execution mode."""

import argparse
import json
from collections import Counter
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_augmentation_qualification import (
    CAPTURE,
    direct_augmentation,
    sdk_augmentation,
)
from benchmarks.cross_binding.run_reference_transform_fixtures import direct_transform
from benchmarks.cross_binding.run_transform_qualification import (
    library_path,
    runtime_versions,
    sdk_transform,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("cli", "sdk"), required=True)
    args = parser.parse_args()
    native, sdk = runtime_versions(Path(library_path()).resolve())
    outcomes = []
    for root in args.fixtures:
        for scope in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            if scope["operation"] != "spectra":
                continue
            fixture = next(
                route for route in scope["routes"] if route["route"] == "methods"
            )
            dataset = read_record(root, fixture["dataset"])
            recipe = read_record(root, fixture["recipe"])
            augmentation = recipe["pipeline"][-1]["operator"] == CAPTURE
            run = {
                "method": scope["method"],
                "scenario": scope["scenario"],
                "fixture_sha256": fixture["dataset"]["sha256"],
                "mode": args.mode,
            }
            try:
                if args.mode == "sdk":
                    execute = sdk_augmentation if augmentation else sdk_transform
                    output, receipt, elapsed = execute(
                        scope["scenario"], dataset, recipe
                    )
                    run["sdk_execution"] = receipt["sdk_execution"]
                elif augmentation:
                    output, elapsed = direct_augmentation(
                        scope["scenario"], dataset, recipe
                    )
                else:
                    output, elapsed = direct_transform(dataset, recipe)
                run.update(output=output, elapsed_ms=elapsed)
            except (
                ArithmeticError,
                AssertionError,
                AttributeError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                run["error"] = str(error)
            outcomes.append(run)
    write_json(args.out, {"runtime": {**native, **sdk}, "observations": outcomes})
    print(
        json.dumps(
            Counter("error" if "error" in row else "measured" for row in outcomes)
        )
    )


if __name__ == "__main__":
    main()
