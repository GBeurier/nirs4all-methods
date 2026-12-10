# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure stock libPLS selectors in Octave and its public nirs4all SDK."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.selector_library_evidence import ALTERNATIVES

DRIVERS = Path(__file__).with_name("qualification_drivers")
LIBPLS = Path(__file__).resolve().parents[2] / "bindings" / "octave" / "libPLS_1.95"


def stage(args):
    jobs = []
    for root in args.fixtures:
        for scope in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            method, scenario = scope["method"], scope["scenario"]
            if scope["operation"] != "selection" or "libpls" not in ALTERNATIVES.get(
                method, {}
            ):
                continue
            native = next(
                route for route in scope["routes"] if route["route"] == "methods"
            )
            declared = next(
                (
                    route
                    for route in scope["routes"]
                    if route["route"] == "libPLS SDK archive"
                ),
                None,
            )
            if (
                declared
                and declared["dataset"]["sha256"] != native["dataset"]["sha256"]
            ):
                raise ValueError(
                    f"{method}/{scenario}: stock libPLS declares different input bytes"
                )
            dataset = read_record(root, native["dataset"])
            step = read_record(root, (declared or native)["recipe"])["pipeline"][0]
            fit, query = dataset["fit"], dataset["evaluate"]
            x, y, evaluate = (
                np.asarray(values, dtype=np.float32).astype("<f8")
                for values in (fit["x"], fit["y"], query["x"])
            )
            y = y.reshape(len(x), -1)
            source = args.out / method / scenario
            source.mkdir(parents=True)
            path, recipe = source / "input.f64le", source / "pipeline.json"
            values = x.tobytes() + y.tobytes() + evaluate.tobytes()
            path.write_bytes(values)
            write_json(
                recipe,
                {
                    "pipeline": [
                        {
                            "operator": "octave.qualification.reference",
                            "params": step["params"],
                        }
                    ]
                },
            )
            jobs.append(
                {
                    "operation": "selection",
                    "method": method,
                    "scenario": scenario,
                    "input_path": str(path),
                    "matrix_sha256": hashlib.sha256(values).hexdigest(),
                    "fixture_sha256": native["dataset"]["sha256"],
                    "sample_ids": query["sample_ids"],
                    "x_shape": list(x.shape),
                    "y_shape": list(y.shape),
                    "query_shape": list(evaluate.shape),
                    "folds": [],
                    "recipes": {"reference": str(recipe)},
                    "parameters": {"reference": step["params"]},
                }
            )
    return jobs


def observation(job, row, mode):
    method = job["method"]
    package, symbol, _, reason = ALTERNATIVES[method]["libpls"]
    result = {key: job[key] for key in ("method", "scenario", "fixture_sha256")}
    result.update(
        mode=mode,
        binding_route="octave",
        build="dev-release",
        role="third_party",
        implementation=symbol,
    )
    if "error" in row:
        return {**result, "status": "error", "reason": row["error"]}
    if row["matrix_sha256"] != job["matrix_sha256"]:
        raise ValueError(
            f"{method}/{job['scenario']}: Octave loaded different input bytes"
        )
    measured = row["reference"]
    raw_columns = measured["selected_columns"]
    columns = raw_columns if isinstance(raw_columns, list) else [raw_columns]
    values = np.asarray(measured["values"], dtype=np.float64).reshape(
        len(job["sample_ids"]), -1
    )
    query = np.fromfile(job["input_path"], dtype="<f8")[
        -np.prod(job["query_shape"]) :
    ].reshape(job["query_shape"])
    if not np.array_equal(values, query[:, columns]):
        raise ValueError(
            f"{method}/{job['scenario']}: the reported columns differ from the held-out projection"
        )
    result.update(
        status="ok",
        elapsed_ms=measured["elapsed_ms"],
        version=f"{package} 1.95 · Octave {row['octave']}",
        output={
            "sample_ids": job["sample_ids"],
            "selected_columns": columns,
            "values": values.tolist(),
        },
        timing_scope="Stock libPLS variable selection and held-out projection",
        difference=reason,
    )
    if mode == "sdk":
        proof = hashlib.sha256(
            Path(job["recipes"]["reference"]).read_bytes()
        ).hexdigest()
        if measured["recipe_sha256"] != proof:
            raise ValueError(
                f"{method}/{job['scenario']}: the SDK executed different recipe bytes"
            )
        result["sdk_execution"] = {
            "entry_point": "nirs4all.runHostPipeline",
            "recipe_format": "json",
            "recipe_sha256": proof,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("octave", "octave-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fixtures", required=True, action="append", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    jobs = stage(args)
    request = args.out / "request.json"
    write_json(request, jobs)
    rows = []
    for mode in ("cli", "sdk"):
        response = args.out / f"{mode}.json"
        env = os.environ | {
            "OCTAVE_PATH": os.pathsep.join(
                map(str, (DRIVERS, LIBPLS, args.octave_sdk))
            ),
            "N4M_SELECTOR_MODE": mode,
            "N4M_SELECTOR_REQUEST": str(request),
            "N4M_SELECTOR_RESPONSE": str(response),
        }
        with (args.out / f"{mode}.log").open("w") as log:
            subprocess.run(
                [
                    args.octave,
                    "--norc",
                    "--quiet",
                    "--eval",
                    "octave_reference(getenv('N4M_SELECTOR_MODE'), getenv('N4M_SELECTOR_REQUEST'), getenv('N4M_SELECTOR_RESPONSE'))",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        rows.extend(
            observation(job, row, mode)
            for job, row in zip(jobs, json.loads(response.read_bytes()), strict=True)
        )
    write_json(args.out / "summary.json", {"observations": rows})


if __name__ == "__main__":
    main()
