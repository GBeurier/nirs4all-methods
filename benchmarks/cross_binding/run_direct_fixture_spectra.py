# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the Methods bindings directly on the same fixtures as the SDK spectral lane."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.row_inputs.run_row_input_hosts import ENCODERS, measured_d
from benchmarks.cross_binding.run_archived_wasm_transforms import methods_manifest
from benchmarks.cross_binding.run_matched_direct_spectral_hosts import (
    host_output,
    output_path,
    run_hosts,
    terminal_step,
    write_array_request,
)
from benchmarks.cross_binding.spectral_replay_evidence import WASM_TERMINAL

LANGUAGES = {
    "r": "R",
    "js-wasm": "WASM",
    "octave": "GNU Octave",
    "rust-linked": "Rust linked",
    "rust-dynamic": "Rust dynamic",
}


def plan(
    source: Path,
    out: Path,
    capabilities: dict,
    archive_index: dict,
    octave_sdk: Path | None = None,
) -> tuple[list, dict]:
    requests = []
    observed = {}
    for method, entry in sorted(archive_index.items()):
        capability = capabilities[method]
        for case in entry["cases"]:
            with ZipFile(source / case["native"]) as archive:
                raw = archive.read("dataset.json")
                data = json.loads(raw)
                recipe = json.loads(archive.read("recipe.json"))
                [expected] = json.loads(archive.read("result.json"))["outputs"]
            fit, query = (data[key] for key in ("fit", "evaluate"))
            x = np.asarray(fit["x"], dtype="<f8")
            y = np.asarray(fit.get("y", np.arange(len(x))), dtype=np.float32).astype(
                "<f8"
            )
            arrays = {"X": x, "y": y, "X_eval": np.asarray(query["x"], dtype="<f8")}
            required = capability["inputs"].get("axis")
            if required == "required":
                arrays["axis"] = np.asarray(fit["axis"], dtype="<f8")
            if "target_domain" in data:
                domain = data["target_domain"]
                rows = dict(zip(domain["source_sample_ids"], domain["x"], strict=True))
                arrays["X_target"] = np.asarray(
                    [rows[key] for key in fit["sample_ids"]], dtype="<f8"
                )
            if "calibration_d" in data:
                values = measured_d(data)
                arrays["external_parameter"] = np.asarray([values[sid] for sid in fit["sample_ids"]])
                arrays["evaluate_parameter"] = np.asarray([values[sid] for sid in query["sample_ids"]])
            key = f"{method}/{case['id']}"
            step = recipe["pipeline"][0]
            encoder = ENCODERS.get(step["operator"])
            params = {"kind": encoder, **step["params"]} if encoder else step["params"]
            cell = {
                "method": method,
                "scenario": {"id": key, "parameters": params},
            }
            request, prepared = write_array_request(out, cell, capability, arrays)
            if expected["name"] == "spectra" and (
                expected["axis"] != query["axis"] or expected["axis_unit"] != query["axis_unit"]
            ):
                request["observe_axis"] = True
            if encoder == "lvse":
                request["observe_calibration"] = True
            if octave_sdk is not None:
                pipeline = prepared["directory"] / "pipeline.json"
                write_json(
                    pipeline,
                    {
                        "pipeline": [
                            {
                                "operator": method,
                                "params": {
                                    "steps": [
                                        {
                                            "method_id": method,
                                            "params": cell["scenario"]["parameters"],
                                        },
                                        {
                                            "method_id": WASM_TERMINAL[
                                                "class"
                                            ].removeprefix("n4m:"),
                                            "params": WASM_TERMINAL["params"],
                                        },
                                    ]
                                },
                            }
                        ]
                    },
                )
                request.update(
                    sdk_recipe=str(pipeline),
                    sdk_path=str(octave_sdk),
                )
            requests.append(request)
            observed[key] = {
                "fixture_sha256": hashlib.sha256(raw).hexdigest(),
                "prepared": prepared["record"],
                "expected": expected,
            }
    return requests, observed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out", "methods-sdk", "library", "octave-home", "r-library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    parser.add_argument("--octave-package", type=Path)
    parser.add_argument(
        "--octave-sdk", type=Path, help="Execute the recipe in nirs4all.runHostPipeline"
    )
    parser.add_argument("--family", choices=LANGUAGES, action="append", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.octave_sdk is not None and args.family != ["octave"]:
        parser.error("--octave-sdk requires --family octave")
    args.out.mkdir(parents=True)
    args.methods_sdk = args.methods_sdk.resolve(strict=True)
    methods = methods_manifest(args)
    requests, expected = plan(
        args.source,
        args.out,
        methods,
        json.loads((args.source / "index.json").read_bytes()),
        args.octave_sdk,
    )
    package = args.methods_sdk.parent
    library = args.library.resolve(strict=True)
    settings = {
        **vars(args),
        "wasm_package": package,
        "library": library,
        "timeout": 900,
        "expect_wasm_sha256": hashlib.sha256(
            (package / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    families = run_hosts(
        settings, args.out, requests, args.family, terminal_step(methods)
    )
    indexed = {
        host: {row["id"]: row for row in payload["cases"]}
        for host, payload in families.items()
    }
    rows = []
    mode = "sdk" if args.octave_sdk is not None else "cli"
    for request in requests:
        method, scenario = request["id"].split("/", 1)
        plan_case = expected[request["id"]]
        output = plan_case["expected"]
        wanted = np.asarray(output["values"], dtype=output["dtype"]).astype(np.float64)
        for host, attempts in indexed.items():
            entry = attempts.get(request["id"])
            actual = host_output(entry, output_path(request, host))
            row = {
                "method": method,
                "scenario": scenario,
                "variant": f"{LANGUAGES[host]} direct binding",
                "fixture_sha256": plan_case["fixture_sha256"],
                "family": host,
                "timing_scope": "Public nirs4all Octave pipeline with a terminal regressor and held-out transform"
                if mode == "sdk"
                else "Octave binding fit with a terminal regressor and held-out transform"
                if host == "octave"
                else "Direct host command after runtime load, including per-fixture input and output",
            }
            if isinstance(actual, str):
                rows.append({**row, "status": "error", "reason": actual})
                continue
            if request.get("observe_calibration"):
                result_path = output_path(request, host)
                calibration = np.fromfile(result_path.with_suffix(".bin.calibration"), dtype="<f8").reshape(
                    request["rows"], entry["cols"]
                )
                columns = np.arange(entry["cols"])
                peak = calibration[np.argmax(np.abs(calibration), axis=0), columns]
                actual *= np.copysign(1, peak)
                actual.astype("<f8").tofile(result_path)
            if request.get("observe_axis"):
                path = output_path(request, host).with_suffix(".bin.axis")
                axis = np.fromfile(path, dtype="<f8")
                unit = entry["axis_unit"]
                if isinstance(unit, list):
                    (unit,) = unit
                if unit != output["axis_unit"] or axis.shape != (len(output["axis"]),):
                    rows.append({**row, "status": "error", "reason": "The fitted axis or unit differs"})
                    continue
                if not np.allclose(axis, output["axis"], rtol=5e-12, atol=0):
                    rows.append({**row, "status": "error", "reason": "The fitted coordinates differ"})
                    continue
            actual = actual.astype(output["dtype"]).astype(np.float64)
            if actual.shape != wanted.shape:
                rows.append(
                    {
                        **row,
                        "status": "error",
                        "reason": f"output shape {actual.shape} differs from {wanted.shape}",
                    }
                )
                continue
            delta = float(np.max(np.abs(actual - wanted), initial=0))
            status = "pass" if delta == 0 else "fail"
            operand = f"{mode}-{host}"
            if mode == "sdk":
                digest = hashlib.sha256(
                    Path(request["sdk_recipe"]).read_bytes()
                ).hexdigest()
                if digest != entry["recipe_sha256"]:
                    raise ValueError(
                        f"{method}/{scenario}: Octave executed different recipe bytes"
                    )
                row["sdk_execution"] = {
                    "entry_point": "nirs4all.runHostPipeline",
                    "recipe_format": "json",
                    "recipe_sha256": digest,
                }
            rows.append(
                {
                    **row,
                    "status": status,
                    "elapsed_ms": {operand: entry["elapsed_ms"]},
                    "comparisons": [
                        {
                            "left": operand,
                            "right": "sdk-python",
                            "max_abs_error": delta,
                            "atol": 0,
                            "status": status,
                        }
                    ],
                }
            )
    counts = dict(Counter(row["status"] for row in rows))
    write_json(
        args.out / "summary.json",
        {
            "counts": counts,
            "observations": rows,
            "mode": mode,
            "runtime": {name: result["runtime"] for name, result in families.items()},
        },
    )
    print(json.dumps(counts))
    return int(set(counts) != {"pass"})


if __name__ == "__main__":
    raise SystemExit(main())
