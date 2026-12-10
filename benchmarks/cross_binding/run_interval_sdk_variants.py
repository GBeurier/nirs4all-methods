# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure interval-selector variants with the same explicit calibration fold IDs."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.report_reference_campaign import HOST_ROUTES, read
from benchmarks.cross_binding.run_archived_selection_hosts import (
    DRIVERS,
    run_r,
    run_wasm,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import methods_manifest
from benchmarks.cross_binding.run_matched_direct_spectral_hosts import (
    host_output,
    output_path,
    run_hosts,
    terminal_step,
    write_array_request,
)

FAMILIES = ("r", "js-wasm", "rust-dynamic", "rust-linked", "octave")
METHOD = "selection.interval"
ROLE = "selection.interval_select"


def load_partitions(data: dict) -> tuple[np.ndarray, ...]:
    return tuple(
        np.asarray(data[partition][key], dtype="<f8")
        for partition, key in (("fit", "x"), ("fit", "y"), ("evaluate", "x"))
    )


def octave_sdk(folder, args, data, params):
    x, y, query = load_partitions(data)
    recipe = folder / "octave.json"
    write_json(
        recipe,
        {"pipeline": [{"operator": "octave.qualification.methods", "params": params}]},
    )
    raw = x.tobytes() + y.tobytes() + query.tobytes()
    binary, request, response = (
        folder / name
        for name in ("octave.f64le", "octave-plan.json", "octave-result.json")
    )
    binary.write_bytes(raw)
    write_json(
        request,
        [
            {
                "method": ROLE,
                "operation": "native-selection",
                "input_path": str(binary),
                "x_shape": x.shape,
                "y_shape": y.shape,
                "query_shape": query.shape,
                "folds": [],
                "fold_ids": data["fit"]["fold_ids"],
                "recipes": {"methods": str(recipe)},
                "parameters": {"methods": params},
            }
        ],
    )
    env = {
        **os.environ,
        "OCTAVE_PATH": os.pathsep.join(
            map(str, (DRIVERS, args.octave_package, args.octave_sdk))
        ),
        "OCTAVE_HOME": str(args.octave_home),
        "OCTAVE_EXEC_HOME": str(args.octave_home),
        "N4M_REQUEST": str(request),
        "N4M_RESPONSE": str(response),
    }
    child = subprocess.run(
        [
            str(args.octave_home / "bin/octave-cli"),
            "--quiet",
            "--norc",
            "--eval",
            'octave_reference("sdk", getenv("N4M_REQUEST"), getenv("N4M_RESPONSE"))',
        ],
        env=env,
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    (folder / "octave-sdk.log").write_text(child.stdout + child.stderr)
    [result] = read(response)
    if "error" in result:
        raise RuntimeError(result["error"])
    sdk = result["methods"]
    if (
        result["matrix_sha256"] != hashlib.sha256(raw).hexdigest()
        or sdk["recipe_sha256"] != hashlib.sha256(recipe.read_bytes()).hexdigest()
    ):
        raise ValueError("Octave received different operands")
    return {"sample_ids": data["evaluate"]["sample_ids"], **sdk}


def rust_sdk(args, family, dataset, recipe):
    binary = args.rust_sdk_linked if family == "rust-linked" else args.rust_sdk_dynamic
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"N4M_LIBRARY_PATH", "LD_PRELOAD", "LD_LIBRARY_PATH"}
    }
    command = [
        str(binary),
        "--selector",
        str(dataset),
        str(recipe),
        str(args.library),
        args.revision,
    ]
    child = subprocess.run(
        command, env=env, check=False, capture_output=True, text=True, timeout=60
    )
    if child.returncode:
        raise RuntimeError(child.stderr)
    result = json.loads(child.stdout)
    for name, path in (("dataset", dataset), ("recipe", recipe)):
        if result[f"{name}_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"{family}: different {name} file")
    return result


def compare(cli, sdk, baseline):
    operands = {
        "cli-methods": np.asarray(cli),
        "sdk-methods": np.asarray(sdk["values"], dtype=np.float64),
    }
    for arm in ("cli-reference", "sdk-reference"):
        result = baseline[arm]["output"]
        if result["sample_ids"] != sdk["sample_ids"]:
            raise ValueError(
                "Selection outputs have different evaluation sample identities"
            )
        operands[arm] = np.asarray(result["values"])
    edges = []
    for left, right in (
        ("cli-methods", "sdk-methods"),
        ("cli-methods", "cli-reference"),
        ("sdk-methods", "sdk-reference"),
        ("cli-reference", "sdk-reference"),
    ):
        actual, expected = operands[left], operands[right]
        delta = float(np.max(np.abs(actual.reshape(expected.shape) - expected)))
        edges.append(
            {
                "left": left,
                "right": right,
                "max_absolute_error": delta,
                "tolerance": 0.0,
                "status": "pass" if delta == 0 else "fail",
            }
        )
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixtures",
        "canonical",
        "out",
        "methods-sdk",
        "wasm-core-sdk",
        "library",
        "octave-home",
        "octave-package",
        "octave-sdk",
        "r-library",
        "r-sdk-source",
        "rust-linked",
        "rust-dynamic",
        "rust-sdk-linked",
        "rust-sdk-dynamic",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    args.methods_sdk, args.library = (
        args.methods_sdk.resolve(strict=True),
        args.library.resolve(strict=True),
    )
    args.native_library = args.library
    args.library_sha = hashlib.sha256(args.library.read_bytes()).hexdigest()
    args.rscript = str(args.octave_home / "bin/Rscript")
    manifest = methods_manifest(args)
    package = args.methods_sdk.parent
    terminal = terminal_step(manifest)
    requests, jobs = [], []
    locations = {}
    for scope in read(args.fixtures / "manifest.json")["scenarios"]:
        method, scenario = scope["method"], scope["scenario"]
        if method != METHOD or not scenario.startswith("interval_select-"):
            continue
        fixture = scope["routes"][0]
        data = read_record(args.fixtures, fixture["dataset"])
        native = read_record(args.fixtures, fixture["recipe"])
        params = native["pipeline"][0]["params"]
        folder = args.out / scenario
        folder.mkdir()
        dataset = args.fixtures / fixture["dataset"]["path"]
        recipe = folder / "pipeline.json"
        [role_file] = [
            route["recipe"]["path"]
            for route in scope["routes"]
            if route["route"] == "R SDK archive"
        ]
        recipe.write_bytes((args.fixtures / role_file).read_bytes())
        key = f"{method}/{scenario}"
        x, y, query = load_partitions(data)
        entry = {"method": ROLE, "scenario": {"id": key, "parameters": params}}
        request, _ = write_array_request(
            args.out, entry, manifest[ROLE], {"X": x, "y": y, "X_eval": query}
        )
        requests.append(
            {**request, "fit_inputs": {"fold_ids": data["fit"]["fold_ids"]}}
        )
        jobs.append((key, dataset, recipe, True))
        locations[key] = (scope, data, folder, dataset, recipe, params)
    settings = {
        **vars(args),
        "wasm_package": package,
        "timeout": 300,
        "expect_wasm_sha256": hashlib.sha256(
            (package / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    direct = run_hosts(settings, args.out, requests, list(FAMILIES), terminal)
    indexed = {
        family: {row["id"]: row for row in result["cases"]}
        for family, result in direct.items()
    }
    sdks = {}
    for family, execute in (("r", run_r), ("js-wasm", run_wasm)):
        runtime, records = execute(args, jobs, args.out)
        write_json(
            args.out / f"{family}-sdk.json", {"runtime": runtime, "results": records}
        )
        sdks[family] = {row["id"]: row for row in records}
    rows = []
    for request in requests:
        key = request["id"]
        scope, data, folder, dataset, recipe, params = locations[key]
        checksum = scope["routes"][0]["dataset"]["sha256"]
        scenario = scope["scenario"]
        baseline = read(args.canonical / f"{checksum[:12]}-{METHOD}-{scenario}.json")
        for family in FAMILIES:
            record = indexed[family][key]
            cli = host_output(record, output_path(request, family))
            if isinstance(cli, str):
                raise ValueError(f"{key} / {family}: {cli}")
            if family in sdks:
                sdk = sdks[family][key]
            elif family == "octave":
                sdk = octave_sdk(folder, args, data, params)
            else:
                sdk = rust_sdk(args, family, dataset, recipe)
            if "refusal" in sdk:
                raise RuntimeError(f"{key} / {family}: {sdk['refusal']}")
            edges = compare(cli, sdk, baseline)
            status = (
                "pass" if all(edge["status"] == "pass" for edge in edges) else "fail"
            )
            row = {
                "method": METHOD,
                "scenario": scenario,
                "variant": HOST_ROUTES[family],
                "status": status,
                "fixture_sha256": checksum,
                "comparisons": edges,
                "elapsed_ms": {
                    "cli-methods": record["elapsed_ms"],
                    "sdk-methods": sdk["elapsed_ms"],
                    **{
                        arm: baseline[arm]["elapsed_ms"]
                        for arm in ("cli-reference", "sdk-reference")
                    },
                },
                "timing_scope": "Calibration fit using explicit fold IDs and held-out projection",
            }
            write_json(folder / f"{family}-measurement.json", row)
            rows.append(row)
            print(scenario, family, status, flush=True)
    counts = dict(Counter(row["status"] for row in rows))
    write_json(args.out / "summary.json", {"counts": counts, "observations": rows})
    return int(set(counts) != {"pass"})


if __name__ == "__main__":
    raise SystemExit(main())
