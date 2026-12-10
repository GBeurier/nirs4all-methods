# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the retention fixture on each Methods CLI and corresponding nirs4all SDK."""

import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.retention.run_retention_hosts import (
    HERE,
    case_document,
    role_params,
)
from benchmarks.cross_binding.run_archived_wasm_transforms import methods_manifest
from benchmarks.cross_binding.run_matched_direct_spectral_hosts import (
    host_output,
    output_path,
    run_hosts,
    terminal_step,
    write_array_request,
)
from benchmarks.cross_binding.run_reference_octave_fixtures import (
    DRIVER as OCTAVE_DRIVER,
)

FAMILIES = ("r", "js-wasm", "rust-dynamic", "rust-linked", "octave")


def run_sdk(
    family: str, folder: Path, scope: dict, data: dict, params: dict, args
) -> dict:
    folder.mkdir()
    document = case_document(
        scope["method"], scope["scenario"], data, params, "archived"
    )
    source = folder / "case.json"
    write_json(source, document)
    env = {
        **os.environ,
        "N4M_LIBRARY_PATH": str(args.library),
        "N4M_LIB_PATH": str(args.library),
    }
    if family == "r":
        env.update(
            R_LIBS=str(args.r_library),
            LD_PRELOAD=str(args.library),
            LD_LIBRARY_PATH=f"{args.library.parent}:{args.octave_home}/lib",
        )
        command = [
            str(args.octave_home / "bin/Rscript"),
            "--vanilla",
            str(HERE / "r_host.R"),
            str(source),
        ]
    elif family == "js-wasm":
        command = [
            args.node,
            str(HERE / "wasm_host.mjs"),
            str(source),
            str(args.core_sdk),
            str(args.methods_sdk),
        ]
    elif family.startswith("rust"):
        env.pop("N4M_LIBRARY_PATH", None)
        path = (
            args.rust_sdk_dynamic if family == "rust-dynamic" else args.rust_sdk_linked
        )
        command = [
            str(path),
            "--retention",
            str(source),
            str(args.library),
            args.revision,
        ]
    else:
        return run_octave_sdk(folder, scope, data, params, args)
    started = perf_counter()
    result = subprocess.run(
        command, env=env, text=True, capture_output=True, check=False, timeout=60
    )
    wall_ms = (perf_counter() - started) * 1000
    (folder / "sdk.log").write_text(result.stderr)
    if result.returncode:
        return {"error": result.stderr[-400:].strip()}
    lines = result.stdout.splitlines()
    report = json.loads(next(line for line in reversed(lines) if line.startswith("{")))
    write_json(folder / "sdk.json", report)
    pipeline = source.with_suffix(".json.pipeline.json")
    recipe = pipeline if pipeline.is_file() else source
    digest = hashlib.sha256(recipe.read_bytes()).hexdigest()
    expected = report.get("runtime", {}).get(
        "sdk_recipe_sha256", report.get("case_sha256")
    )
    if expected != digest:
        raise ValueError(
            f"{scope['scenario']}: {family} did not attest the recipe it received"
        )
    return {
        "output": report["output"],
        "elapsed_ms": report.get("runtime", {}).get("elapsed_ms", wall_ms),
        "timing_scope": "Rust SDK process receiving the JSON case"
        if family.startswith("rust")
        else "Public SDK calibration fit and keep mask",
        "sdk_execution": {
            "entry_point": report["api"],
            "recipe_format": "json",
            "recipe_sha256": digest,
        },
    }


def run_octave_sdk(folder, scope, data, params, args):
    x, y = (np.asarray(data["fit"][name], dtype="<f8") for name in ("x", "y"))
    blob = x.tobytes() + y.tobytes() + x.tobytes()
    digest = hashlib.sha256(blob).hexdigest()
    binary, recipe, request, response = (
        folder / name
        for name in ("inputs.f64le", "pipeline.json", "request.json", "sdk.json")
    )
    binary.write_bytes(blob)
    write_json(
        recipe,
        {"pipeline": [{"operator": "octave.qualification.methods", "params": params}]},
    )
    write_json(
        request,
        [
            {
                "method": scope["method"],
                "operation": "retention",
                "folds": [],
                "input_path": str(binary),
                "x_shape": x.shape,
                "y_shape": y.shape,
                "query_shape": x.shape,
                "recipes": {"methods": str(recipe)},
                "parameters": {"methods": params},
            }
        ],
    )
    env = {
        **os.environ,
        "OCTAVE_PATH": os.pathsep.join(
            map(str, (OCTAVE_DRIVER, args.octave_package, args.octave_sdk))
        ),
        "OCTAVE_HOME": str(args.octave_home),
        "OCTAVE_EXEC_HOME": str(args.octave_home),
        "N4M_REQUEST": str(request),
        "N4M_RESPONSE": str(response),
        "LD_PRELOAD": str(args.library),
        "N4M_ANCHORED_LIBRARY_SHA256": hashlib.sha256(
            args.library.read_bytes()
        ).hexdigest(),
    }
    with (folder / "sdk.log").open("w") as log:
        command = [
            str(args.octave_home / "bin/octave-cli"),
            "--quiet",
            "--norc",
            "--eval",
            'octave_reference("sdk", getenv("N4M_REQUEST"), getenv("N4M_RESPONSE"))',
        ]
        result = subprocess.run(
            command,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=60,
        )
    if result.returncode:
        return {"error": (folder / "sdk.log").read_text()[-400:].strip()}
    [record] = json.loads(response.read_bytes())
    if "error" in record:
        return record
    run = record["methods"]
    if (
        record["matrix_sha256"] != digest
        or run["recipe_sha256"] != hashlib.sha256(recipe.read_bytes()).hexdigest()
    ):
        raise ValueError(
            f"{scope['scenario']}: Octave received different recipe or training data"
        )
    return {
        "output": {"sample_ids": data["fit"]["sample_ids"], "values": run["values"]},
        "elapsed_ms": run["elapsed_ms"],
        "timing_scope": "Public Octave SDK calibration fit and keep mask",
        "sdk_execution": {
            "entry_point": "nirs4all.runHostPipeline",
            "recipe_format": "json",
            "recipe_sha256": run["recipe_sha256"],
        },
    }


def compare(scope, family, cli, sdk, baseline):
    row = {k: scope[k] for k in ("method", "scenario", "operation")}
    row.update(
        fixture_sha256=scope["routes"][0]["dataset"]["sha256"],
        variant=f"{family} calibration retention",
    )
    if isinstance(cli, str) or "error" in sdk:
        return {
            **row,
            "status": "error",
            "reason": {
                "cli": cli if isinstance(cli, str) else None,
                "sdk": sdk.get("error"),
            },
        }
    wanted = baseline["sdk-methods"]["output"]
    observed = sdk["output"]
    if observed["sample_ids"] != wanted["sample_ids"]:
        raise ValueError(f"{scope['scenario']}: different retention sample identities")
    operands = {
        "cli-methods": np.asarray(cli).reshape(-1).astype(bool),
        "sdk-methods": np.asarray(observed["values"], dtype=bool),
        "sdk-python": np.asarray(wanted["values"], dtype=bool),
    }
    edges = []
    for left, right in (
        ("cli-methods", "sdk-methods"),
        ("cli-methods", "sdk-python"),
        ("sdk-methods", "sdk-python"),
    ):
        delta = int(np.count_nonzero(operands[left] != operands[right]))
        edges.append(
            {
                "left": left,
                "right": right,
                "membership_differences": delta,
                "status": "pass" if delta == 0 else "fail",
            }
        )
    return {
        **row,
        "comparisons": edges,
        "status": "pass" if all(edge["status"] == "pass" for edge in edges) else "fail",
        "timing_scope": sdk["timing_scope"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fixtures",
        "canonical",
        "out",
        "methods-sdk",
        "core-sdk",
        "library",
        "octave-home",
        "octave-package",
        "octave-sdk",
        "r-library",
        "rust-linked",
        "rust-dynamic",
        "rust-sdk-linked",
        "rust-sdk-dynamic",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--build-id", default="dev-release")
    parser.add_argument("--family", choices=FAMILIES, action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    args.methods_sdk = args.methods_sdk.resolve(strict=True)
    args.library = args.library.resolve(strict=True)
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    capabilities = methods_manifest(args)
    package = args.methods_sdk.parent
    requests, work = [], {}
    for scope in manifest["scenarios"]:
        if scope["operation"] != "retention":
            continue
        fixture = scope["routes"][0]
        data = read_record(args.fixtures, fixture["dataset"])
        record = read_record(args.fixtures, fixture["recipe"])
        method, scenario = scope["method"], scope["scenario"]
        params = role_params(method, record["pipeline"][0]["params"])
        key = f"{method}/{scenario}"
        x, y = (np.asarray(data["fit"][name], dtype="<f8") for name in ("x", "y"))
        entry = {"method": method, "scenario": {"id": key, "parameters": params}}
        request, _ = write_array_request(
            args.out, entry, capabilities[method], {"X": x, "y": y}
        )
        requests.append({**request, "operation": "retention"})
        work[key] = (scope, data, params)
    settings = {
        **vars(args),
        "wasm_package": package,
        "timeout": 300,
        "expect_wasm_sha256": hashlib.sha256(
            (package / "n4m.wasm").read_bytes()
        ).hexdigest(),
    }
    families = args.family or FAMILIES
    direct = run_hosts(
        settings, args.out, requests, list(families), terminal_step(capabilities)
    )
    indexed = {
        family: {row["id"]: row for row in result["cases"]}
        for family, result in direct.items()
    }
    rows = []
    for request in requests:
        scope, data, params = work[request["id"]]
        method, scenario = scope["method"], scope["scenario"]
        checksum = scope["routes"][0]["dataset"]["sha256"]
        baseline = json.loads(
            (args.canonical / f"{checksum[:12]}-{method}-{scenario}.json").read_bytes()
        )
        for family in families:
            record = indexed[family].get(request["id"])
            cli = host_output(record, output_path(request, family))
            sdk = run_sdk(
                family,
                args.out / f"{family}-{method}-{scenario}",
                scope,
                data,
                params,
                args,
            )
            result = compare(scope, family, cli, sdk, baseline)
            if result["status"] in {"pass", "fail"}:
                result["elapsed_ms"] = {
                    "cli-methods": record["elapsed_ms"],
                    "sdk-methods": sdk["elapsed_ms"],
                    "sdk-python": baseline["sdk-methods"]["elapsed_ms"],
                }
                result["runs"] = [
                    {
                        "id": f"{mode}-{family}-{args.build_id}",
                        "mode": mode,
                        "implementation": f"n4m · {family}",
                        "role": "binding",
                        "binding_route": family.replace("-", "_"),
                        "build": args.build_id,
                        "elapsed_ms": result["elapsed_ms"][f"{mode}-methods"],
                        "timing_scope": "Direct calibration fit and keep mask"
                        if mode == "cli"
                        else sdk["timing_scope"],
                        "output": {
                            "sample_ids": data["fit"]["sample_ids"],
                            "values": values,
                        },
                        **receipt,
                    }
                    for mode, values, receipt in (
                        ("cli", np.asarray(cli).reshape(-1).astype(bool).tolist(), {}),
                        (
                            "sdk",
                            sdk["output"]["values"],
                            {"sdk_execution": sdk["sdk_execution"]},
                        ),
                    )
                ]
            rows.append(result)
            print(
                method,
                scenario,
                family,
                result["status"],
                result.get("reason", ""),
                flush=True,
            )
    counts = dict(Counter(row["status"] for row in rows))
    write_json(args.out / "summary.json", {"counts": counts, "observations": rows})
    return int(set(counts) != {"pass"})


if __name__ == "__main__":
    raise SystemExit(main())
