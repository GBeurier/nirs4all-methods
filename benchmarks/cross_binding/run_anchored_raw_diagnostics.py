# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure raw-X diagnostics through standalone bindings and the public Core SDK."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as direct
from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source
from benchmarks.cross_binding.pipeline_qualification import OWNER, write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_archived_selection_hosts import native_manifest
from benchmarks.cross_binding.run_diagnostic_procedure_hosts import (
    Refused,
    field_from_output,
    method_params,
    project_fields,
    ranking_field,
    run_rust,
    run_wasm,
    rust_request,
    wasm_request,
)
from benchmarks.cross_binding.run_diagnostic_qualification import (
    archive_parameters,
    decode_tensor,
)
from benchmarks.cross_binding.standalone_diagnostic_bindings import (
    category_inputs,
    typed_host_outputs,
)


def stage(args, available, anchors):
    from benchmarks.cross_binding.qualify_raw_procedures_python import (
        admitted_procedures,
        build_dsl,
        raw_input_envelope,
    )

    admitted = set(admitted_procedures())
    sdk, cli, fixtures = [], [], {}
    for root in args.fixtures:
        for scope in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            method, scenario = scope["method"], scope["scenario"]
            if scope["operation"] != "diagnostics" or f"n4m:{method}" not in admitted:
                continue
            route = next(
                route for route in scope["routes"] if route["route"] == "methods"
            )
            digest = route["dataset"]["sha256"]
            anchor = anchors.get((method, scenario, digest))
            if anchor is None:
                continue
            data = read_record(root, route["dataset"])
            [step] = read_record(root, route["recipe"])["pipeline"]
            if (
                data.get("auxiliary")
                or set(data["fit"]) != {"sample_ids", "x"}
                or "evaluate" in data
                or step["entry"] != method
            ):
                continue
            params = archive_parameters(step["parameters"], decode=True)
            if category_inputs(method, params):
                continue
            params, _ = method_params(method, params)
            fit = data["fit"]
            x = np.ascontiguousarray(decode_tensor(fit["x"]), dtype="<f8")
            if x.ndim != 2 or not np.isfinite(x).all():
                continue
            ids = fit["sample_ids"]
            identity = {
                "owner": OWNER,
                "schema": f"{OWNER}.pipeline-qualification.dataset",
                "schema_version": 1,
                "fingerprint_profile": "sha256.raw.v1",
                "fingerprint": digest,
            }
            label = f"{method}/{scenario}"
            envelope = raw_input_envelope(
                identity, f"fixture:{digest[:16]}", ids, x.shape[1]
            )
            dsl = build_dsl(envelope, method, params)
            runtime = {"js-wasm": "wasm", "octave": "octave"}.get(args.family, "rust")
            dsl["steps"][0]["metadata"]["controller_id"] = (
                f"controller:methods.{runtime}.diagnostic-chart"
            )
            dsl_text = json.dumps(dsl, allow_nan=False)
            folder = args.out / method / scenario
            folder.mkdir(parents=True)
            (folder / "pipeline.json").write_text(dsl_text)
            values = x.tobytes()
            path = folder / "x.f64le"
            path.write_bytes(values)
            sdk.append(
                {
                    "id": label,
                    "method": method,
                    "params": params,
                    "sample_ids": ids,
                    "x": {
                        "shape": list(x.shape),
                        "f64le_file": str(path),
                        "sha256": hashlib.sha256(values).hexdigest(),
                    },
                    "dsl_text": dsl_text,
                    "envelope_text": json.dumps(envelope),
                    "dataset_identity": identity,
                    "package_id": f"package:fixture.{digest[:16]}",
                }
            )
            cell = {"method": method, "scenario": {"id": label, "parameters": params}}
            request, _ = direct.write_array_request(
                args.out / "cli-inputs", cell, available[method], {"X": x}
            )
            cli.append({**request, "operation": "procedure"})
            fixtures[label] = (
                {"method": method, "scenario": scenario, "fixture_sha256": digest},
                anchor,
                dsl_text,
            )
    return sdk, cli, fixtures


def observe(args, fixture, mode, row):
    identity, anchor, dsl_text = fixture
    result = {
        **identity,
        "mode": mode,
        "binding_route": args.family.replace("-", "_"),
        "build": args.build,
    }
    if row["status"] != ("ok" if mode == "cli" else "measured"):
        return {
            **result,
            "status": "error",
            "reason": str(row.get("reason", row.get("refusal", row["status"]))),
        }
    outputs = typed_host_outputs(row) if mode == "cli" else row["outputs"]
    try:
        template = anchor[mode]
        by_name = {field["name"]: field for field in outputs}
        mapping = project_fields(outputs, template["fields"], identity["method"])
        fields = {}
        for name, declaration in template["fields"].items():
            mapped = mapping[name]
            operand = (
                ranking_field(name, by_name)[0]
                if "column" in mapped
                else by_name[mapped["native"]]
            )
            fields[name] = field_from_output(operand, declaration)
    except (KeyError, Refused, ValueError) as error:
        return {**result, "status": "error", "reason": str(error)}
    result.update(
        status="ok",
        output={**template, "fields": fields},
        elapsed_ms=row["elapsed_ms"],
        timing_scope="Direct Methods procedure and output capture"
        if mode == "cli"
        else "Public Core SDK procedure chart",
    )
    if mode == "sdk":
        if args.family == "octave":
            result["sdk_execution"] = {
                "entry_point": "nirs4all.runProcedureCharts",
                "recipe_format": "json",
                "recipe_sha256": row["recipe_sha256"],
            }
            return result
        wasm = args.family == "js-wasm"
        direct_check = "direct_methods_wasm_equal" if wasm else "direct_methods_equal"
        for verified in ("fit_free", direct_check, "sealed_record_equals_run_record"):
            if not row["checks"][verified]:
                raise ValueError(f"{row['id']}: SDK evidence failed {verified}")
        archive = Path(row["sealed_chart"]["path"])
        with ZipFile(archive) as package:
            recipe = package.read("recipe/dsl.json")
        if recipe != dsl_text.encode():
            raise ValueError(f"{row['id']}: the chart sealed a different recipe")
        result["sdk_execution"] = {
            "entry_point": "nirs4all.runProcedureCharts"
            if wasm
            else "nirs4all::run_procedure_charts",
            "recipe_format": "json",
            "recipe_sha256": hashlib.sha256(recipe).hexdigest(),
        }
    return result


def run_sdk(args, fixtures, wasm_sha):
    if args.family == "octave":
        return run_octave_sdk(args, fixtures)
    if args.family == "js-wasm":
        args.expect_revision_full = args.revision
        request = wasm_request(args, fixtures, "run", args.out / "archives")
        if request["runtime"]["expect"]["methods_wasm"] != wasm_sha:
            raise ValueError(
                "The direct binding and Core SDK use different Methods WASM binaries"
            )
        return run_wasm(args, request, args.out / "sdk")
    from n4m import abi_version, version

    library = args.library.resolve(strict=True)
    driver = args.rust_driver.resolve(strict=True)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    abi = ".".join(map(str, abi_version()))
    expected = {
        "library": library,
        "library_sha256": digest,
        "revision": args.revision,
        "driver": driver,
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
        "controller_version": f"n4m-abi-{abi}+methods-{version()}+rev.{args.revision}+lib-sha256.{digest}",
    }
    request = rust_request(args, expected, fixtures, "run", args.out / "archives")
    return run_rust(args.family.replace("-", "_"), expected, request, args.out / "sdk")


def run_octave_sdk(args, jobs):
    library = args.library.resolve(strict=True)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    request, response = (args.out / f"octave-sdk-{kind}.json" for kind in ("request", "response"))
    for job in jobs:
        folder = Path(job["x"]["f64le_file"]).parent
        job["recipe_path"] = str(folder / "pipeline.json")
        envelope = folder / "training-envelope.json"
        envelope.write_text(job["envelope_text"], encoding="utf-8")
        job["envelope_path"] = str(envelope)
    write_json(
        request,
        {"jobs": jobs, "sdk": str(args.octave_sdk), "cli": str(args.core_cli),
         "library": str(library), "library_sha256": digest},
    )
    env = os.environ | {
        "OCTAVE_PATH": str(Path(__file__).with_name("qualification_drivers")),
        "N4M_CHARTS_REQUEST": str(request),
        "N4M_CHARTS_RESPONSE": str(response),
    }
    with (args.out / "octave-sdk.log").open("w") as log:
        subprocess.run(
            [
                args.octave_home / "bin/octave", "--norc", "--quiet", "--eval",
                "octave_core_procedure_charts(getenv('N4M_CHARTS_REQUEST'), getenv('N4M_CHARTS_RESPONSE'))",
            ],
            env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    data = json.loads(response.read_bytes())
    for row, job in zip(data["cases"], jobs, strict=True):
        if row["id"] != job["id"]:
            raise ValueError(f"{job['id']}: Octave returned another fixture")
        if row["status"] != "measured":
            continue
        result = json.loads(row.pop("result"))
        [call] = result["calls"]
        [procedure] = json.loads(result["record_json"])["procedure_results"]
        recipe_sha = hashlib.sha256(job["dsl_text"].encode()).hexdigest()
        if (
            json.loads(result["package_json"])["artifacts"]
            or result["recipe_sha256"] != recipe_sha
            or result["matrix_sha256"] != job["x"]["sha256"]
            or call["sample_ids"] != job["sample_ids"]
            or call["input_fingerprint"] != result["effective_input"]
            or call["procedures"] != [f"n4m:{job['method']}"]
            or result["runtime"]["library_sha256"] != digest
            or result["runtime"]["revision"] != args.revision
        ):
            raise ValueError(f"{job['id']}: Octave SDK did not execute the declared fixture")
        row.update(outputs=procedure["outputs"], elapsed_ms=result["elapsed_ms"], recipe_sha256=recipe_sha)
    return {"cases": data["cases"], "runtime": {"octave": data["octave"], "library_sha256": digest}}


def read_anchors(roots):
    anchors = {}
    for root in roots:
        for path in sorted(root.glob("[0-9][0-9][0-9][0-9].json")):
            case = json.loads(path.read_bytes())
            anchors[case["method"], case["scenario"], case["fixture_sha256"]] = {
                mode: run["output"]
                for mode, observations in case["runs"].items()
                for run in observations
                if run["role"] == "native"
            }
    return anchors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "dag-source", "wasm-package", "library"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("core-wasm-dir", "rust-driver", "rust-cli", "octave-home", "octave-package", "octave-sdk", "core-cli"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("fixtures", "anchors"):
        parser.add_argument(f"--{name}", type=Path, action="append", required=True)
    for name in ("node", "node-version", "core-revision", "revision"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument(
        "--family",
        choices=("js-wasm", "rust-linked", "rust-dynamic", "octave"),
        default="js-wasm",
    )
    parser.add_argument("--build", default="dev-release")
    args = parser.parse_args()
    if args.family == "js-wasm" and not args.core_wasm_dir:
        parser.error("--core-wasm-dir is required for JS/WASM")
    if args.family.startswith("rust-") and not (args.rust_driver and args.rust_cli):
        parser.error("--rust-driver and --rust-cli are required for Rust")
    if args.family == "octave" and not all((args.octave_home, args.octave_package, args.octave_sdk, args.core_cli)):
        parser.error("--octave-home, --octave-package, --octave-sdk and --core-cli are required for Octave")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    use_dag_source(args.dag_source)
    inventory = native_manifest(args.library)
    sdk, cli, fixtures = stage(args, inventory, read_anchors(args.anchors))
    settings = vars(args) | {
        "timeout": 300,
        "expect_wasm_sha256": hashlib.sha256(
            (args.wasm_package / "n4m.wasm").read_bytes()
        ).hexdigest(),
        args.family.replace("-", "_"): args.rust_cli,
    }
    cli_run = direct.run_hosts(
        settings,
        args.out / "direct",
        cli,
        [args.family],
        direct.terminal_step(inventory),
    )[args.family]
    sdk_run = run_sdk(args, sdk, settings["expect_wasm_sha256"])
    rows = [
        observe(args, fixtures[row["id"]], mode, row)
        for mode, results in (("cli", cli_run), ("sdk", sdk_run))
        for row in results["cases"]
    ]
    write_json(
        args.out / "summary.json",
        {
            "observations": rows,
            "runtime": {"cli": cli_run["runtime"], "sdk": sdk_run["runtime"]},
        },
    )


if __name__ == "__main__":
    main()
