# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure generic diagnostic procedures that consume named Methods inputs."""

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as direct
from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source
from benchmarks.cross_binding.pipeline_qualification import OWNER, write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_anchored_raw_diagnostics import read_anchors
from benchmarks.cross_binding.run_archived_selection_hosts import native_manifest
from benchmarks.cross_binding.run_diagnostic_procedure_hosts import field_from_output
from benchmarks.cross_binding.standalone_diagnostic_bindings import (
    candidate_score_fields,
    typed_host_outputs,
)

DRIVERS = Path(__file__).with_name("qualification_drivers")


def stored(path, array, dtype):
    data = np.ascontiguousarray(array, dtype=dtype).tobytes()
    path.write_bytes(data)
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "i64le_file" if dtype == "<i8" else "f64le_file": str(path),
    }


def stage(args, inventory, anchors):
    from benchmarks.cross_binding.qualify_procedure_paired_roles_hosts import (
        ARCHIVE_ROLES,
        PAIRED_PORTS,
        PairedScope,
    )
    from benchmarks.cross_binding.qualify_procedure_roles_hosts import (
        PORT,
        RoleScope,
        host_recipe,
    )

    requests, jobs = {}, {}
    for root in args.fixtures:
        manifest = json.loads((root / "manifest.json").read_bytes())
        for cell in manifest["scenarios"]:
            method, scenario = cell["method"], cell["scenario"]
            if cell["operation"] != "diagnostics" or method not in inventory:
                continue
            entry = inventory[method]
            if entry["kind"] != "procedure" or (
                args.method and method not in args.method
            ):
                continue
            route = next(
                route for route in cell["routes"] if route["route"] == "methods"
            )
            digest = route["dataset"]["sha256"]
            anchor = anchors.get((method, scenario, digest), {})
            if set(anchor) != {"cli", "sdk"}:
                continue
            data = read_record(root, route["dataset"])
            recipe = read_record(root, route["recipe"])
            if recipe["pipeline"][0]["entry"] != method:
                continue
            paired = method in ARCHIVE_ROLES
            auxiliary = set(data.get("auxiliary", {}))
            has_roles = paired or bool(auxiliary)
            if has_roles == args.raw_only:
                continue
            if not paired and (
                auxiliary - {"target", "baselines", "target_domain", "axis"}
                or set(data["fit"]) != {"sample_ids", "x"}
                or "evaluate" in data
            ):
                continue
            identifier = f"{method}/{scenario}"
            if identifier in jobs:
                continue
            target_scope = PairedScope if paired else RoleScope
            scope = target_scope.__new__(target_scope)
            scope.method, scope.case = method, scenario
            scope.container_id = f"fixture:{digest}"
            scope.recipe_sha256 = route["recipe"]["sha256"]
            scope.dataset_identity = {
                "owner": OWNER,
                "schema": f"{OWNER}.pipeline-qualification.dataset",
                "schema_version": 1,
                "fingerprint_profile": "sha256.raw.v1",
                "fingerprint": digest,
            }
            scope._load_operands(data, recipe, anchor["cli"]["fields"])
            if not scope.roles and not args.raw_only:
                continue
            if getattr(scope, "blocked", None):
                continue
            target, axis, reference = (
                getattr(scope, key, None) for key in ("target", "axis", "reference")
            )
            paired_values = scope.values if paired else {}
            arrays = {"X": scope.x}
            if target is not None:
                arrays["y"] = target.reshape(len(scope.ids), -1)
            if axis is not None:
                arrays["axis"] = axis
            if reference is not None:
                arrays["X_target"] = reference
            cli, _ = direct.write_array_request(
                args.out / "cli-inputs",
                {
                    "method": method,
                    "scenario": {"id": identifier, "parameters": scope.params},
                },
                entry,
                arrays,
            )
            cli["operation"] = "procedure"
            work = args.out / method / scenario
            work.mkdir(parents=True)
            controller = f"controller:methods.{'wasm' if args.family == 'js-wasm' else 'rust'}.diagnostic-chart"
            dsl = (
                scope.dsl(scope.ids, controller)
                if paired
                else host_recipe(scope.dsl(), controller)
            )
            refs = (
                scope.paired_inputs(scope.ids) if paired else scope.references() or {}
            )
            envelope = scope.envelope(scope.ids)
            chart = {
                "id": identifier,
                "dsl_text": json.dumps(dsl, allow_nan=False),
                "envelope_text": json.dumps(envelope),
                "training_sample_ids": scope.ids,
                "package_id": f"package:fixture.{digest[:16]}",
                "procedure_references_text": json.dumps(refs),
                "x": {
                    "sample_ids": scope.ids,
                    "cols": scope.x.shape[1],
                    **stored(work / "x.f64le", scope.x, "<f8"),
                },
                "paired": {},
            }
            if target is not None:
                y = arrays["y"]
                chart["targets"] = {
                    "sample_ids": scope.ids,
                    "cols": y.shape[1],
                    **stored(work / "y.f64le", y, "<f8"),
                }
            if axis is not None:
                chart["axis"] = stored(work / "axis.f64le", axis, "<f8")
            if reference is not None:
                chart["reference_procedures"] = [f"n4m:{method}"]
                chart["references"] = {
                    PORT: {
                        "sample_ids": scope.reference_ids,
                        "cols": reference.shape[1],
                        **stored(work / "reference.f64le", reference, "<f8"),
                    }
                }
            for role, values in paired_values.items():
                path = work / f"{role}.i64le"
                chart["paired"][PAIRED_PORTS[role]] = {
                    "sample_ids": scope.ids,
                    **stored(path, values, "<i8"),
                }
                if role != "fold_ids":
                    cli["category_inputs"] = {
                        **cli.get("category_inputs", {}),
                        role: list(map(str, values)),
                    }
                    cli["files"][role] = str(path)
                else:
                    cli["fit_inputs"] = {"fold_ids": values}
            if args.family == "octave":
                pipeline = work / "pipeline.json"
                write_json(
                    pipeline,
                    {"pipeline": [{"operator": method, "params": scope.params}]},
                )
                requests[identifier] = {
                    **cli,
                    "sdk_path": str(args.octave_sdk),
                    "sdk_recipe": str(pipeline),
                    "sdk_chart": True,
                }
            else:
                (work / "pipeline.json").write_text(chart["dsl_text"], encoding="utf-8")
                requests[identifier] = chart
            jobs[identifier] = {
                "identity": {
                    "method": method,
                    "scenario": scenario,
                    "fixture_sha256": digest,
                },
                "cli": cli,
                "anchor": anchor,
                "sample_ids": scope.ids,
            }
    return requests, jobs


def project(method, outputs, template):
    from benchmarks.cross_binding.qualify_procedure_paired_roles_hosts import (
        FIELD_NAMES,
    )
    from benchmarks.cross_binding.run_diagnostic_procedure_hosts import project_fields

    by_name = {field["name"]: field for field in outputs}
    aliases = FIELD_NAMES.get(method, {})
    if method in {"aom_pop.aom_chain_scores", "utilities.sweep"}:
        return {
            **template,
            "fields": candidate_score_fields(method, outputs, template["fields"]),
        }
    if method == "diagnostics.pca_reference_qc":
        aliases = {"q": "pca_q_values", "t2": "pca_t2_values"}
    fields = {}
    for name, declaration in template["fields"].items():
        field = by_name.get(aliases.get(name, name))
        if method == "diagnostics.regression_scores" and name == "r_squared":
            value = math.ldexp(
                float(by_name["r2_significand"]["value"]),
                int(by_name["r2_exponent"]["value"]),
            )
            field = {"kind": "scalar", "name": name, "value": value}
        elif method == "diagnostics.regression_scores" and name == "status":
            field = {"kind": "scalar", "name": name, "value": 0}
        elif method == "diagnostics.regression_metrics" and name in {"rpd", "rpiq"}:
            divisor = "sep" if name == "rpd" else "rmse"
            if declaration["values"] == [None] and by_name[divisor]["value"] == 0:
                field = {**field, "value": "NaN"}
        if field is None:
            match = project_fields(outputs, {name: declaration}, method)
            field = by_name[match[name]["native"]]
        fields[name] = field_from_output(field, declaration)
    return {**template, "fields": fields}


def observations(args, jobs, requests, mode, responses):
    from benchmarks.cross_binding.run_diagnostic_procedure_hosts import Refused
    from benchmarks.cross_binding.standalone_diagnostic_bindings import (
        normalized_refusal,
    )

    rows = []
    for identifier, data in jobs.items():
        row = responses[identifier]
        base = {
            **data["identity"],
            "mode": mode,
            "binding_route": args.family.replace("-", "_"),
            "build": args.build,
        }
        method, template = base["method"], data["anchor"][mode]
        try:
            if row.get("status", "ok") != "ok" or "refused" in row:
                reason = row.get("refused") or row["reason"]
                # The invalid fixture qualifies the native refusal as its expected output.
                output = normalized_refusal(
                    method,
                    {
                        **row,
                        "status": "refused",
                        "reason": reason,
                        "native_status": (
                            1
                            if any(
                                text in reason
                                for text in (
                                    "n4m error 1:",
                                    "libn4m InvalidArgument (1):",
                                )
                            )
                            else row.get("native_status")
                        ),
                    },
                    template,
                )
                if "elapsed_ms" not in row:
                    raise ValueError(
                        f"{identifier}: missing time for the expected refusal"
                    )
            else:
                if "record_json" in row:
                    [record] = json.loads(row["record_json"])["procedure_results"]
                    if record["sample_ids"] != data["sample_ids"]:
                        raise ValueError(
                            f"{identifier}: the SDK used different procedure rows"
                        )
                    outputs = record["outputs"]
                else:
                    outputs = typed_host_outputs(row)
                output = project(method, outputs, template)
        except (Refused, KeyError, ValueError) as error:
            rows.append({**base, "status": "error", "reason": str(error)})
            continue
        receipt = {}
        if mode == "sdk":
            if args.family == "octave":
                raw = Path(requests[identifier]["sdk_recipe"]).read_bytes()
                entry_point = "nirs4all.runHostPipeline"
            else:
                raw = requests[identifier]["dsl_text"].encode()
                entry_point = (
                    "nirs4all.runProcedureCharts"
                    if args.family == "js-wasm"
                    else "nirs4all::run_procedure_charts_with_roles / run_procedure_charts_with_references"
                )
            digest = hashlib.sha256(raw).hexdigest()
            if row.get("recipe_sha256") != digest:
                raise ValueError(f"{identifier}: the SDK did not attest its recipe")
            receipt["sdk_execution"] = {
                "entry_point": entry_point,
                "recipe_format": "json",
                "recipe_sha256": digest,
            }
        rows.append(
            {
                **base,
                **receipt,
                "status": "ok",
                "output": output,
                "elapsed_ms": row["elapsed_ms"],
                "timing_scope": "Methods procedure and typed field capture",
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "out", "dag-source", "wasm-package"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fixtures", "anchors"):
        parser.add_argument(f"--{name}", type=Path, required=True, action="append")
    for name in (
        "core-wasm-dir",
        "octave-home",
        "octave-package",
        "octave-sdk",
        "rust-driver",
        "rust-cli",
    ):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--method", action="append")
    parser.add_argument("--raw-only", action="store_true", help="Use matrix-only fixtures")
    parser.add_argument("--node", default="node")
    parser.add_argument("--build", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument(
        "--family",
        choices=("octave", "js-wasm", "rust-linked", "rust-dynamic"),
        required=True,
    )
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    use_dag_source(args.dag_source)
    args.library = args.library.resolve(strict=True)
    inventory = native_manifest(args.library)
    requests, jobs = stage(args, inventory, read_anchors(args.anchors))
    wasm_sha = hashlib.sha256((args.wasm_package / "n4m.wasm").read_bytes()).hexdigest()
    settings = vars(args) | {
        "timeout": 300,
        "expect_wasm_sha256": wasm_sha,
        args.family.replace("-", "_"): args.rust_cli,
    }
    results = direct.run_hosts(
        settings,
        args.out / "cli",
        [job["cli"] for job in jobs.values()],
        [args.family],
        direct.terminal_step(inventory),
    )[args.family]
    rows = observations(
        args, jobs, requests, "cli", {row["id"]: row for row in results["cases"]}
    )
    if args.family == "octave":
        results = direct.run_hosts(
            settings,
            args.out / "sdk",
            list(requests.values()),
            [args.family],
            direct.terminal_step(inventory),
        )[args.family]
        sdk = {row["id"]: row for row in results["cases"]}
    else:
        browser = args.family == "js-wasm"
        request, response = (
            args.out / f"sdk-{kind}.json" for kind in ("request", "response")
        )
        digest = (
            wasm_sha
            if browser
            else hashlib.sha256(args.library.read_bytes()).hexdigest()
        )
        write_json(
            request,
            {
                "schema": "n4m.core-rust-procedure-chart-roles-request.v1",
                "runtime": {
                    "methods_library": str(args.library),
                    "expect": {"library_sha256": digest},
                },
                "cases": list(requests.values()),
            },
        )
        command = (
            [
                args.node,
                DRIVERS / "core_wasm_named_charts.mjs",
                args.core_wasm_dir,
                request,
                response,
            ]
            if browser
            else [args.rust_driver, "--request", request, "--out", response]
        )
        env = {
            key: value for key, value in os.environ.items() if key != "N4M_LIBRARY_PATH"
        }
        subprocess.run(command, env=env, check=True)
        report = json.loads(response.read_bytes())
        runtime = report["runtime"] if browser else report["runtime"]["methods"]
        if runtime["library_sha256"] != digest or runtime["revision"] != args.revision:
            raise ValueError("The SDK loaded a different runtime")
        sdk = report["cases"]
    rows.extend(observations(args, jobs, requests, "sdk", sdk))
    write_json(args.out / "summary.json", {"observations": rows})


if __name__ == "__main__":
    main()
