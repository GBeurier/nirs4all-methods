# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify an expected native refusal recorded from a DAG-ML diagnostic chart."""

import json

from benchmarks.cross_binding.diagnostic_procedure_routes import RUST_LINKAGE
from benchmarks.cross_binding.paired_procedure_results import CONTROLLERS, loss_baseline_fingerprint
from benchmarks.cross_binding.sdk_diagnostic_supplements import NORMALIZE

REFUSAL_PROFILE = "dag-procedure-chart-expected-refusal-v1"
DOMAIN_ERROR = "normalize loss requires nonnegative losses and positive baselines with finite ratios"


def refusal_status(route: str, diagnostic: str) -> int:
    """Translate the native invalid-argument error, refusing unrelated host errors."""
    if route == "js_wasm":
        error = json.loads(diagnostic)
        if error.get("category") == "runtime" and error.get("code") == "runtime_validation":
            controller = CONTROLLERS[route]
            expected = f"JS controller `{controller}` threw: JsValue(N4mError: n4m error 1: {DOMAIN_ERROR})"
            if error.get("context", {}).get("detail") == expected:
                return 1
    elif route in RUST_LINKAGE:
        if diagnostic == f"runtime validation failed: libn4m InvalidArgument (1): {DOMAIN_ERROR}":
            return 1
    else:
        prefix = {
            "r": "RuntimeError: r adapter refused: n4m_procedure_run:",
            "octave": "RuntimeError: octave adapter refused: n4m_procedure_mex: procedure_run:",
        }[route]
        if diagnostic.splitlines()[-1:] == [f"{prefix} invalid argument ({DOMAIN_ERROR})"]:
            return 1
    raise ValueError(f"{route}: the chart did not return the expected native invalid-argument error")


def status_output(template: dict, status: int) -> dict:
    """Project the observed ABI status into the qualification's integer field."""
    if (template.get("operation") != NORMALIZE
            or template.get("fields") != {"status": {"dtype": "int64", "shape": [], "values": [1]}}):
        raise ValueError("The normalization scenario does not declare this refusal")
    return {**template, "fields": {"status": {"dtype": "int64", "shape": [], "values": [status]}}}


def verify_refusal_recipe(recipe: dict, primary: dict, dataset: dict) -> None:
    """Check that the chart received the exact archived loss and baseline operands."""
    chart = recipe["dag_recipe"]
    (step,) = chart["dsl"]["steps"]
    (procedure,) = step["terminal_procedures"]
    (node,) = recipe["pipeline"]
    envelope = chart["training_envelope"]
    ids = chart["training_sample_ids"]
    if (node.get("entry") != NORMALIZE or node.get("operator") != f"n4m:{NORMALIZE}"
            or node.get("kind") != "chart" or node.get("parameters") != {"invalid": True}
            or step["kind"] != "chart" or procedure != {
            "name": "diagnostic", "operator": f"n4m:{NORMALIZE}", "input_port": "x",
            "params": {}, "role_inputs": {"y": "x"},
        } or ids != dataset["fit"]["sample_ids"]
            or envelope["data_content_fingerprint"] != primary["datasetSha256"]):
        raise ValueError("The refusal chart does not bind the measured loss and baseline operands")
    baseline = loss_baseline_fingerprint(dataset, ids)
    if baseline is None or envelope["target_content_fingerprint"] != baseline:
        raise ValueError("The refusal chart does not bind the measured loss and baseline operands")


def verify_refusal_runtime(route: str, recipe: dict, runtime: dict, parent: dict) -> None:
    """Check the signed controller against the runtime that observed the refusal."""
    (controller,) = recipe["dag_recipe"]["controller_manifests"]
    (step,) = recipe["dag_recipe"]["dsl"]["steps"]
    host = runtime["host_runtime"]
    methods = host.get("methods", host)
    version = methods.get("version", methods.get("methods_version"))
    signed = methods["controller_version"]
    controller_id = host.get("controller_id", host.get("signed_controller"))
    binary_key = "wasm_sha256" if route == "js_wasm" else "library_sha256"
    archive_key = "methodsWasmSha256" if route == "js_wasm" else "native_library_sha256"
    if (
        controller_id != step["metadata"]["controller_id"]
        or controller_id != controller["controller_id"]
        or controller_id != CONTROLLERS[route]
        or signed != controller["controller_version"]
        or version != parent["methods_version"]
        or not signed.endswith(f"+lib-sha256.{methods[binary_key]}")
        or runtime[archive_key] != methods[binary_key]
        or (route != "js_wasm" and methods[binary_key] != parent["methods_library_sha256"])
        or (route == "js_wasm" and methods["revision"] != parent["methods_revision"])
        or (route in RUST_LINKAGE and not (
            runtime.get("methods_binding_linkage") == host["linkage"] == methods["linkage"] == RUST_LINKAGE[route]
        ))
    ):
        raise ValueError(f"{route}: the refusal runtime does not match the signed chart and archived baseline")
