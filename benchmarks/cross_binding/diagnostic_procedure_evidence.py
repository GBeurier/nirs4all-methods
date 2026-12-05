# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and attach the DAG-ML procedure-chart runs of the Octave, R, Core WASM and Core Rust hosts to their Python SDK
diagnostics.

``run_diagnostic_procedure_hosts`` replays an archived raw-X diagnostic case of the Python SDK through the terminal
procedure chart of one host and seals the run as a counted ``in-n4a`` archive. The sealed archive holds the archived
dataset member byte for byte, the same diagnostic fields as the Python SDK run (each projected from a native output of
the host) and the host runtime. This module checks such a receipt against its sealed archives, recomputes every field
comparison and projects the matching binding rows onto the staged case. It never creates a comparison and never touches
a row another route already attached.
"""

import hashlib
import json
import shutil
import zipfile

from benchmarks.cross_binding import procedure_chart_attestation as attestation
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    ENGINE,
    EXECUTION_API,
    PROFILE,
    RECEIPT,
    ROUTES,
    RUST_LINKAGE,
)
from benchmarks.cross_binding.pipeline_qualification import (
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_r_diagnostic_cohort import comparison


def host_archive(method, identifier, run, anchored, archive):
    """Check that the sealed archive is the DAG-ML chart run of this scope and dataset."""
    route = ROUTES[run["id"]]
    (output,) = archive["result"]["outputs"]
    observed, recipe, runtime = archive["run"], archive["recipe"], archive["run"]["runtime"]
    if (
        (observed["method"], observed["scenario"], observed["role"]) != (method, identifier, "binding")
        or run["mode"] != "in-n4a" or runtime != run["runtime"] or run["role"] != "binding"
        or (recipe["language"], recipe["profile"], recipe["engine"]) != (route.language, PROFILE, ENGINE)
        or runtime.get("execution_api") != EXECUTION_API
        or not runtime.get("dag_version")
        or not all(runtime.get("checks", {}).values()) or not runtime.get("checks")
        or runtime.get("field_projection", {}).keys() != output["fields"].keys()
        or archive["datasetSha256"] != anchored["datasetSha256"]
    ):
        raise ValueError(f"{method}/{identifier}: {route.binding} archive disagrees with the matched diagnostic case")
    return output


def primary_dataset(path, sha256):
    """The archived dataset of a Python SDK case, read as stored and refused if it is not the sealed one."""
    with zipfile.ZipFile(path) as container:
        data = container.read("dataset.json")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path}: the dataset member differs from its sealed digest")
    return json.loads(data)


def rust_archive(method, identifier, route, runtime, expected, dataset):
    """A Core Rust archive must name the linkage, library, signed controller and effective input it actually ran.

    The effective-input digest is recomputed here from the sealed dataset; nothing the driver reported is trusted.
    """
    host = runtime["host_runtime"]
    methods = host["methods"]
    signed = (f"n4m-abi-{methods['abi']}+methods-{methods['version']}+rev.{methods['revision']}"
              f"+lib-sha256.{methods['library_sha256']}")
    if not (
        runtime.get("methods_binding_linkage") == RUST_LINKAGE[route.binding] == host["linkage"] == methods["linkage"]
        and runtime["native_library_sha256"] == runtime["methods_library_sha256"] == methods["library_sha256"]
        == expected["methods_library_sha256"]
        and methods["revision"].startswith(expected["methods_revision"])
        and signed == methods["controller_version"] == host["controller_version"] == runtime["procedure"]["controller_version"]
        and runtime["controller_id"] == host["controller_id"] == attestation.CONTROLLER_ID
        and runtime["effective_input"] == attestation.archived_effective_input(dataset)
        and not attestation.operands_beyond_x(dataset)
    ):
        raise ValueError(f"{method}/{identifier}: {route.binding} does not attest the Methods runtime and effective input it ran")


def measurement(archive, edges):
    """The variant row of one verified host archive; the check counts the fields outside their tolerance."""
    [operator] = archive["recipe"]["pipeline"]
    runtime = archive["run"]["runtime"]
    route = ROUTES[archive["run"]["runtime"]["route_id"]]
    failed = sum(edge["status"] != "pass" for edge in edges)
    return {
        "name": operator["implementation"], "symbol": operator["operator"], "language": route.language,
        "version": runtime["methods_version"], "status": "measured",
        "nativeCheck": "fail" if failed else "pass",
        "nativeDelta": {"metric": "Diagnostic fields outside their tolerance", "value": failed, "tolerance": 0},
        "note": f"DAG-ML {runtime['dag_version']} terminal procedure chart · {runtime['host_description']}",
    }


def procedure_hosts(directory, root, method, case, receipt, sdk, node):
    """Recompute the field checks of each host archive and bind them to the sealed Python SDK operands."""
    identifier = path_key(case["id"])
    if case["kind"] != "diagnostics" or receipt["id"] != identifier:
        raise ValueError(f"{method}/{identifier}: expected a matched diagnostic case")
    run_paths = {}
    for run in receipt["runs"]:
        run_id = run["id"]
        if run_id in run_paths:
            raise ValueError(f"{method}/{identifier}: duplicate procedure-chart route {run_id}")
        if run_id not in ROUTES or run["archive"] != f"{identifier}/{run_id}.n4a":
            raise ValueError(f"{method}/{identifier}: invalid procedure-chart route {run_id}")
        run_paths[run_id] = directory / run["archive"]
    baseline, reference, *archives = read_archives(
        [root / case["native"], root / case["reference"], *run_paths.values()], sdk, node,
    )
    (left,) = baseline["result"]["outputs"]
    (right,) = reference["result"]["outputs"]
    dataset = primary_dataset(root / case["native"], baseline["datasetSha256"])
    expected = {
        "binding_archive_sha256": baseline["sha256"], "reference_archive_sha256": reference["sha256"],
        "methods_revision": baseline["run"]["runtime"]["methods_revision"],
        "methods_library_sha256": baseline["run"]["runtime"]["methods_library_sha256"],
        "python_sdk_version": baseline["run"]["runtime"]["sdk_version"],
    }
    rows, links, comparisons = [], [], []
    for run, archive in zip(receipt["runs"], archives, strict=True):
        output = host_archive(method, identifier, run, baseline, archive)
        route = ROUTES[run["id"]]
        runtime = archive["run"]["runtime"]
        if runtime["route_id"] != run["id"] or runtime["matched_python_sdk"] != expected:
            raise ValueError(f"{method}/{identifier}: {route.binding} uses a different Python receipt")
        if runtime["methods_revision"] != expected["methods_revision"]:
            raise ValueError(f"{method}/{identifier}: {route.binding} ran another Methods revision")
        if route.binding in {"octave", "r", *RUST_LINKAGE} and (
                runtime.get("native_library_sha256") != expected["methods_library_sha256"]):
            raise ValueError(f"{method}/{identifier}: {route.binding} ran another Methods library")
        if route.binding in RUST_LINKAGE:
            rust_archive(method, identifier, route, runtime, expected, dataset)
        compared = comparison(output, left, f"{route.kind}_vs_python_sdk_binding", run["id"], "python-sdk-binding")
        against = comparison(output, right, f"{route.kind}_vs_python_sdk_reference", run["id"], "python-sdk-reference")
        comparisons += [dict(edge, right_archive_sha256=baseline["sha256"]) for edge in compared]
        comparisons += [dict(edge, right_archive_sha256=reference["sha256"]) for edge in against]
        rows.append({**measurement(archive, compared), "implementationType": "binding", "bindingRoute": route.binding})
        links.append({"label": rows[-1]["name"], "path": f"{method}/{identifier}/{run['id']}.n4a"})
    if comparisons != receipt["comparisons"]:
        raise ValueError(f"{method}/{identifier}: procedure-chart field comparisons differ from their archives")
    return rows, links


def stage_procedure_hosts(source, stage, catalog, sdk, node):
    """Attach the sealed procedure-chart runs to the verified Python SDK cases they replay."""
    attached = 0
    for path in sorted(source.glob("*/comparison-index.json")):
        record = json.loads(path.read_bytes())
        method = path_key(record["method_id"])
        entry = catalog[method]
        cases = {case["id"]: case for case in entry["cases"]}
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        for receipt in record["cases"]:
            identifier = path_key(receipt["id"])
            case, scenario = cases[identifier], scenarios[identifier]
            receipt_path = f"{method}/{identifier}/{RECEIPT}"
            previous_path = case.get("diagnosticProcedureHostReceipt")
            if previous_path and previous_path != receipt_path:
                raise ValueError(f"{method}/{identifier}: invalid procedure-chart receipt path")
            rows, links = procedure_hosts(path.parent, stage, method, case, receipt, sdk, node)
            taken = {row.get("bindingRoute") for row in scenario["variants"] if row.get("implementationType") == "binding"}
            if taken & {row["bindingRoute"] for row in rows}:
                raise ValueError(f"{method}/{identifier}: a binding route already has a matched run")
            if previous_path:
                previous = json.loads((stage / previous_path).read_bytes())
                old_ids = {run["id"] for run in previous["runs"]}
                if previous["id"] != identifier or old_ids.intersection(run["id"] for run in receipt["runs"]):
                    raise ValueError(f"{method}/{identifier}: conflicting procedure-chart receipts")
            for run in receipt["runs"]:
                shutil.copyfile(path.parent / run["archive"], stage / method / run["archive"])
            if previous_path:
                receipt = {
                    **previous,
                    "runs": [*previous["runs"], *receipt["runs"]],
                    "comparisons": [*previous["comparisons"], *receipt["comparisons"]],
                }
            write_json(stage / receipt_path, receipt)
            scenario["variants"] = [*scenario["variants"], *rows]
            case["variantArchives"] = [*case.get("variantArchives", []), *links]
            case["diagnosticProcedureHostReceipt"] = receipt_path
            attached += len(rows)
    return attached
