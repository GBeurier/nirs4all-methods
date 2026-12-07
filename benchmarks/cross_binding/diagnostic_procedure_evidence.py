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
    HOST_PROFILE,
    MULTIBLOCK_METHODS,
    PAIRED_PROFILE,
    PROFILE,
    R_MULTIBLOCK_ENGINE,
    R_MULTIBLOCK_PROFILE,
    R_MULTIBLOCK_ROUTE,
    RECEIPT,
    ROUTES,
    RUST_LINKAGE,
    matched_baseline,
)
from benchmarks.cross_binding.diagnostic_refusals import (
    DOMAIN_ERROR,
    REFUSAL_PROFILE,
    refusal_status,
    status_output,
    verify_refusal_recipe,
    verify_refusal_runtime,
)
from benchmarks.cross_binding.paired_procedure_results import (
    archive_inputs,
    comparison_projection,
)
from benchmarks.cross_binding.pipeline_qualification import (
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_r_diagnostic_cohort import comparison

ARCHIVE_ROUTES = {**ROUTES, R_MULTIBLOCK_ROUTE.run_id: R_MULTIBLOCK_ROUTE}


def host_archive(method, identifier, run, anchored, archive):
    """Check that the sealed archive is the DAG-ML chart run of this scope and dataset."""
    route = ARCHIVE_ROUTES[run["id"]]
    (output,) = archive["result"]["outputs"]
    observed, recipe, runtime = archive["run"], archive["recipe"], archive["run"]["runtime"]
    paired = recipe["profile"] == PAIRED_PROFILE
    r_multiblock = recipe["profile"] == R_MULTIBLOCK_PROFILE
    fields = output["fields"].keys() if "fields" in output else {output["name"]}
    if (
        (observed["method"], observed["scenario"], observed["role"]) != (method, identifier, "binding")
        or run["mode"] != "in-n4a" or runtime != run["runtime"] or run["role"] != "binding"
        or recipe["language"] != route.language or recipe["engine"] != (R_MULTIBLOCK_ENGINE if r_multiblock else ENGINE)
        or recipe["profile"] not in {PROFILE, PAIRED_PROFILE, REFUSAL_PROFILE, HOST_PROFILE, R_MULTIBLOCK_PROFILE}
        or runtime.get("execution_api") != (R_MULTIBLOCK_PROFILE if r_multiblock else EXECUTION_API)
        or (not paired and (not (r_multiblock or runtime.get("dag_version"))
                            or not runtime.get("checks") or not all(runtime["checks"].values())))
        or runtime.get("field_projection", {}).keys() != fields
        or archive["datasetSha256"] != anchored["datasetSha256"]
    ):
        raise ValueError(f"{method}/{identifier}: {route.binding} archive disagrees with the matched diagnostic case")
    return output


def owner_archive(directory, run):
    archive = directory / run["archive"]
    return archive.with_name(f"{archive.stem}-owner.n4a")


def paired_measurement(directory, route, run, archive, primary, reference):
    """Verify the qualification projection against its original paired REFIT result."""
    runtime = archive["run"]["runtime"]
    proof = runtime["paired_chart"]
    original = attestation.read_chart(owner_archive(directory, run), proof["sha256"])
    payload, comparisons = comparison_projection(proof, original, primary, reference, runtime["field_projection"])
    binary_key = "methodsWasmSha256" if route.binding == "js_wasm" else "native_library_sha256"
    if (proof["bindingRoute"] != route.binding or runtime[binary_key] != proof["methodsBinarySha256"]
            or runtime.get("methods_binding_linkage") != RUST_LINKAGE.get(route.binding)
            or archive["recipe"]["dag_recipe"] != original["recipe"]
            or archive["result"]["outputs"] != [payload]):
        raise ValueError(f"{run['archive']}: the paired chart projection differs from its original result")

    def delta(operand):
        edges = proof["fieldComparisons"][operand]
        return ("pass" if all(edge["status"] == "pass" for edge in edges) else "fail",
                {"metric": "Maximum absolute field difference", "value": max(edge["max_absolute_error"] for edge in edges)})

    native_check, native_delta = delta("binding")
    reference_check, reference_delta = delta("reference")
    row = {"name": route.implementation, "symbol": f"n4m:{primary['run']['method']}", "language": route.language,
           "version": proof["methodsVersion"], "status": "measured", "nativeCheck": native_check,
           "nativeDelta": native_delta, "referenceCheck": reference_check, "referenceDelta": reference_delta,
           "note": "REFIT through DAG-ML with sample-aligned procedure operands. See the run for field-level tolerances."}
    return row, comparisons


def refusal_measurement(route, run, archive, primary, reference):
    """Recompute the matched status from the original and cold-replay diagnostics."""
    runtime = archive["run"]["runtime"]
    details = runtime["native_refusal"]
    observed = refusal_status(route.binding, details["observed"])
    replayed = refusal_status(route.binding, details["replayed"])
    if observed != replayed:
        raise ValueError(f"{run['archive']}: the cold replay returned a different native error")
    recipe = archive["recipe"]
    verify_refusal_recipe(recipe, primary, primary["dataset"])
    verify_refusal_runtime(route.binding, recipe, runtime, primary["run"]["runtime"])
    left, = primary["result"]["outputs"]
    right, = reference["result"]["outputs"]
    result = status_output(left, observed)
    if archive["result"]["outputs"] != [result] or status_output(right, replayed) != result:
        raise ValueError(f"{run['archive']}: the recorded status differs from the native refusal")
    edges = [dict(edge, right_archive_sha256=source["sha256"])
             for label, payload, source in (("binding", left, primary), ("reference", right, reference))
             for edge in comparison(result, payload, f"{route.kind}_vs_python_sdk_{label}",
                                    run["id"], f"python-sdk-{label}")]
    return {
        "name": route.implementation, "symbol": f"n4m:{primary['run']['method']}",
        "language": route.language, "version": runtime["methods_version"], "status": "measured",
        "nativeCheck": "pass", "referenceCheck": "pass", "outcome": "expected_refusal",
        "note": f"Expected refusal (invalid argument). {DOMAIN_ERROR.capitalize()}. Cold replay verified.",
    }, edges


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


def host_chart_measurement(directory, route, run, archive, primary):
    """Verify the chart archive against the projected result from its host controller."""
    from benchmarks.cross_binding.host_diagnostic_charts import (
        verified_chart_output,
    )

    runtime = archive["run"]["runtime"]
    chart = attestation.read_chart(owner_archive(directory, run), runtime["host_chart_sha256"])
    if (route.binding not in {"js_wasm", "octave", *RUST_LINKAGE} or not runtime["checks"].get("cold_replay")
            or runtime.get("methods_binding_linkage") != RUST_LINKAGE.get(route.binding)
            or archive["recipe"]["dag_recipe"] != chart["recipe"]
            or archive["result"]["outputs"] != [verified_chart_output(chart, primary, runtime)]):
        raise ValueError(f"{run['archive']}: the host projection differs from its original result")


def procedure_hosts(directory, root, method, case, receipt, sdk, node):
    """Recompute the field checks of each host archive and bind them to the sealed Python SDK operands."""
    from benchmarks.cross_binding.host_diagnostic_charts import host_comparisons
    from benchmarks.cross_binding.run_r_multiblock_observations import (
        expected_inputs,
        r_recipe,
    )

    identifier = path_key(case["id"])
    observation = case["kind"] == "spectra" and method in MULTIBLOCK_METHODS
    if (case["kind"] != "diagnostics" and not observation) or receipt["id"] != identifier:
        raise ValueError(f"{method}/{identifier}: expected a matched diagnostic case")
    run_paths = {}
    for run in receipt["runs"]:
        run_id = run["id"]
        if run_id in run_paths:
            raise ValueError(f"{method}/{identifier}: duplicate procedure-chart route {run_id}")
        if run_id not in ARCHIVE_ROUTES or run["archive"] != f"{identifier}/{run_id}.n4a":
            raise ValueError(f"{method}/{identifier}: invalid procedure-chart route {run_id}")
        run_paths[run_id] = directory / run["archive"]
    baseline, reference, *archives = read_archives(
        [root / case["native"], root / case["reference"], *run_paths.values()], sdk, node,
    )
    (left,) = baseline["result"]["outputs"]
    (right,) = reference["result"]["outputs"]
    if any(archive["recipe"]["profile"] == PAIRED_PROFILE for archive in archives):
        baseline.update(archive_inputs(root / case["native"], baseline))
    else:
        baseline["dataset"] = primary_dataset(root / case["native"], baseline["datasetSha256"])
    dataset = baseline["dataset"]
    expected = matched_baseline(baseline, reference)
    rows, links, comparisons = [], [], []
    for run, archive in zip(receipt["runs"], archives, strict=True):
        output = host_archive(method, identifier, run, baseline, archive)
        route = ARCHIVE_ROUTES[run["id"]]
        runtime = archive["run"]["runtime"]
        if runtime["route_id"] != run["id"] or runtime["matched_python_sdk"] != expected:
            raise ValueError(f"{method}/{identifier}: {route.binding} uses a different Python receipt")
        if runtime["methods_revision"] != expected["methods_revision"]:
            raise ValueError(f"{method}/{identifier}: {route.binding} ran another Methods revision")
        if route.binding in {"octave", "r", *RUST_LINKAGE} and (
                runtime.get("native_library_sha256") != expected["methods_library_sha256"]):
            raise ValueError(f"{method}/{identifier}: {route.binding} ran another Methods library")
        link = {"path": f"{method}/{identifier}/{run['id']}.n4a"}
        if observation:
            profile = archive["recipe"]["profile"]
            if profile == HOST_PROFILE:
                host_chart_measurement(directory, route, run, archive, baseline)
                link["sourcePath"] = f"{method}/{identifier}/{run['id']}-owner.n4a"
                note = f"DAG-ML {runtime['dag_version']} terminal procedure chart · {runtime['host_description']}"
            elif profile == R_MULTIBLOCK_PROFILE and route.binding == "r":
                recipe = r_recipe(baseline)
                audit = expected_inputs(dataset, recipe)
                if (archive["recipe"] != recipe or runtime["effective_inputs"] != audit
                        or runtime["entrypoint"] != audit["entrypoint"] or runtime["native_sha256"] != expected["methods_library_sha256"]):
                    raise ValueError(f"{method}/{identifier}: the R SDK did not run the archived observation")
                note = f"nirs4all R SDK {runtime['sdk_version']} · R {runtime['R']} · {runtime['entrypoint']}"
            else:
                raise ValueError(f"{method}/{identifier}: expected a sealed host observation")
            measured = host_comparisons(output, baseline, reference, route, case)
            comparisons.extend(measured)
            native, external = measured
            row = {"name": archive["recipe"]["pipeline"][0].get("implementation", route.implementation),
                   "symbol": archive["recipe"]["pipeline"][0]["operator"],
                   "language": route.language, "version": runtime["methods_version"],
                   "status": "measured", "nativeCheck": native["status"], "note": note,
                   "nativeDelta": {"metric": "Maximum absolute observation difference",
                                   "value": native["max_abs_error"], "tolerance": native["atol"]},
                   "referenceCheck": external["status"],
                   "referenceDelta": {"metric": "Maximum absolute observation difference",
                                      "value": external["max_abs_error"], "tolerance": external["atol"]}}
        elif archive["recipe"]["profile"] == PAIRED_PROFILE:
            row, edges = paired_measurement(directory, route, run, archive, baseline, reference)
            comparisons.extend(edges)
            link["sourcePath"] = f"{method}/{identifier}/{run['id']}-owner.n4a"
        elif archive["recipe"]["profile"] == REFUSAL_PROFILE:
            row, edges = refusal_measurement(route, run, archive, baseline, reference)
            comparisons.extend(edges)
        else:
            if archive["recipe"]["profile"] == HOST_PROFILE:
                host_chart_measurement(directory, route, run, archive, baseline)
                link["sourcePath"] = f"{method}/{identifier}/{run['id']}-owner.n4a"
            elif route.binding in RUST_LINKAGE:
                rust_archive(method, identifier, route, runtime, expected, dataset)
            compared = comparison(output, left, f"{route.kind}_vs_python_sdk_binding", run["id"], "python-sdk-binding")
            against = comparison(output, right, f"{route.kind}_vs_python_sdk_reference", run["id"], "python-sdk-reference")
            comparisons += [dict(edge, right_archive_sha256=baseline["sha256"]) for edge in compared]
            comparisons += [dict(edge, right_archive_sha256=reference["sha256"]) for edge in against]
            row = measurement(archive, compared)
            if archive["recipe"]["profile"] == HOST_PROFILE:
                row.update(nativeDelta={"metric": "Maximum absolute field difference",
                                        "value": max(edge["max_absolute_error"] for edge in compared)},
                           referenceCheck="pass" if all(edge["status"] == "pass" for edge in against) else "fail",
                           referenceDelta={"metric": "Maximum absolute field difference",
                                           "value": max(edge["max_absolute_error"] for edge in against)})
        rows.append({**row, "implementationType": "binding", "bindingRoute": route.binding})
        links.append({**link, "label": row["name"]})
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
                if {"paired_chart", "host_chart_sha256"} & run.get("runtime", {}).keys():
                    shutil.copyfile(owner_archive(path.parent, run), owner_archive(stage / method, run))
            if previous_path:
                receipt = {
                    **previous,
                    "runs": [*previous["runs"], *receipt["runs"]],
                    "comparisons": [*previous["comparisons"], *receipt["comparisons"]],
                }
            target = stage / receipt_path
            temporary = target.with_suffix(".json.tmp")
            write_json(temporary, receipt)
            temporary.replace(target)
            scenario["variants"] = [*scenario["variants"], *rows]
            case["variantArchives"] = [*case.get("variantArchives", []), *links]
            case["diagnosticProcedureHostReceipt"] = receipt_path
            attached += len(rows)
    return attached
