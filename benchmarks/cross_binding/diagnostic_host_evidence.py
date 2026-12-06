# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project archived R SDK diagnostics alongside the paired Python SDK runs."""

import json
import shutil
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import (
    path_key,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.run_r_diagnostic_cohort import PROFILE, comparison

RECEIPT = "r-diagnostic-receipt.json"
RUNS = {"r-sdk-binding": "binding", "r-sdk-reference": "reference"}


def archived_operand(root, name, sdk, node):
    archive = read_archive(root / name, sdk, node)
    (output,) = archive["result"]["outputs"]
    return archive, output


def require_same_diagnostic_experiment(previous, replacement, sdk, node):
    """Check that a regenerated portable cohort preserves the recorded scientific experiment."""
    for name in ("python-binding.n4a", "python-reference.n4a"):
        old, new = (read_archive(folder / name, sdk, node) for folder in (previous, replacement))
        if any(old[key] != new[key] for key in ("datasetSha256", "recipe", "result")):
            raise ValueError(f"{previous.name}: regenerated diagnostic experiment differs for {name}")
        old_runtime, new_runtime = (run["run"]["runtime"] for run in (old, new))
        if old_runtime.get("reference_versions") != new_runtime.get("reference_versions"):
            raise ValueError(f"{previous.name}: regenerated diagnostic reference version differs")


def host_archive(directory, method, identifier, run, anchored, sdk, node):
    run_id = run["id"]
    if run_id not in RUNS or run["archive"] != f"{identifier}/{run_id}.n4a":
        raise ValueError(f"{method}/{identifier}: invalid R diagnostic route")
    archive, output = archived_operand(directory, run["archive"], sdk, node)
    observed = archive["run"]
    recipe = archive["recipe"]
    runtime = observed["runtime"]
    if (
        (observed["method"], observed["scenario"], observed["role"]) != (method, identifier, RUNS[run_id])
        or run["mode"] != "in-n4a"
        or runtime != run["runtime"]
        or (recipe["language"], recipe["profile"], recipe["engine"]) != ("R", PROFILE, "nirs4all_fit")
        or runtime["sdk"] != "nirs4all-r"
        or runtime["entrypoint"] != "nirs4all::nirs4all_fit"
        or not runtime["effective_input_audit"]["passed"]
        or archive["datasetSha256"] != anchored["datasetSha256"]
    ):
        raise ValueError(f"{method}/{identifier}: R SDK archive disagrees with the matched diagnostic receipt")
    return archive, output


def diagnostic_measurement(archive, edges, gate):
    [operator] = archive["recipe"]["pipeline"]
    runtime = archive["run"]["runtime"]
    failed = sum(edge["status"] != "pass" for edge in edges)
    return {
        "name": operator["implementation"], "symbol": operator["operator"], "language": "R",
        "version": runtime["n4m_r_version"] if gate == "native" else runtime["stats_version"],
        "status": "measured", f"{gate}Check": "fail" if failed else "pass",
        f"{gate}Delta": {"metric": "Diagnostic fields outside their tolerance", "value": failed, "tolerance": 0},
        "note": f"{runtime['sdk']} {runtime['sdk_version']} · R {runtime['R']} · registered diagnostic controller",
    }


def diagnostic_hosts(directory, root, method, case, receipt, sdk, node):
    """Recompute field checks and bind each displayed comparison to the sealed operands."""
    identifier = path_key(case["id"])
    if case["kind"] != "diagnostics" or receipt["id"] != identifier:
        raise ValueError(f"{method}/{identifier}: expected a matched diagnostic case")
    baseline, left = archived_operand(root, case["native"], sdk, node)
    reference, right = archived_operand(root, case["reference"], sdk, node)
    seen = {}
    for run in receipt["runs"]:
        run_id = run["id"]
        if run_id in seen:
            raise ValueError(f"{method}/{identifier}: duplicate R diagnostic route {run_id}")
        seen[run_id] = host_archive(directory, method, identifier, run, baseline, sdk, node)
    binding, output = seen["r-sdk-binding"]
    expected = {
        "binding_archive_sha256": baseline["sha256"], "reference_archive_sha256": reference["sha256"],
        "methods_revision": baseline["run"]["runtime"]["methods_revision"],
        "methods_library_sha256": baseline["run"]["runtime"]["methods_library_sha256"],
        "python_sdk_version": baseline["run"]["runtime"]["sdk_version"],
    }
    for archive, _ in seen.values():
        runtime = archive["run"]["runtime"]
        if runtime["matched_python_sdk"] != expected or runtime["native_sha256"] != expected["methods_library_sha256"]:
            raise ValueError(f"{method}/{identifier}: R diagnostics use a different Python receipt or Methods build")
    compared = comparison(output, left, "r_sdk_binding_vs_python_sdk_binding", "r-sdk-binding", "python-sdk-binding")
    reference_checks = comparison(output, right, "r_sdk_binding_vs_python_sdk_reference", "r-sdk-binding", "python-sdk-reference")
    comparisons = [dict(edge, right_archive_sha256=baseline["sha256"]) for edge in compared]
    comparisons.extend(dict(edge, right_archive_sha256=reference["sha256"]) for edge in reference_checks)
    variant = {**diagnostic_measurement(binding, compared, "native"), "implementationType": "binding", "bindingRoute": "r"}
    libraries, links = [], []
    if "r-sdk-reference" in seen:
        alternative, alternate_output = seen["r-sdk-reference"]
        comparisons += comparison(output, alternate_output, "r_sdk_binding_vs_r_sdk_reference", "r-sdk-binding", "r-sdk-reference")
        edges = comparison(alternate_output, right, "r_sdk_reference_vs_python_sdk_reference", "r-sdk-reference", "python-sdk-reference")
        library = diagnostic_measurement(alternative, edges, "reference")
        if library["referenceCheck"] == "fail":
            library.update(referenceCheck="informational", externalWarning=True)
        libraries.append(library)
        links.append({"label": library["name"], "path": f"{method}/{identifier}/r-sdk-reference.n4a"})
    if comparisons != receipt["comparisons"]:
        raise ValueError(f"{method}/{identifier}: R diagnostic field comparisons differ from their archives")
    return {"variants": [variant], "libraries": libraries}, {
        "variantArchives": [{"label": variant["name"], "path": f"{method}/{identifier}/r-sdk-binding.n4a"}],
        "libraryArchives": links,
        "diagnosticHostReceipt": f"{method}/{identifier}/{RECEIPT}",
    }


def stage_diagnostic_hosts(source, stage, catalog, sdk, node):
    """Attach R SDK runs to the verified Python SDK cases they used as input."""
    for path in sorted(source.glob("*/comparison-index.json")):
        record = json.loads(path.read_bytes())
        method = path_key(record["method_id"])
        entry = catalog[method]
        cases = {case["id"]: case for case in entry["cases"]}
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        for receipt in record["cases"]:
            identifier = path_key(receipt["id"])
            case, scenario = cases[identifier], scenarios[identifier]
            if any(row.get("bindingRoute") == "r" for row in scenario["variants"]):
                raise ValueError(f"{method}/{identifier}: the R binding route already has a matched run")
            for edge in receipt["comparisons"]:
                edge.pop("right_archive", None)
            rows, links = diagnostic_hosts(path.parent, stage, method, case, receipt, sdk, node)
            for archive in receipt["runs"]:
                relative = Path(archive["archive"])
                shutil.copyfile(path.parent / relative, stage / method / relative)
            write_json(stage / links["diagnosticHostReceipt"], receipt)
            # Re-verification reads the R receipt before the procedure-chart receipt.
            scenario["variants"] = [*rows["variants"], *scenario["variants"]]
            scenario["libraries"] = rows["libraries"]
            case["variantArchives"] = [*links["variantArchives"], *case.get("variantArchives", [])]
            case["libraryArchives"] = links["libraryArchives"]
            case["diagnosticHostReceipt"] = links["diagnosticHostReceipt"]
