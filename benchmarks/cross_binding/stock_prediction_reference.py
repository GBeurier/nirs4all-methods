# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify an independently executed stock prediction reference in both modes."""

import json
from copy import deepcopy

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    _project_external,
    external_comparisons,
)
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import read_archives
from benchmarks.cross_binding.prediction_library_evidence import compare_library
from benchmarks.cross_binding.run_r_matched_libraries import (
    EXECUTION_API,
    MULTIBLOCK,
    R_VERSION,
    ROSA_METHOD,
    SCOPE,
    prepare_plan,
    sha,
)

FIELD = "stockPredictionReference"
REFERENCES = {ROSA_METHOD: MULTIBLOCK}


def _within_case(root, folder, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise ValueError(f"{relative}: stock prediction evidence leaves its case or is missing")
    return path


def _direct_row(method, case, direct, plan, primary, stock, named, cpp_runtime):
    reference, native = direct["reference"], direct["native"]
    runtime = reference["runtime"]
    if (
        direct["stockArchiveSha256"] != stock["run"]["runtime"]["stock_source_archive_sha256"]
        or direct["case"] != case["id"]
        or reference["mode"] != "out-n4a" or reference["role"] != "third_party"
        or reference["recipe"] != plan["recipe"] or reference["outputs"] != stock["result"]["outputs"]
        or runtime["dataset_sha256"] != primary["datasetSha256"]
        or runtime["effective_input_sha256"] != plan["effective"]
        or any(runtime[key] != stock["run"]["runtime"][key] for key in
               ("language_version", "library", "library_version", "native_sha256"))
        or any(direct["nativeBuild"][key] != cpp_runtime[key] for key in
               ("library_revision", "library_sha256", "native_probe_sha256", "library_version", "build_preset"))
        or direct["effectiveInputs"] != plan["effective"]
    ):
        raise ValueError(f"{method}/{case['id']}: direct prediction routes differ from the matched SDK scope")
    check = recompute({"left": "cpp", "right": "r", "metric": "rmse_rel", "tolerance": case["tolerance"]},
                      {"cpp": native, "r": reference})
    if check != direct["comparison"] or check["status"] != "pass":
        raise ValueError(f"{method}/{case['id']}: invalid direct C++/stock comparison")
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": check["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**named, "note": f"R {R_VERSION} · Direct package call on the archived hold-out scope."},
        "native": {"name": "n4m", "language": "C++", "symbol": method, "status": "measured",
                   "version": cpp_runtime["library_version"], "executionRoute": "native_c_abi",
                   "referenceCheck": check["status"], "referenceDelta": {
                       "metric": "Relative RMSE", "value": check["value"], "tolerance": check["tolerance"]}},
        "libraries": [], "variants": [],
        "basisNote": "Both implementations run directly on the ordered calibration and held-out rows of the SDK scope.",
    }


def project_stock_prediction(root, method, case, scenario, sdk, node, revision=None):
    """Derive the two comparisons from the stock call and the exact matched calibration inputs."""
    root = root.resolve()
    receipt = case[FIELD]
    folder = (root / method / case["id"]).resolve()
    if not folder.is_relative_to(root / method) or case["kind"] != "prediction" or method not in REFERENCES:
        raise ValueError(f"{method}/{case['id']}: no declared stock prediction profile")
    library = REFERENCES[method]
    paths = [case["native"], case["reference"], receipt["stockArchive"], receipt["archive"], receipt["cppArchive"]]
    other_links = [link for link in case.get("libraryArchives", []) if link["path"] != receipt["stockArchive"]]
    archives = [_within_case(root, folder, path) for path in [*paths, *(link["path"] for link in other_links)]]
    yaml = root / "runtime/yaml/index.js"
    primary, old, source, stock, cpp, *others = read_archives(
        archives, sdk, node, packaged_yaml=yaml if yaml.is_file() else None,
    )
    runtime = stock["run"]["runtime"]
    plan = prepare_plan(library, method, case["id"], primary["dataset"], primary, old, old, "python-reference")
    source_role = (source["run"]["scenario"], source["run"]["role"], source["run"]["mode"])
    if (
        source_role != (case["id"] + library.suffix, "third_party", "in-n4a")
        or (stock["run"]["scenario"], stock["run"]["role"], stock["run"]["mode"]) != (case["id"], "reference", "in-n4a")
        or primary["sha256"] != receipt["primarySha256"] or old["sha256"] != receipt["analyticalSha256"]
        or source["sha256"] != runtime["stock_source_archive_sha256"]
        or receipt["stockSha256"] != source["sha256"] or receipt["archiveSha256"] != stock["sha256"]
        or receipt["cppSha256"] != cpp["sha256"] or runtime["input_archive_sha256"] != old["sha256"]
        or any(record["run"]["method"] != method or record["datasetSha256"] != primary["datasetSha256"]
               for record in (old, source, stock))
        or source["recipe"] != plan["recipe"] or stock["recipe"] != plan["recipe"]
        or source["result"] != stock["result"]
        or {key: value for key, value in runtime.items() if key != "stock_source_archive_sha256"} != source["run"]["runtime"]
        or (runtime["language_version"], runtime["engine"], runtime["execution_api"], runtime["scope"])
        != (R_VERSION, "nirs4all-r-sdk", EXECUTION_API, SCOPE)
        or runtime["effective_input_sha256"] != plan["effective"]
        or runtime["native_sha256"] != primary["run"]["runtime"]["native_library_sha256"]
    ):
        raise ValueError(f"{method}/{case['id']}: stock reference is not the measured R SDK run on the paired inputs")
    direct_path = _within_case(root, folder, receipt["directReceipt"])
    content = direct_path.read_bytes()
    if sha(content) != receipt["directSha256"]:
        raise ValueError(f"{method}/{case['id']}: direct stock prediction receipt changed")

    projected_case, projected_scenario = deepcopy(case), deepcopy(scenario)
    named = {
        "name": library.package, "symbol": stock["recipe"]["pipeline"][-1]["call"],
        "version": library.version, "language": "R", "status": "measured",
        "note": f"R {R_VERSION} · nirs4all R SDK {runtime['sdk_version']} · {SCOPE}.",
    }
    direct = _direct_row(method, case, json.loads(content), plan, primary, stock, named, cpp["run"]["runtime"])
    checks = external_comparisons(case, primary, cpp, stock, matched_final_refit=True)
    if any(check["status"] != "pass" for check in checks.values()) or checks != receipt["checks"]:
        raise ValueError(f"{method}/{case['id']}: stock and C++ SDK comparison differs from its archives")
    check = checks["referenceComparison"]
    projected_case.update(reference=receipt["archive"], comparison=check, cppNative={
        "archive": receipt["cppArchive"], "sourceArchiveSha256": primary["sha256"],
        "referenceArchiveSha256": stock["sha256"], **checks,
    })
    projected_scenario.update(reference=named, status=check["status"])
    projected_scenario["native"].update(referenceCheck=check["status"], referenceDelta={
        "metric": "Relative RMSE", "value": check["value"], "tolerance": check["tolerance"],
    })
    new_libraries = []
    for row, link, record in zip(
        (row for row, link in zip(scenario["libraries"], case["libraryArchives"], strict=True)
         if link["path"] != receipt["stockArchive"]), other_links, others, strict=True,
    ):
        if record["sha256"] != link["sha256"] or record["datasetSha256"] != stock["datasetSha256"]:
            raise ValueError(f"{method}/{case['id']}: unpaired third-party archive")
        delta, status = compare_library(method, record["result"]["outputs"][0], stock["result"]["outputs"][0],
                                        warned=bool(row.get("externalWarning")))
        new_libraries.append({**row, "referenceDelta": delta, "referenceCheck": status})
    delta, status = compare_library(method, old["result"]["outputs"][0], stock["result"]["outputs"][0], warned=False)
    new_libraries.append({**scenario["reference"], "analyticalControl": True,
                          "referenceDelta": delta, "referenceCheck": status})
    projected_scenario["libraries"] = new_libraries
    projected_case["libraryArchives"] = [*other_links, {"path": case["reference"], "sha256": old["sha256"],
                                                        "label": "Analytical control archive"}]
    projected_scenario["basisNote"] = (
        "The stock R reference and n4m C++ in the SDK fit the same calibration rows and predict the same held-out rows. "
        "The original NumPy calculation remains an analytical control."
    )
    _project_external(method, projected_case, projected_scenario, primary, cpp, stock,
                      revision or primary["run"]["runtime"]["library_revision"], matched_final_refit=True)
    return projected_case, projected_scenario, direct
