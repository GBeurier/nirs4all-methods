# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify an independently executed stock prediction reference in both modes."""

import argparse
import json
import os
import shutil
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    _project_external,
    external_comparisons,
)
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.prediction_library_evidence import compare_library
from benchmarks.cross_binding.run_r_matched_libraries import (
    EXECUTION_API,
    LWPLS,
    LWPLS_METHOD,
    MULTIBLOCK,
    R_VERSION,
    ROSA_METHOD,
    SCOPE,
    prepare_plan,
    sha,
)
from benchmarks.cross_binding.selector_library_evidence import ADAPTED_PRIMITIVE

FIELD = "stockPredictionReference"
REFERENCES = {ROSA_METHOD: MULTIBLOCK, LWPLS_METHOD: LWPLS}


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
        "id": f"cli/stock/{case['id']}", "label": case["label"], "status": check["status"],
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
    library_links = case.get("libraryArchives", [])
    other_links = [link for link in library_links if link["path"] != receipt["stockArchive"]]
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
        "verifiedStockReference": True,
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
        (row for row, link in zip(scenario["libraries"], library_links, strict=True)
         if link["path"] != receipt["stockArchive"]), other_links, others, strict=True,
    ):
        if record["sha256"] != link["sha256"] or record["datasetSha256"] != stock["datasetSha256"]:
            raise ValueError(f"{method}/{case['id']}: unpaired third-party archive")
        delta, status = compare_library(method, record["result"]["outputs"][0], stock["result"]["outputs"][0],
                                        warned=bool(row.get("externalWarning")))
        new_libraries.append({**row, "referenceDelta": delta, "referenceCheck": status})
    delta, status = compare_library(method, old["result"]["outputs"][0], stock["result"]["outputs"][0], warned=False)
    old_reference = {**scenario["reference"], "analyticalControl": True}
    if method == LWPLS_METHOD:
        old_reference.update(symbol="PLSRegression", implementationScope=ADAPTED_PRIMITIVE,
                             note="Query-local weights and centering followed by sklearn.cross_decomposition.PLSRegression.")
    new_libraries.append({**old_reference,
                          "referenceDelta": delta, "referenceCheck": status})
    projected_scenario["libraries"] = new_libraries
    projected_case["libraryArchives"] = [*other_links, {"path": case["reference"], "sha256": old["sha256"],
                                                        "label": "Analytical control archive"}]
    projected_scenario["basisNote"] = (
        "The stock R reference and n4m C++ in the SDK fit the same calibration rows and predict the same held-out rows. "
        "The original calculation remains a control."
    )
    _project_external(method, projected_case, projected_scenario, primary, cpp, stock,
                      revision or primary["run"]["runtime"]["library_revision"], matched_final_refit=True)
    return projected_case, projected_scenario, direct


def stage_stock_reference(preview, method, measured_r, native_library, out, sdk, node):
    """Seal the declared stock reference beside the verified C++ prediction and its standalone control."""

    from benchmarks.cross_binding.cpp_pipeline_prediction import replay_prediction
    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    native_library = native_library.resolve(strict=True)
    library = REFERENCES[method]
    entry = json.loads((preview / "index.json").read_bytes())[method]
    measured_r = measured_r / method
    r_results = {case["id"].removesuffix(library.suffix): case
                 for case in json.loads((measured_r / "comparison-index.json").read_bytes())["cases"]}
    _, runtime = runtime_versions(native_library)
    if out.exists() or out.resolve().is_relative_to(preview.resolve()):
        raise ValueError(f"{out}: expected a new directory outside the source preview")
    with TemporaryDirectory(dir=out.parent) as temp:
        work = Path(temp)
        stage = work / "preview"
        stage.mkdir()
        copy = os.link if preview.stat().st_dev == stage.stat().st_dev else shutil.copy2
        shutil.copytree(preview / method, stage / method, copy_function=copy)
        for case, scenario in zip(entry["cases"], entry["scenarios"], strict=True):
            case_id = case["id"]
            if case_id not in r_results:
                continue
            r_run, r_direct = r_results[case_id]["runs"]
            if r_run["id"] != library.run_id or r_direct["id"] != library.direct_id:
                raise ValueError(f"{case_id}: expected the declared R SDK and direct runs")
            folder = (stage / method / case_id).resolve()
            measured_path = _within_case(measured_r, measured_r.resolve(), r_run["archive"])
            paths = [_within_case(stage, folder, relative) for relative in (
                case["native"], case["reference"], case["cppNative"]["archive"])]
            original, previous_ref, cpp, r_archive = read_archives([*paths, measured_path], sdk, node)
            replay = replay_prediction(case_id, cpp["dataset"], cpp["recipe"], cpp["run"]["runtime"],
                                       runtime, native_library)
            if any(replay[key] != cpp["result"][key] for key in ("outputs", "metrics")):
                raise ValueError(f"{case_id}: the sealed C++ prediction did not replay exactly")
            stock_run = {"id": "r-stock-reference", "mode": "in-n4a", "role": "reference",
                         "recipe": r_archive["recipe"], "runtime": {**r_archive["run"]["runtime"],
                             "stock_source_archive_sha256": r_archive["sha256"]}, **r_archive["result"]}
            stock_collect = work / case_id
            collect({"method_id": method, "cases": [{"id": case_id, "inputs": r_archive["dataset"], "runs": [stock_run]}]},
                    "learner", stock_collect, sdk, node)
            reference_path = folder / "r-stock-reference.n4a"
            stock_path = folder / measured_path.name
            direct_path = folder / "direct-r-stock-reference.json"
            if FIELD in case or reference_path.exists() or direct_path.exists():
                raise ValueError(f"{case_id}: the source preview already holds a stock reference")
            shutil.copyfile(stock_collect / case_id / reference_path.name, reference_path)
            if stock_path.exists():
                if sha(stock_path.read_bytes()) != r_archive["sha256"]:
                    raise ValueError(f"{case_id}: an earlier stock archive holds another run")
            else:
                shutil.copyfile(measured_path, stock_path)
            stock, = read_archives([reference_path], sdk, node)
            matched_path = _within_case(stage, folder, case["matchedReceipt"])
            matched = json.loads(matched_path.read_bytes())
            cpp_direct, = (run for run in matched["case"]["runs"] if run["id"] == "cli-cpp-dev-release")
            plan = prepare_plan(library, method, case_id, original["dataset"], original, previous_ref, previous_ref,
                                "python-reference")
            if cpp_direct["runtime"]["effective_input_sha256"] != plan["effective"]:
                raise ValueError(f"{case_id}: standalone C++ used different inputs")
            direct_comparison = recompute(
                {"left": "cpp", "right": "r", "metric": "rmse_rel", "tolerance": case["tolerance"]},
                {"cpp": cpp_direct, "r": r_direct})
            build_fields = ("library_revision", "library_sha256", "native_probe_sha256", "library_version", "build_preset")
            write_json(direct_path, {"case": case_id, "stockArchiveSha256": r_archive["sha256"],
                                    "native": cpp_direct, "nativeBuild": {key: cpp_direct["runtime"][key] for key in build_fields},
                                    "reference": r_direct, "effectiveInputs": plan["effective"], "comparison": direct_comparison})
            checks = external_comparisons(case, original, cpp, stock, matched_final_refit=True)
            case[FIELD] = {"stockArchive": str(stock_path.relative_to(stage)), "stockSha256": r_archive["sha256"],
                           "archive": str(reference_path.relative_to(stage)), "archiveSha256": stock["sha256"],
                           "cppArchive": case["cppNative"]["archive"], "cppSha256": cpp["sha256"],
                           "primarySha256": original["sha256"], "analyticalSha256": previous_ref["sha256"],
                           "directReceipt": str(direct_path.relative_to(stage)), "directSha256": sha(direct_path.read_bytes()),
                           "checks": checks}
            project_stock_prediction(stage, method, case, scenario, sdk, node)
            print(f"{method}/{case_id}: direct + SDK pass", flush=True)
        missing = r_results.keys() - {case["id"] for case in entry["cases"]}
        if missing or not r_results:
            raise ValueError(f"{method}: R runs must match the source preview ({sorted(missing)})")
        write_json(stage / "index.json", {method: entry})
        stage.rename(out)


def main():
    parser = argparse.ArgumentParser(description=stage_stock_reference.__doc__)
    for arg in ("preview", "measured-r", "native-library", "out", "core-sdk"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--method", choices=sorted(REFERENCES), required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    stage_stock_reference(args.preview, args.method, args.measured_r, args.native_library,
                          args.out, args.core_sdk, args.node)


if __name__ == "__main__":
    main()
