# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify an independently executed stock prediction reference in both modes."""

import argparse
import json
import math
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
from benchmarks.cross_binding.procedure_chart_attestation import read_chart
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
LIVE_SCHEMA = "nirs4all-methods.stock-prediction-reference.v1"
LIVE_REFERENCES = {
    "models.multiblock.o2pls": ("R", "4.3.3", "OmicsPLS", "2.1.0", "OmicsPLS::o2m"),
    ROSA_METHOD: ("R", R_VERSION, MULTIBLOCK.package, MULTIBLOCK.version, "multiblock::rosa"),
    "models.specialized.tensor_pls": ("Octave", "10.3.0", "N-way Toolbox", "3.5", "npls → npred"),
}
LIVE_RECIPE_OPERATORS = {
    "models.multiblock.o2pls": {"OmicsPLS::o2m", "r_reference.OmicsPLS"},
    ROSA_METHOD: {"multiblock::rosa"},
    "models.specialized.tensor_pls": {"npls + npred"},
}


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
    yaml = root / "runtime/yaml/index.js"
    packaged_yaml = yaml if yaml.is_file() else None
    if receipt.get("schema") == LIVE_SCHEMA:
        return _project_live_stock(root, method, case, scenario, sdk, node, revision, packaged_yaml)
    folder = (root / method / case["id"]).resolve()
    if not folder.is_relative_to(root / method) or case["kind"] != "prediction" or method not in REFERENCES:
        raise ValueError(f"{method}/{case['id']}: no declared stock prediction profile")
    library = REFERENCES[method]
    paths = [case["native"], case["reference"], receipt["stockArchive"], receipt["archive"], receipt["cppArchive"]]
    library_links = case.get("libraryArchives", [])
    other_links = [link for link in library_links if link["path"] != receipt["stockArchive"]]
    archives = [_within_case(root, folder, path) for path in [*paths, *(link["path"] for link in other_links)]]
    primary, old, source, stock, cpp, *others = read_archives(
        archives, sdk, node, packaged_yaml=packaged_yaml,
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
    return _publish_stock(
        method, case, scenario, named, direct, primary, old, stock, cpp, other_links, others, checks,
        revision,
    )


def _project_live_stock(root, method, case, scenario, sdk, node, revision, packaged_yaml):
    """Recompute a stock-reference comparison from sealed calls and live CLI observations."""
    language, interpreter, package, version, call = LIVE_REFERENCES[method]
    evidence = case[FIELD]
    identifier = case["id"]
    folder = (root / method / identifier).resolve()
    if not folder.is_relative_to(root / method) or case.get("kind") not in {None, "prediction"}:
        raise ValueError(f"{method}/{identifier}: invalid stock prediction scope")
    links = [link for link in case.get("libraryArchives", []) if link["path"] != evidence.get("stockArchive")]
    paths = [case["native"], case["reference"], evidence["archive"], evidence["cppArchive"],
             *(link["path"] for link in links)]
    archives = [_within_case(root, folder, path) for path in paths]
    primary, old, stock, cpp, *others = read_archives(archives, sdk, node, packaged_yaml=packaged_yaml)
    runtime = stock["run"]["runtime"]
    dataset = primary["datasetSha256"]
    learner = stock["recipe"]["pipeline"][-1]
    if source := evidence.get("stockArchive"):
        [selected] = [link for link in case.get("libraryArchives", []) if link["path"] == source]
        source_digest = evidence.get("stockSha256", runtime.get("source_archive_sha256"))
        if (selected["sha256"] != source_digest
                or sha(_within_case(root, folder, source).read_bytes()) != source_digest):
            raise ValueError(f"{method}/{identifier}: the selected stock library differs from its source archive")
        if source_digest != runtime.get("source_archive_sha256"):
            [previous] = read_archives([_within_case(root, folder, source)], sdk, node, packaged_yaml=packaged_yaml)
            seen = previous["run"]["runtime"].get("r_latent_reference", {})
            _, agreement = compare_library(method, previous["result"]["outputs"][0],
                                           stock["result"]["outputs"][0], warned=False)
            if (method != "models.multiblock.o2pls" or previous["datasetSha256"] != dataset
                    or seen.get(package) != version or seen.get("r") != interpreter
                    or previous["recipe"]["pipeline"][-1].get("operator") != "r_reference.OmicsPLS"
                    or agreement != "pass"):
                raise ValueError(f"{method}/{identifier}: the replaced stock route differed from the R SDK")
    if (
        (stock["run"]["scenario"], stock["run"]["role"], stock["run"]["mode"]) != (identifier, "reference", "in-n4a")
        or any(archive["run"]["method"] != method or archive["datasetSha256"] != dataset
               for archive in (old, stock, cpp))
        or any(record["sha256"] != evidence[key] for record, key in (
            (primary, "primarySha256"), (stock, "archiveSha256"), (cpp, "cppSha256")))
        or (stock["recipe"]["language"], runtime["language_version"], runtime["library"], runtime["library_version"])
        != (language, interpreter, package, version)
        or (learner.get("operator") or learner.get("call")) not in LIVE_RECIPE_OPERATORS[method]
        or runtime["cold_replay_exact"] is not True
    ):
        raise ValueError(f"{method}/{identifier}: reference runtime, fixture or archive identity differs")
    if learner.get("operator") == "OmicsPLS::o2m":
        driver = Path(__file__).with_name("qualification_drivers") / "omicspls_reference.R"
        if (runtime.get("sdk") != "nirs4all-r"
                or runtime.get("entrypoint") != "nirs4all::nirs4all_fit + nirs4all::nirs4all_predict"
                or not runtime.get("sdk_revision") or not runtime.get("sdk_package_sha256")
                or runtime.get("driver_sha256") != sha(driver.read_bytes())):
            raise ValueError(f"{method}/{identifier}: the R reference lacks its SDK and driver identity")
    if language == "Octave":
        owner = read_chart(_within_case(root, folder, evidence["ownerArchive"]),
                           runtime["owner_workflow_archive_sha256"])
        result, = owner["record"]["procedure_results"]
        field, = result["outputs"]
        archived, = stock["result"]["outputs"]
        if (owner["artifacts"]["input.dataset"]["identity"]["fingerprint"] != dataset
                or result["sample_ids"] != archived["sample_ids"] or field["values"] != archived["values"]):
            raise ValueError(f"{method}/{identifier}: the author toolbox result differs from its Octave DAG archive")
    raw = _within_case(root, folder, evidence["direct"]).read_bytes()
    if sha(raw) != evidence["directSha256"]:
        raise ValueError(f"{method}/{identifier}: direct stock prediction receipt changed")
    direct = json.loads(raw)
    cli, native = direct["reference"], direct["native"]
    (refit,), (direct_prediction,) = stock["result"]["outputs"], cli["outputs"]
    ids = stock["dataset"]["evaluate"]["sample_ids"]
    if (direct["dataset_sha256"] != dataset or direct["scenario"] != identifier
            or direct["native_library_sha256"] != cpp["run"]["runtime"]["native_library_sha256"]
            or direct["effective_input_sha256"] != runtime["effective_input_sha256"]
            or (cli["language"], cli["language_version"], cli["library"], cli["library_version"])
            != (language, interpreter, package, version)
            or any(output["sample_ids"] != ids for output in (refit, direct_prediction))
            or native["outputs"] != cpp["result"]["outputs"]):
        raise ValueError(f"{method}/{identifier}: direct calls use another scope, library or C++ result")
    _, same = compare_library(method, direct_prediction, refit, warned=False)
    cli_delta, cli_status = compare_library(method, native["outputs"][0], direct_prediction, warned=False)
    primary_runtime = primary["run"]["runtime"]
    cpp_runtime = cpp["run"]["runtime"]
    effective = runtime["effective_input_sha256"]
    if (cpp_runtime["source_archive_sha256"] != primary["sha256"]
            or cpp_runtime["effective_input_sha256"] != effective):
        raise ValueError(f"{method}/{identifier}: C++ did not replay the archived calibration and holdout")
    if "effective_input_sha256" not in primary_runtime:
        if cpp_runtime.get("input_replay", {}).get("sourceArchiveSha256") != primary["sha256"]:
            raise ValueError(f"{method}/{identifier}: the archived calibration and holdout lack a replay attestation")
        # Older archives predate input fingerprints. Use the fingerprint measured by their exact source replay.
        primary_runtime["effective_input_sha256"] = effective
    checks = external_comparisons(case, primary, cpp, stock, matched_final_refit=True)
    if same != "pass" or cli_status != "pass" or any(check["status"] != "pass" for check in checks.values()):
        raise ValueError(f"{method}/{identifier}: the measured stock comparison differs")
    named = {"name": package, "symbol": call, "version": version, "language": language,
             "status": "measured", "verifiedStockReference": True,
             "note": f"{language} {interpreter} on the archived calibration and held-out rows."}
    if source_digest := runtime.get("stock_source_sha256"):
        named["sourceSha256"] = source_digest
    native_row = {"name": "n4m", "symbol": method, "language": "C++", "executionRoute": "native_c_abi",
                  "version": cpp["run"]["runtime"]["library_version"], "status": "measured",
                  "referenceCheck": cli_status, "referenceDelta": cli_delta}
    counterpart = {"id": f"cli/stock/{identifier}", "label": case["label"], "status": cli_status,
                   "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
                   "reference": named.copy(), "native": native_row, "libraries": [], "variants": []}
    projected_case, projected_scenario, counterpart = _publish_stock(
        method, case, scenario, named, counterpart, primary, old, stock, cpp, links, others, checks, revision,
    )
    if libraries := direct.get("libraries"):
        from benchmarks.cross_binding.standalone_prediction_libraries import (
            _check,
            _matches,
        )

        declarations = projected_scenario["libraries"][:len(links)]
        measured = dict(zip((link["path"] for link in links), zip(others, declarations, strict=True), strict=True))
        for path, observation in libraries.items():
            if path not in measured:
                raise ValueError(f"{method}/{identifier}: standalone library is absent from the matched SDK scope")
            archive, declaration = measured[path]
            elapsed = observation["milliseconds"]
            if observation["archiveSha256"] != archive["sha256"] or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError(f"{method}/{identifier}: invalid standalone library receipt")
            output = observation["output"]
            _matches(archive, output)
            check = _check(output, direct_prediction, declaration)
            if check != observation["comparison"]:
                raise ValueError(f"{method}/{identifier}: standalone library difference changed")
            warning = declaration.get("externalWarning") and declaration.get("note")
            counterpart["libraries"].append({
                **declaration, "milliseconds": elapsed,
                "referenceCheck": "informational" if check["status"] == "fail" and warning else check["status"],
                "referenceDelta": {"metric": "Relative RMSE", "value": check["value"], "tolerance": check["tolerance"]},
            })
    return projected_case, projected_scenario, counterpart


def _publish_stock(method, case, scenario, named, direct, primary, old, stock, cpp,
                   other_links, others, checks, revision):
    receipt = case[FIELD]
    library_links = case.get("libraryArchives", [])
    projected_case, projected_scenario = deepcopy(case), deepcopy(scenario)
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
         if link["path"] != receipt.get("stockArchive")), other_links, others, strict=True,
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
        "The stock reference and n4m C++ fit the same calibration rows and predict the same held-out rows. "
        "The original analytical calculation remains an additional control."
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
