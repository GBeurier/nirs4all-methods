# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare standalone classifier bindings on the shared sealed holdouts."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding import run_matched_direct_spectral_hosts as hosts
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    classification_delta,
    compare_classification,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed
from benchmarks.cross_binding.run_shared_spectral_bindings import LANGUAGES, _version

FIELD = "standaloneClassificationBindingsReceipt"
SCHEMA = "nirs4all-methods.standalone-classification-bindings.v1"
FILENAME = "standalone-classification-bindings.json"
LIBRARIES_FIELD = "standaloneClassificationLibrariesReceipt"
LIBRARIES_SCHEMA = "nirs4all-methods.standalone-classification-libraries.v1"
LIBRARIES_FILENAME = "standalone-classification-libraries.json"
OPERATIONS = {"prediction_labels": "predict_labels", "decision_scores": "decision_scores",
              "prediction_probabilities": "predict_probabilities"}


def operands(root, method, case, revision):
    control = case["directControls"]
    path = (root / control["receipt"]).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("the standalone classifier receipt leaves the preview")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != control["sha256"]:
        raise ValueError("the standalone classifier receipt digest differs")
    [receipt] = json.loads(raw)["cases"]
    [cpp] = [row for row in receipt["runs"] if row["id"] == "cli-cpp-dev-release"]
    [node] = cpp["recipe"]["pipeline"]
    reference = read_sealed(root / case["reference"])
    data = reference["dataset"]
    runtime = cpp["runtime"]
    arrays = {name: np.asarray(data[partition][key], dtype="<f8") for name, partition, key in
              (("X", "fit", "x"), ("y", "fit", "y"), ("X_eval", "evaluate", "x"))}
    fingerprints = {name: hashlib.sha256(arrays[key].tobytes()).hexdigest() for name, key in
                    (("x_train", "X"), ("y_train", "y"), ("x_eval", "X_eval"))}
    if (receipt["id"] not in {case["id"], f"{case['id']}-native-cpp"} or node["method"] != method
            or (cpp["recipe"]["language"], cpp["mode"], cpp["role"]) != ("C++", "out-n4a", "direct")
            or runtime["library_revision"] != revision or runtime["effective_input_raw_f64le_sha256"] != fingerprints
            or runtime["dataset_sha256"] != reference["dataset_sha256"]):
        raise ValueError("the classifier binding would use another experiment")
    outputs = {row["name"]: row for row in cpp["outputs"]}
    selected = [outputs[row["field"]] for row in case["classOutputs"]]
    if any(row["sample_ids"] != data["evaluate"]["sample_ids"] or row["classes"] != data["classes"] for row in selected):
        raise ValueError("the standalone classifier labels or sample identities differ")
    if not all(float(value).is_integer() and 0 <= value < len(data["classes"]) for value in arrays["y"].ravel()):
        raise ValueError("the archived calibration labels do not identify the declared classes")
    identity = {"receipt": control["sha256"], "dataset": reference["dataset_sha256"], "revision": revision,
                "library": runtime["native_library_sha256"]}
    tolerance = max((row.get("atol", 0) for row in case["classOutputs"]), default=0)
    return identity, arrays, node["params"], selected, tolerance


def observation(template, values):
    if template["name"] == "prediction_labels":
        ids = np.asarray(values).ravel()
        names = template["classes"]
        if not all(float(value).is_integer() and 0 <= value < len(names) for value in ids):
            raise ValueError("the classifier returned an invalid class ID")
        values = [names[int(value)] for value in ids]
    else:
        values = values.tolist()
    return {**template, "values": values}


def project(root, method, case, revision):
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / FILENAME:
        raise ValueError("invalid standalone classifier binding receipt path")
    evidence = json.loads(path.read_bytes())
    identity, _, _, portable, tolerance = operands(root, method, case, revision)
    if evidence["schema"] != SCHEMA or evidence["identity"] != identity:
        raise ValueError("the classifier binding receipt names another experiment")
    rows = []
    for route, row in evidence["bindings"].items():
        checks = compare_classification(row["outputs"], portable, tolerance)
        labels = next(check["different_labels"] for check in checks if check["field"] == "prediction_labels")
        scores = next((check for check in checks if check["field"] != "prediction_labels"), None)
        delta = ({"metric": "Maximum absolute class output difference", "value": scores["maximum_absolute_difference"],
                  "tolerance": tolerance} if scores else {"metric": "Different labels", "value": labels, "tolerance": 0})
        rows.append({"name": "n4m", "language": LANGUAGES[route], "symbol": method,
                     "status": "measured", "version": _version(route, row["runtime"]),
                     "bindingRoute": route, "implementationType": "binding",
                     "nativeCheck": "pass" if all(check["passed"] for check in checks) else "fail",
                     "nativeDelta": delta, "note": f"Different predicted labels: {labels}."})
    return rows


def library_result(root, case, link, row, reference, tolerance, declared):
    archive_path = (root / link).resolve(strict=True)
    if not archive_path.is_relative_to(root):
        raise ValueError(f"{case['id']}: classification archive leaves the qualification directory")
    source = read_sealed(archive_path)
    if (source["dataset_sha256"] != reference["dataset_sha256"] or source["sha256"] != row["archiveSha256"]
            or source["result"]["outputs"] != row["outputs"]):
        raise ValueError(f"{case['id']}: standalone classification differs from the sealed experiment")
    check = classification_check(reference["result"], {"outputs": row["outputs"]}, tolerance, "reference", "third_party")
    warning = check["status"] == "fail" and declared.get("externalWarning") and declared.get("note")
    return {**declared, "status": "measured", "milliseconds": row["milliseconds"],
            "referenceCheck": "informational" if warning else check["status"],
            "referenceDelta": classification_delta(check), "classificationFields": check["fields"]}


def project_libraries(root, method, case, scenario, revision):
    path = (root / case[LIBRARIES_FIELD]).resolve()
    if path != root / method / case["id"] / LIBRARIES_FILENAME:
        raise ValueError("invalid standalone classifier libraries receipt path")
    evidence = json.loads(path.read_bytes())
    identity, _, _, _, tolerance = operands(root, method, case, revision)
    reference = read_sealed(root / case["reference"])
    if evidence["schema"] != LIBRARIES_SCHEMA or evidence["identity"] != identity:
        raise ValueError("the classifier library receipt names another experiment")
    declared = dict(zip((link["path"] for link in case["libraryArchives"]), scenario["libraries"], strict=True))
    return [library_result(root, case, link, row, reference, tolerance, declared[link])
            for link, row in evidence["libraries"].items()]


def measure_libraries(root, output, revision):
    from threadpoolctl import threadpool_limits

    from benchmarks.cross_binding.classification_third_party import (
        PROFILES,
        direct_blocks,
        match_output_fields,
    )

    root = root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("the output must be outside the sealed evidence directory")
    output.mkdir()
    index = json.loads((root / "index.json").read_bytes())
    summary, refused = Counter(), []
    for method, profiles in PROFILES.items():
        entry = index[method]
        scenarios = {item["id"]: item for item in entry["scenarios"]}
        for case in entry["cases"]:
            if not case.get("directControls") or not case.get("libraryArchives"):
                continue
            identity, _, _, _, tolerance = operands(root, method, case, revision)
            reference = read_sealed(root / case["reference"])
            rows = {}
            for link, declared in zip(case["libraryArchives"], scenarios[case["id"]]["libraries"], strict=True):
                try:
                    source = read_sealed(root / link["path"])
                    runtime = source["run"]["runtime"]
                    if runtime["python"] != platform.python_version():
                        continue
                    step = source["recipe"]["pipeline"][1]
                    sklearn_version = runtime["reference_versions"].get("scikit-learn")
                    [profile] = [profile for profile in profiles if profile.call == step["operator"]
                                 and profile.sklearn_version in ("", sklearn_version)]
                    if source["dataset_sha256"] != identity["dataset"]:
                        raise ValueError("the classified rows differ from the common fixture")
                    with threadpool_limits(limits=1):
                        start = perf_counter()
                        observed = direct_blocks(profile, source["dataset"], step["params"], step["observation"],
                                                 expected_versions=runtime["reference_versions"])
                        elapsed = (perf_counter() - start) * 1000
                    observed = match_output_fields(observed, [item["name"] for item in source["result"]["outputs"]])
                    row = {"archiveSha256": source["sha256"], "outputs": observed, "milliseconds": elapsed}
                    result = library_result(root, case, link["path"], row, reference, tolerance, declared)
                    rows[link["path"]] = row
                    summary[result["referenceCheck"]] += 1
                except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                    refused.append({"scope": f"{method}/{case['id']}", "library": link["label"], "reason": str(error)})
            if rows:
                folder = output / method / case["id"]
                folder.mkdir(parents=True)
                write_json(folder / LIBRARIES_FILENAME, {"schema": LIBRARIES_SCHEMA, "identity": identity, "libraries": rows})
    write_json(output / "summary.json", {"checks": summary, "refused": refused})
    print(json.dumps({"checks": summary, "refused": len(refused)}))
    return int(bool(refused) or not summary or bool(summary["fail"]))


def python_observation(method, params, arrays, templates, version):
    from n4m.roles import method_class

    model = method_class(method)(**params)
    model.fit(arrays["X"], arrays["y"].astype(np.int64))
    methods = {"prediction_labels": model.predict, "decision_scores": model.decision_function,
               "prediction_probabilities": getattr(model, "predict_proba", None)}
    return [observation(row, methods[row["name"]](arrays["X_eval"])) for row in templates], {
        "python": platform.python_version(), "package_version": version}


def run(args):
    from n4m.roles import manifest

    from benchmarks.cross_binding.run_matched_diagnostic_hosts import library_identity

    root, out = args.preview.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("--out must be outside the measured preview")
    out.mkdir()
    available = {row["method_id"]: row for row in manifest()["methods"]}
    library = library_identity(args.library)
    settings = vars(args) | {"node": str(args.node), "library": args.library.resolve(strict=True),
                            "library_sha256": library["sha256"], "expect_wasm_sha256": hashlib.sha256(
                                (args.wasm_package / "n4m.wasm").read_bytes()).hexdigest()}
    if library["git_revision"] != args.revision:
        raise ValueError("the CLI and binding libraries name different revisions")
    index = json.loads((root / "index.json").read_bytes())
    jobs = []
    refused, summary = [], Counter()
    for method, entry in index.items():
        for case in entry["cases"]:
            if case.get("kind") != "classification":
                continue
            key = f"{method}/{case['id']}"
            try:
                identity, arrays, params, templates, tolerance = operands(root, method, case, args.revision)
                if identity["library"] != library["sha256"]:
                    raise ValueError("the classifier bindings use a different Methods binary")
                requests = []
                for row in templates:
                    cell = {"method": method, "scenario": {"id": f"{key}/{row['name']}", "parameters": params}}
                    request, _ = hosts.write_array_request(out / "inputs", cell, available[method], arrays)
                    request["operation"] = OPERATIONS[row["name"]]
                    requests.append(request)
                jobs.append((method, case, identity, arrays, params, templates, tolerance, requests))
            except (KeyError, OSError, TypeError, ValueError) as error:
                refused.append({"scope": key, "reason": str(error)})
    requests = [request for job in jobs for request in job[-1]]
    if not requests:
        write_json(out / "summary.json", {"checks": summary, "refused": refused})
        return 1
    results = hosts.run_hosts(settings, out / "work", requests, list(hosts.ROUTES.values()), hosts.terminal_step(available))
    found = {(family, row["id"]): row for family, result in results.items() for row in result["cases"]}
    for method, case, identity, arrays, params, templates, tolerance, requests in jobs:
        bindings = {}
        for route in LANGUAGES:
            try:
                if route == "python":
                    outputs, runtime = python_observation(method, params, arrays, templates, library["version"])
                else:
                    family = hosts.ROUTES[route]
                    runtime = results[family]["runtime"]
                    outputs = []
                    for request, row in zip(requests, templates, strict=True):
                        values = hosts.host_output(found.get((family, request["id"])), hosts.output_path(request, family))
                        if isinstance(values, str):
                            raise TypeError(values)
                        outputs.append(observation(row, values))
                checks = compare_classification(outputs, templates, tolerance)
                bindings[route] = {"outputs": outputs, "runtime": runtime}
                summary["pass" if all(check["passed"] for check in checks) else "fail"] += 1
            except (KeyError, RuntimeError, TypeError, ValueError) as error:
                refused.append({"scope": f"{method}/{case['id']}", "binding": route, "reason": str(error)})
        folder = out / method / case["id"]
        folder.mkdir(parents=True)
        write_json(folder / FILENAME, {"schema": SCHEMA, "identity": identity, "bindings": bindings})
    write_json(out / "summary.json", {"checks": summary, "refused": refused})
    print(json.dumps({"cases": len(jobs), "checks": summary, "refused": len(refused)}))
    return int(bool(refused) or not jobs or bool(summary["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "out", "library", "node", "wasm-package", "octave-home", "octave-package",
                 "r-library", "rust-linked", "rust-dynamic"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--timeout", type=int, default=600)
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
