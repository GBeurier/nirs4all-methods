"""Publish direct C++ runs recorded alongside matched SDK experiments."""

import hashlib
import json
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.hosted_reference import policy_statement
from benchmarks.cross_binding.matched_route_evidence import (
    _check,
    _require_effective_inputs,
    recompute,
)
from benchmarks.cross_binding.pipeline_qualification import classification_check

DIRECT = "direct_vs_live_reference"
REFERENCE = "sdk_reference_vs_live_reference"
VARIANT = "standalone_variant_vs_portable"


def _delta(check):
    if check["metric"] != "elementwise_allclose":
        name = "Relative RMSE" if check["metric"] == "rmse_rel" else "Maximum absolute error"
        return {"metric": name, "value": check["value"], "tolerance": check["tolerance"]}
    return {
        "metric": "Max absolute spectral difference",
        "value": check["max_abs_error"],
        **({"tolerance": check["atol"]} if check["rtol"] == 0 else {}),
    }


def _cpp(run, revision, method, hardware):
    if run.get("role") != "direct" or run.get("mode") != "out-n4a" or run["recipe"]["language"] != "C++":
        raise ValueError(f"{method}/{run['id']}: expected a standalone C++ invocation")
    runtime = run["runtime"]
    node, = run["recipe"]["pipeline"]
    if node.get("method") != method or runtime.get("library_revision") != revision:
        raise ValueError(f"{method}/{run['id']}: direct method or source revision differs")
    row = {
        "name": runtime["library"], "language": "C++", "symbol": node["operator"],
        "status": "measured", "version": runtime["library_version"],
    }
    if hardware and hardware.get("source") == "local" and (timing := runtime.get("timing")):
        if timing["unit"] != "ms":
            raise ValueError(f"{method}/{run['id']}: unexpected timing unit")
        row.update(milliseconds=timing["median"], statistic="median",
                   samples=len(timing["samples"]), timingScope=timing["scope"])
    return row, node["params"]


CLASS_LABELS = "Different predicted class labels"
CLASS_KEYS = ("left", "right", "fields", "tolerance", "max_absolute_difference", "status")


def _classification_direct(root, method, case, scenario, revision):
    """Recompute the standalone C++ classifier edges recorded beside a matched classification case.

    The receipt is the comparison index of ``run_matched_classification_cpp``. Its live reference must equal the
    sealed SDK reference exactly; C++ is then compared with it on the labels and the declared field only.
    """
    controls = case.get("directControls") or {}
    relative = controls.get("receipt")
    if not relative:
        return None
    path = (root / relative).resolve()
    reference_path = (root / case["reference"]).resolve()
    if not path.is_relative_to(root) or not reference_path.is_relative_to(root):
        raise ValueError(f"{method}/{case['id']}: direct classifier receipt leaves the SDK evidence directory")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != controls.get("sha256"):
        raise ValueError(f"{method}/{case['id']}: direct classifier receipt digest differs")
    (source,) = json.loads(data)["cases"]
    with ZipFile(reference_path) as archive:
        dataset = hashlib.sha256(archive.read("dataset.json")).hexdigest()
        sealed = json.loads(archive.read("result.json"))
    runs = {run["id"]: run for run in source["runs"]}
    edges = {(row["comparison_kind"], row["left"]): row for row in source["comparisons"]}
    direct = edges[(DIRECT, "cli-cpp-dev-release")]
    cpp, live = runs[direct["left"]], runs[direct["right"]]
    # The live reference is the run that the sealed SDK reference must reproduce: whichever reference the case declares.
    pairing = edges[(REFERENCE, live["id"])]
    declared = max((field["atol"] for field in case["classOutputs"] if "atol" in field), default=0.0)
    label = f"{method}/{case['id']}"

    def checked(row, left, right, tolerance):
        observed = classification_check(left, right, tolerance, row["left"], row["right"])
        if any(row[key] != observed[key] for key in CLASS_KEYS) or row["dataset_sha256"] != dataset:
            raise ValueError(f"{label}: recorded {row['left']} vs {row['right']} differs from its outputs")
        return observed

    def native_row(run):
        runtime = run["runtime"]
        node, = run["recipe"]["pipeline"]
        if (run.get("role") != "direct" or run.get("mode") != "out-n4a" or run["recipe"]["language"] != "C++"
                or node.get("method") != method or runtime.get("library_revision") != revision
                or runtime["dataset_sha256"] != dataset
                or runtime["effective_input_raw_f64le_sha256"] != cpp["runtime"]["effective_input_raw_f64le_sha256"]):
            raise ValueError(f"{label}/{run['id']}: expected a standalone C++ classifier on the matched inputs")
        return {"name": "n4m", "language": "C++", "symbol": node["operator"], "status": "measured",
                "version": runtime["library_version"]}, node["params"]

    if (live["role"] != "reference" or live["mode"] != "out-n4a" or direct["tolerance"] != declared
            or cpp["runtime"]["build_profile"] != "dev-release"
            or live["runtime"]["effective_input_raw_f64le_sha256"] != cpp["runtime"]["effective_input_raw_f64le_sha256"]):
        raise ValueError(f"{label}: direct reference, baseline build or tolerance differs")
    checked(pairing, live, sealed, 0.0)
    if pairing["status"] != "pass":
        raise ValueError(f"{label}: the direct reference differs from the sealed SDK reference")
    native, parameters = native_row(cpp)
    observed = checked(direct, cpp, live, declared)

    def delta(check):
        return {"metric": CLASS_LABELS, "value": check["fields"][0]["different_labels"], "tolerance": 0}

    native.update(executionRoute="native_c_abi", referenceCheck=observed["status"], referenceDelta=delta(observed),
                  note=f"Declared field max |Δ| {observed['max_absolute_difference']:.3g} "
                       f"(tolerance {observed['tolerance']:g})")
    variants = []
    for (kind, _), edge in sorted(edges.items()):
        if kind != VARIANT:
            continue
        run = runs[edge["left"]]
        variant, variant_params = native_row(run)
        if variant_params != parameters or edge["right"] != cpp["id"]:
            raise ValueError(f"{label}/{run['id']}: standalone variant uses other parameters or baseline")
        build = checked(edge, run, cpp, edge["tolerance"])
        compared = classification_check(run, live, declared, run["id"], live["id"])
        variant.update(name=f"n4m ({run['runtime']['build_profile']})", implementationType="build",
                       referenceCheck=compared["status"], referenceDelta=delta(compared),
                       nativeCheck=build["status"],
                       nativeDelta={"metric": "Maximum per-class output difference vs portable",
                                    "value": build["max_absolute_difference"], "tolerance": build["tolerance"]})
        variants.append(variant)
    # A declared composite reference carries its explicit composition into the direct scenario unchanged.
    identity = {key: scenario["reference"][key] for key in ("name", "language", "version", "composition", "displaySymbol")
                if key in scenario["reference"]}
    node, = live["recipe"]["pipeline"]
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**identity, "symbol": node["operator"], "status": "measured",
                      "note": "Direct call on the matched calibration and held-out rows"},
        "native": native, "libraries": [], "variants": variants,
        "basisNote": ("Both implementations ran directly on the same binary64 calibration rows, integer class codes "
                      "and held-out rows as the matched SDK pipeline; labels are compared exactly and the declared "
                      "per-class field at the campaign tolerance."),
    }


SELECTION_SCHEMA = "direct-selection-cli-receipt-v1"
SELECTION_LABEL = "Different selected columns"
SELECTION_RUNS = ("python-reference", "r-reference-direct", "cli-cpp-dev-release")


def _selection_edge(row, columns, left, right):
    """Recompute one selected-column comparison from the recorded columns and refuse a recorded edge that differs."""
    different = sorted(set(columns[left]) ^ set(columns[right]))
    observed = {"comparison_kind": row["comparison_kind"], "left": left, "right": right, "metric": "selected_columns",
                "tolerance": 0, "different_columns": different, "membership_differences": len(different),
                "status": "pass" if not different else "fail"}
    if row != observed:
        raise ValueError(f"recorded {left} vs {right} differs from its selected columns")
    return observed


def _selection_inputs(dataset):
    """The fingerprints the direct runs must record: the archived calibration arrays exactly as the SDK stored them."""
    fit = dataset["fit"]

    def raw(values):
        return hashlib.sha256(np.asarray(values, dtype=np.float32).astype("<f8").tobytes()).hexdigest()

    found = {"x_train": raw(fit["x"]), "y_train": raw(fit["y"])}
    if fit.get("fold_ids") is not None:
        found["fold_ids"] = hashlib.sha256(np.asarray(fit["fold_ids"], dtype="<i8").tobytes()).hexdigest()
    return found


def _selection_direct(root, method, case, scenario, revision):
    """Recompute the portable C++ and live R selector edges recorded beside a hosted selection case.

    The receipt is written by ``run_direct_selection_cli``. The live reference must be the sealed SDK reference's R policy
    at its archived package versions and reproduce its selection exactly. C++ is then compared with the live reference on
    the selected columns, both fitted on the archived calibration arrays.
    """
    controls = case.get("directControls") or {}
    relative = controls.get("receipt")
    if not relative:
        return None
    path = (root / relative).resolve()
    reference_path = (root / case["reference"]).resolve()
    if not path.is_relative_to(root) or not reference_path.is_relative_to(root):
        raise ValueError(f"{method}/{case['id']}: direct selection receipt leaves the SDK evidence directory")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != controls.get("sha256"):
        raise ValueError(f"{method}/{case['id']}: direct selection receipt digest differs")
    receipt = json.loads(data)
    (source,) = receipt["cases"]
    label = f"{method}/{case['id']}"
    reference_bytes = reference_path.read_bytes()
    with ZipFile(reference_path) as archive:
        dataset_bytes = archive.read("dataset.json")
        sealed = json.loads(archive.read("result.json"))["outputs"][0]["selected_columns"]
        sealed_runtime = json.loads(archive.read("run.json"))["runtime"]
        sealed_node, = (node for node in json.loads(archive.read("recipe.json"))["pipeline"] if node.get("id") == "test")
    dataset_sha = hashlib.sha256(dataset_bytes).hexdigest()
    if (receipt["schema"] != SELECTION_SCHEMA or (source["id"], source["method"]) != (case["id"], method)
            or source["reference_archive"] != {"path": case["reference"], "sha256": hashlib.sha256(reference_bytes).hexdigest(),
                                               "dataset_sha256": dataset_sha}):
        raise ValueError(f"{label}: direct selection receipt names another case or reference archive")
    runs = {run["id"]: run for run in source["runs"]}
    live, cpp = runs[SELECTION_RUNS[1]], runs[SELECTION_RUNS[2]]
    cpp_node, = cpp["recipe"]["pipeline"]
    live_node, = live["recipe"]["pipeline"]
    archived = json.loads(dataset_bytes)
    inputs = _selection_inputs(archived)
    features = len(archived["fit"]["x"][0])
    if (live["role"], live["mode"], live["recipe"]["language"]) != ("reference", "out-n4a", "R") or (
            cpp["role"], cpp["mode"], cpp["recipe"]["language"], cpp["runtime"]["build_profile"]) != (
            "direct", "out-n4a", "C++", "dev-release") or cpp["runtime"].get("library_revision") != revision:
        raise ValueError(f"{label}: expected a live R reference and the portable C++ role at the evidence revision")
    if (cpp_node["method"] != method or live_node != sealed_node
            or any(cpp_node["params"].get(key, object()) != value for key, value in sealed_node["params"].items())):
        raise ValueError(f"{label}: direct runs use another method or parameters than the sealed reference")
    if live["runtime"].get("reference_versions") != sealed_runtime["reference_versions"] or any(
            run["runtime"].get("dataset_sha256") != dataset_sha or run["runtime"].get("effective_input_sha256") != inputs
            for run in (live, cpp)):
        raise ValueError(f"{label}: direct runs use other package versions or inputs than the sealed reference")
    columns = {SELECTION_RUNS[0]: sealed, SELECTION_RUNS[1]: live["selected_columns"], SELECTION_RUNS[2]: cpp["selected_columns"]}
    if any(not value or value != sorted(set(value)) for value in columns.values()):
        raise ValueError(f"{label}: selected columns are empty, unsorted or repeated")
    edges = {row["comparison_kind"]: row for row in source["comparisons"]}
    if set(edges) != {DIRECT, REFERENCE} or len(edges) != len(source["comparisons"]):
        raise ValueError(f"{label}: direct selection receipt holds other comparisons")
    try:
        pairing = _selection_edge(edges[REFERENCE], columns, SELECTION_RUNS[0], SELECTION_RUNS[1])
        observed = _selection_edge(edges[DIRECT], columns, SELECTION_RUNS[2], SELECTION_RUNS[1])
    except ValueError as error:
        raise ValueError(f"{label}: {error}") from None
    if pairing["status"] != "pass":
        raise ValueError(f"{label}: the live reference differs from the sealed SDK reference")
    runtime = cpp["runtime"]
    native = {"name": runtime["library"], "language": "C++", "symbol": cpp_node["operator"], "status": "measured",
              "version": runtime["library_version"], "executionRoute": "native_c_abi",
              "referenceCheck": observed["status"],
              "referenceDelta": {"metric": SELECTION_LABEL, "value": observed["membership_differences"], "tolerance": 0},
              "note": f"{len(columns[SELECTION_RUNS[2]])} of {features} columns selected, compared exactly on the archived rows"}
    sdk = scenario["reference"]
    named = {key: sdk[key] for key in ("name", "language", "version", "symbol", "displaySymbol",
                                       "implementationScope", "adaptedPolicy") if key in sdk}
    if not {"displaySymbol", "adaptedPolicy"} <= named.keys():
        raise ValueError(f"{label}: the sealed reference exposes no proven hosted R implementation")
    statement = policy_statement(named["adaptedPolicy"], named["displaySymbol"], method)
    versions = live["runtime"]["reference_versions"]
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**named, "status": "measured",
                      "note": f"R {versions['R']} · {named['name']} {versions[named['name']]} called live on the archived "
                              f"calibration rows. {statement}"},
        "native": native, "libraries": [], "variants": [],
        "basisNote": ("Both implementations ran directly on the same binary32 calibration matrix, targets and fold "
                      "identities as the sealed SDK pipeline; the selected columns are compared exactly."),
    }


def project_matched_direct(root, method, case, scenario, recipe, runtime, revision):
    """Recompute the portable and variant CLI edges from their own recorded arrays."""
    if case.get("kind") == "classification":
        return _classification_direct(root, method, case, scenario, revision)
    if case.get("kind") == "selection":
        return _selection_direct(root, method, case, scenario, revision)
    relative = case.get("matchedReceipt")
    controls = case.get("directControls", {}).get("comparisons", ())
    if not relative or not any(row.get("comparison_kind") == DIRECT for row in controls):
        return None
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Matched receipt leaves the SDK evidence directory: {relative}")
    receipt = json.loads(path.read_bytes())
    source = receipt["case"]
    if source["id"] != case.get("archiveScenario", case["id"]):
        raise ValueError(f"{method}: matched direct receipt names another scenario")
    direct, = (row for row in source["comparisons"] if row["comparison_kind"] == DIRECT)
    if direct["metric"] not in {"elementwise_allclose", "rmse_rel", "max_abs"} or direct.get("right_rounded_to_binary32"):
        raise ValueError(f"{method}/{source['id']}: incompatible direct comparison rule")
    runs = {run["id"]: run for run in source["runs"]}
    cpp, reference = runs[direct["left"]], runs[direct["right"]]
    paired, = (row for row in source["comparisons"]
               if row["comparison_kind"] == REFERENCE and row["right"] == reference["id"])
    sdk_ref = runs[paired["left"]]
    if (not case["reference"].endswith("/" + sdk_ref["archive"])
            or runtime != sdk_ref["runtime"] or recipe["language"] != reference["recipe"]["language"]
            or reference["role"] != "reference" or reference["mode"] != "out-n4a"):
        raise ValueError(f"{method}/{source['id']}: SDK and direct reference provenance differ")
    node, = reference["recipe"]["pipeline"]
    reference_node, = (item for item in recipe["pipeline"] if item.get("operator") == node["operator"])
    fingerprints, required = (
        ("effective_input_raw_f64le_sha256", {"x_fit", "x_evaluate"})
        if direct["metric"] == "elementwise_allclose"
        else ("effective_input_sha256", {"x_train", "y_train", "x_eval"})
    )
    if reference_node["params"] != node["params"] or any(
        runtime.get(key) != value for key, value in reference["runtime"].items()
        if key not in {"execution", fingerprints}
    ):
        raise ValueError(f"{method}/{source['id']}: reference call or package versions differ")
    hardware = receipt.get("hardware")
    native, parameters = _cpp(cpp, revision, method, hardware)
    if cpp["runtime"]["build_profile"] != "dev-release":
        raise ValueError(f"{method}/{source['id']}: standalone baseline is not the portable C++ build")
    for run in (cpp, reference, sdk_ref):
        if not required <= run["runtime"].get(fingerprints, {}).keys():
            raise ValueError(f"{method}/{source['id']}: {run['id']} lacks the matched input fingerprints")
    _require_effective_inputs(method, [cpp, reference, sdk_ref])
    observed = recompute(direct, runs)
    _check(f"{method}/{source['id']}", direct, observed)
    native.update(referenceCheck=observed["status"], referenceDelta=_delta(observed), executionRoute="native_c_abi")
    variants = []
    for edge in source["comparisons"]:
        if edge["comparison_kind"] != VARIANT or edge["right"] != cpp["id"]:
            continue
        run = runs[edge["left"]]
        variant, variant_params = _cpp(run, revision, method, hardware)
        if variant_params != parameters:
            raise ValueError(f"{method}/{source['id']}: standalone variant uses different parameters")
        if run["runtime"].get(fingerprints) != cpp["runtime"][fingerprints]:
            raise ValueError(f"{method}/{source['id']}: standalone variant uses different fit or evaluation input")
        _require_effective_inputs(method, [cpp, run, reference])
        _check(f"{method}/{source['id']}/{run['id']}", edge, recompute(edge, runs))
        compared = recompute({**direct, "left": run["id"]}, runs)
        variant.update(implementationType="build", referenceCheck=compared["status"], referenceDelta=_delta(compared),
                       nativeCheck=edge["status"], nativeDelta=_delta(edge))
        variants.append(variant)
    identity = {key: scenario["reference"][key] for key in ("name", "language", "version")}
    symbol = scenario["reference"].get("symbol") or node["operator"]
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": observed["status"],
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**identity, "symbol": symbol, "status": "measured", "note": f"Direct call: {node['operator']}"},
        "native": native, "libraries": [], "variants": variants,
        **({"hardware": hardware} if hardware else {}),
        "basisNote": "Both implementations ran directly on the same materialized calibration and held-out rows.",
    }
