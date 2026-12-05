"""Publish direct C++ runs recorded alongside matched SDK experiments."""

import hashlib
import json
from zipfile import ZipFile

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


def project_matched_direct(root, method, case, scenario, recipe, runtime, revision):
    """Recompute the portable and variant CLI edges from their own recorded arrays."""
    if case.get("kind") == "classification":
        return _classification_direct(root, method, case, scenario, revision)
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
