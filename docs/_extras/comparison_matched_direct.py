"""Publish direct C++ runs recorded alongside matched SDK experiments."""

import json

from benchmarks.cross_binding.matched_route_evidence import (
    _check,
    _require_effective_inputs,
    recompute,
)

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


def project_matched_direct(root, method, case, scenario, recipe, runtime, revision):
    """Recompute the portable and variant CLI edges from their own recorded arrays."""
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
