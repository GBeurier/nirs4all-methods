"""Stock R package transforms run through the public R SDK, and what they may be claimed for.

Two kinds of record meet here and are never merged.

* The **owner proof** is an archive the R SDK owner sealed under ``nirs4all-r.external-transform-qualification``.
  It holds the stock package callable run in a fresh process, the same callable through the SDK (traced call
  counts, exact binary64 equality) and the equivalent n4m C++ role. It stays on the owner's wire and bytes.
* The **Methods run** is a new ``third_party`` archive Methods seals after running the original R SDK entry point
  on the exact dataset of one Methods scope. Only it can enter a scope's comparison: the owner proof ran other rows.

This module holds the arithmetic and the claims: which options and rows a package callable can stand for, the
checks an owner record must pass, how a Methods run is built from a measurement, and the gate a package must pass
before it replaces a selected reference. Process execution and sealing are in ``run_r_external_transforms.py``.
"""

import base64
import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import R_EXTERNAL_TRANSFORM_WIRE
from benchmarks.cross_binding.spectral_live_evidence import (
    PROSPECTR_SNV_OPTIONS,
    prospectr_snv_refusal,
)

WIRE = R_EXTERNAL_TRANSFORM_WIRE
ROUTE = "r-prospectr-sdk"
ENTRYPOINT = "nirs4all_r_pipeline_from_recipe; nirs4all_fit + nirs4all_predict + nirs4all_preprocess"
OWNER_ROLE = "sdk-external-reference"
GRAPH_KIND = "r_native_sdk"
# The equivalent n4m C++ role must stay within this predeclared rule of the stock callable: |a - b| <= atol + rtol |b|.
N4M_ATOL, N4M_RTOL = 2e-12, 2e-11
# The documented stock-MSC precision loss: with reference mean 500 and spread 0.19 (condition number about 1.4e6)
# prospectr differs from the centred two-pass solve by 6.1e-8 at most, where n4m differs by 2.3e-13.
OFFSET_SCENARIO = "pls-tall-normal-offset-seed612-v1"
OFFSET_PROSPECTR_LOSS = "6.1e-08"

PROFILES = {
    "prospectr.standardNormalVariate": {
        "method": "preprocessing.scatter.snv", "package": "prospectr", "callable": "standardNormalVariate",
        "symbol": "prospectr::standardNormalVariate", "formals": ["X"], "n4m": "nirs4all_snv(ddof = 1L)",
        "fitted_reference": False,
    },
    "prospectr.msc": {
        "method": "preprocessing.scatter.msc", "package": "prospectr", "callable": "msc",
        "symbol": "prospectr::msc", "formals": ["X", "ref_spectrum"], "n4m": "nirs4all_msc()",
        "fitted_reference": True,
    },
}
BY_METHOD = {profile["method"]: name for name, profile in PROFILES.items()}


@dataclass(frozen=True)
class Pins:
    """What the measured runtime must be, so a record of another R, package, SDK or library is refused."""

    sdk_commit: str = "1075574dff021310772022de6eea047e3c122bb7"
    methods_revision: str = "e1168a37a8b0132348b8abed5f3d3f75b1e36663"
    library_sha256: str = "22372cacb47e1e812ee426614680b7b0ee56794707065cdc1cd981160f5f7743"
    r_version: str = "4.3.3"
    package_version: str = "0.2.8"


PINS = Pins()


def f64_digest(values) -> str:
    """SHA-256 of the row-major little-endian binary64 bytes of a matrix."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype="<f8")).tobytes()).hexdigest()


def decode_matrix(block: dict) -> np.ndarray:
    """A driver matrix (base64 little-endian binary64, row-major) after its row/column count and digest are checked."""
    # R's base64 encoder wraps its lines; the characters themselves must still all be base64.
    raw = base64.b64decode("".join(block["f64le_base64"].split()), validate=True)
    rows, cols = block["rows"], block["cols"]
    if len(raw) != 8 * rows * cols or hashlib.sha256(raw).hexdigest() != block["raw_f64le_sha256"]:
        raise ValueError("The matrix bytes do not match their shape or digest")
    return np.frombuffer(raw, dtype="<f8").reshape(rows, cols).copy()


def exact_constant_rows(rows) -> list[int]:
    """Indices of rows whose values are all identical, where a row standard deviation or slope is exactly zero."""
    return [int(i) for i, row in enumerate(np.asarray(rows, dtype=float)) if np.all(row == row[0])]


def snv_option_refusal(params: dict) -> str | None:
    """Why ``prospectr::standardNormalVariate`` has no form for these SNV options, or None for centre + scale at ddof 1."""
    return prospectr_snv_refusal(params, np.zeros((0, 1)))


def scope_refusal(profile: str, params: dict, dataset: dict) -> dict | None:
    """``{"kind", "reason"}`` when the stock callable cannot stand for this scope, else None.

    ``kind`` is ``option`` when the callable has no form for the options (a property of its signature, with no row
    needed) and ``domain`` when an exactly constant row makes it undefined (0 / 0, or a zero slope). The decision is a
    function of the scope's own options and rows, so a scope cannot be claimed by changing a label.
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown external profile {profile!r}")
    if profile == "prospectr.standardNormalVariate" and (reason := snv_option_refusal(params)):
        return {"kind": "option", "reason": reason}
    if profile == "prospectr.msc" and params:
        return {"kind": "option", "reason": "prospectr::msc takes no option of this method; it is fitted on the "
                "calibration column means"}
    for block in ("fit", "evaluate"):
        constant = exact_constant_rows(dataset[block]["x"])
        if constant:
            return {"kind": "domain", "reason": f"{block} rows {constant} are exactly constant, where "
                    f"{PROFILES[profile]['symbol']} is undefined"}
    return None


def dataset_join(owner: dict, scope: dict) -> dict:
    """Compare two dataset records value by value: identifiers, axis, unit, shape and the binary32 rows.

    ``equal_rows`` counts the rows, by position, whose binary32 values are identical, so a near miss (two engineered
    rows of a scenario) is told from unrelated data.
    """
    blocks = {}
    for block in ("fit", "evaluate"):
        left, right = owner[block], scope[block]
        values = [np.asarray(part["x"], dtype=np.float32) for part in (left, right)]
        same_shape = values[0].shape == values[1].shape
        blocks[block] = {
            "sample_ids": left["sample_ids"] == right["sample_ids"], "axis": left["axis"] == right["axis"],
            "axis_unit": left.get("axis_unit") == right.get("axis_unit"), "shape": same_shape,
            "values": same_shape and bool(np.array_equal(values[0], values[1])),
        }
    equal_rows = {block: int(np.sum(np.all(np.asarray(owner[block]["x"], dtype=np.float32)
                                           == np.asarray(scope[block]["x"], dtype=np.float32), axis=1)))
                  if blocks[block]["shape"] else 0 for block in blocks}
    return {"blocks": blocks, "equal_rows": equal_rows,
            "rows": {block: len(owner[block]["sample_ids"]) for block in blocks},
            "identical": all(all(item.values()) for item in blocks.values())}


def _require(condition, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _output(result: dict, partition: str) -> dict:
    (found,) = (item for item in result["outputs"] if item["partition"] == partition)
    return found


def verify_owner_record(record: dict, pins: Pins = PINS) -> dict:
    """Check one owner archive (read under ``WIRE``) and summarise what it proves.

    The record must show the stock callable and the SDK agreeing exactly, the SDK routed through its public entry
    point with the traced call counts of the callable, and the equivalent n4m role compared under the predeclared
    rule. A result the rule does not accept is reported as a difference, never as a match.
    """
    _require(record.get("wire") == WIRE, "The record is not an external-transform qualification record")
    run, result, recipe = record["run"], record["result"], record["recipe"]
    profile = run["method"]
    _require(profile in PROFILES and run["mode"] == "in-n4a" and run["role"] == OWNER_ROLE,
             "The record is not an SDK external-reference run of a known profile")
    spec = PROFILES[profile]
    runtime, direct = run["runtime"], run["direct_runtime"]
    package = runtime["external_package"]
    _require(runtime["sdk"] == "nirs4all-r" and runtime["sdk_git_commit"] == pins.sdk_commit
             and str(runtime["sdk_source_dirty"]) in {"0", "False", "false"}, "The R SDK is not the pinned clean commit")
    _require(runtime["library_revision"] == pins.methods_revision
             and runtime["native_library_sha256"] == pins.library_sha256, "The Methods library is not the pinned one")
    _require(package["package"] == spec["package"] and package["version"] == pins.package_version
             and direct["R"] == runtime["R"] == pins.r_version and direct["prospectr"] == package,
             "The package, its version or R differ between the direct process and the SDK process")
    observed = result["observations"]
    _require(observed["stock_callable"] == spec["symbol"] and observed["direct_process_loaded_nirs4all"] is False
             and observed["row_ids_and_axis_preserved"] is True and observed["preprocess_equals_predict_input"] in {True, None},
             "The direct process or the row identities are not as required")
    _require(recipe["sdk"] == "nirs4all-r" and recipe["entrypoint"].startswith("nirs4all_r_pipeline_from_recipe"),
             "The recipe does not name the public R SDK entry point")
    refused = observed["predict_refusal"]
    fit_calls, predict_calls = observed["fit_calls"], observed["predict_calls"]
    _require(fit_calls == 1 and ((predict_calls == 1 and refused is None) or (predict_calls == 0 and refused)),
             "The traced call counts do not match one fit and one predict, or one refused predict")
    outputs = {output["partition"]: output for output in result["outputs"]}
    _require(set(outputs) == ({"calibration", "heldout"} if refused is None else {"calibration"}),
             "The archived partitions do not match the predict outcome")
    for output in outputs.values():
        values = np.asarray(output["values"], dtype=float)
        _require(output["dtype"] == "float64" and list(values.shape) == output["shape"]
                 and f64_digest(values) == output["raw_f64le_sha256"] and np.all(np.isfinite(values)),
                 "An archived output differs from its digest or is not finite")
    _require(observed["calibration_equals_direct"] is True
             and (refused is not None or observed["heldout_equals_direct"] is True),
             "The SDK rows do not equal the stock callable's rows exactly")
    n4m = observed["n4m_cpp"]
    _require(n4m["atol"] == N4M_ATOL and n4m["rtol"] == N4M_RTOL and n4m["step"] == spec["n4m"],
             "The n4m comparison is not the predeclared rule or role")
    comparisons = {part: n4m[part] for part in ("calibration", "heldout") if n4m.get(part)}
    for part, comparison in comparisons.items():
        _require(isinstance(comparison["within_tolerance"], bool) and comparison["max_abs"] >= 0
                 and math.isfinite(comparison["max_abs"]), f"The n4m {part} comparison is malformed")
    expected = (profile == "prospectr.msc" and run["scenario"] == OFFSET_SCENARIO)
    heldout = comparisons.get("heldout")
    if expected:
        _require(heldout and not heldout["within_tolerance"] and f"{heldout['max_abs']:.1e}" == OFFSET_PROSPECTR_LOSS,
                 "The documented +500 offset difference is not the recorded one")
    else:
        _require(all(c["within_tolerance"] for c in comparisons.values()),
                 "The n4m role is outside the predeclared rule on a case that must agree")
    return {
        "archive_sha256": record["sha256"], "method": profile, "scenario": run["scenario"],
        "dataset_sha256": record["datasetSha256"],
        "shape": {part: output["shape"] for part, output in outputs.items()},
        "fit_calls": fit_calls, "predict_calls": predict_calls, "predict_refusal": refused,
        "n4m_max_abs": {part: c["max_abs"] for part, c in comparisons.items()},
        "n4m_within_rule": {part: c["within_tolerance"] for part, c in comparisons.items()},
        "documented_difference": expected,
    }


def refusal_reasons(measurement: dict) -> list[str]:
    """Why a driver measurement must not be sealed as a numeric comparison: refusals the SDK or package recorded."""
    reasons = []
    for key in ("fit_refusal", "predict_refusal"):
        if measurement["sdk"].get(key):
            reasons.append(f"R SDK {key.split('_')[0]}: {measurement['sdk'][key]}")
    for part in ("calibration", "heldout"):
        block = measurement["direct"].get(part) or {}
        if "error" in block:
            reasons.append(f"stock callable {part}: {block['error']}")
    return reasons


def _matrix(measurement: dict, source: str, part: str) -> np.ndarray:
    return decode_matrix(measurement[source][part])


def verify_measurement(measurement: dict, dataset: dict, profile: str, pins: Pins = PINS) -> dict:
    """Check one rerun of the R SDK entry point on a scope's exact dataset; return what it proves.

    The SDK rows must equal the stock callable's rows bit for bit, each routed once through the callable, with row
    identities kept, a fitted reference equal to the calibration column means (MSC), and the n4m role inside the
    predeclared rule. Anything else raises: a measurement that disagrees is not a comparison.
    """
    spec = PROFILES[profile]
    direct, sdk = measurement["direct"], measurement["sdk"]
    _require(direct["mode"] == "direct" and sdk["mode"] == "sdk" and direct["profile"] == sdk["profile"] == profile,
             "The measurement does not hold one direct and one SDK run of the profile")
    _require(direct["nirs4all_loaded"] is False, "The stock callable ran in a process that loaded the SDK")
    _require(direct["dataset_sha256"] == sdk["dataset_sha256"] == measurement["dataset_file_sha256"],
             "The direct and SDK runs did not read the same dataset file")
    package = sdk["runtime"]["external_package"]
    _require(package == direct["runtime"]["prospectr"] and package["version"] == pins.package_version
             and package["package"] == spec["package"] and sdk["runtime"]["R"] == direct["runtime"]["R"] == pins.r_version,
             "The package, its version or R differ between the two processes")
    _require(sdk["runtime"]["library_revision"] == pins.methods_revision
             and sdk["runtime"]["native_library_sha256"] == pins.library_sha256, "The Methods library is not the pinned one")
    step, model = json.loads(sdk["recipe_text"])["pipeline"]
    _require(sdk["rebuilt_profile"] == profile and step == {"class": f"r.{profile}", "params": {}} and "model" in model,
             "The SDK did not run the profile through its exported R-native recipe")
    _require(not refusal_reasons(measurement), "The measurement recorded a refusal")
    _require(sdk["fit_calls"] == 1 and sdk["predict_calls"] == 1 and sdk["preprocess_equals_predict_input"] is True
             and sdk["calibration_labels_preserved"] is True and sdk["heldout_labels_preserved"] is True,
             "The traced calls, preprocess equality or row labels are not as required")
    state = sdk["fitted_state"]
    _require(state["profile"] == profile and state["package"] == spec["package"] and state["callable"] == spec["callable"]
             and state["package_version"] == pins.package_version
             and state["n_features"] == len(dataset["fit"]["axis"]), "The fitted state is not the profile's")
    summary = {"profile": profile, "dataset_sha256": measurement["dataset_file_sha256"], "fit_calls": 1, "predict_calls": 1}
    for part in ("calibration", "heldout"):
        left, right = _matrix(measurement, "direct", part), _matrix(measurement, "sdk", part)
        _require(np.array_equal(left, right) and np.all(np.isfinite(left)),
                 f"The SDK {part} rows are not the stock callable's rows")
        rows = dataset["fit" if part == "calibration" else "evaluate"]
        _require(left.shape == (len(rows["sample_ids"]), len(rows["axis"])), f"The {part} shape differs from the dataset")
        n4m = _matrix(measurement["sdk"], "n4m", part) if measurement["sdk"]["n4m"].get(part) else None
        _require(n4m is not None, f"The n4m {part} rows are missing")
        gap = float(np.max(np.abs(left - n4m)))
        _require(bool(np.all(np.abs(left - n4m) <= N4M_ATOL + N4M_RTOL * np.abs(n4m))),
                 f"The n4m role is outside the predeclared rule on the {part} rows (max {gap:.3e})")
        summary[f"n4m_max_abs_{part}"] = gap
    if spec["fitted_reference"]:
        reference = decode_matrix(sdk["fitted_reference"])
        means = np.mean(np.asarray(dataset["fit"]["x"], dtype=float), axis=0)
        _require(np.array_equal(reference, decode_matrix(direct["reference"])) and reference.shape == (1, means.size),
                 "The fitted reference is not the stock callable's reference")
        summary["reference_vs_column_means_max_abs"] = float(np.max(np.abs(reference[0] - means)))
    return summary


def refusal_receipt(profile: str, scope: str, params: dict, refusal: dict, measurement: dict | None,
                    signature: dict) -> dict:
    """The receipt of a scope the stock callable cannot stand for, with the concrete behaviour that proves it.

    An option refusal rests on the callable's formal arguments. A domain refusal rests on a live run: the SDK refuses
    before calling the callable, and the callable itself returns non-finite rows. It carries no numeric comparison.
    """
    spec = PROFILES[profile]
    _require(signature["formals"] == spec["formals"] and signature["callable"] == spec["callable"],
             "The recorded signature is not the profile's callable")
    receipt = {"scope": scope, "profile": profile, "symbol": spec["symbol"], "params": params,
               "kind": refusal["kind"], "reason": refusal["reason"], "formals": signature["formals"],
               "claim": "no numeric cell"}
    if refusal["kind"] == "domain":
        _require(measurement is not None, "A domain refusal needs its live measurement")
        sdk, direct = measurement["sdk"], measurement["direct"]
        _require(sdk["fit_calls"] == 0 and sdk["fit_refusal"], "The SDK did not refuse before calling the callable")
        nonfinite = {part: bool(not np.all(np.isfinite(decode_matrix(direct[part])))) for part in ("calibration", "heldout")
                     if "error" not in direct[part]}
        receipt["sdk_refusal"] = sdk["fit_refusal"]
        receipt["sdk_callable_calls"] = sdk["fit_calls"]
        receipt["stock_callable_nonfinite"] = nonfinite
        receipt["n4m_role"] = {"step": spec["n4m"], "refusal": sdk["n4m"].get("fit_refusal")}
    return receipt


def third_party_run(measurement: dict, dataset: dict, profile: str, *, owner_proof: dict, sdk_tarball_sha256: str,
                    pins: Pins = PINS) -> dict:
    """The Methods ``third_party`` run of one scope: its R-native recipe, runtime record and held-out rows.

    The outputs are the SDK's held-out rows exactly as it returned them (binary64). Nothing is rounded here; the
    comparison with the binary32 reference rounds them and says so.
    """
    spec = PROFILES[profile]
    verify_measurement(measurement, dataset, profile, pins)
    sdk = measurement["sdk"]
    runtime = sdk["runtime"]
    rows = decode_matrix(sdk["heldout"])
    evaluate = dataset["evaluate"]
    return {
        "id": ROUTE, "mode": "in-n4a", "role": "third_party",
        "runtime": {
            "R": runtime["R"], "prospectr": runtime["external_package"]["version"],
            "sdk": "nirs4all-r", "sdk_version": runtime["sdk_version"], "engine": "nirs4all-r-sdk",
            "entrypoint": ENTRYPOINT, "graph_kind": GRAPH_KIND, "sdk_git_commit": pins.sdk_commit,
            "sdk_source_dirty": False, "sdk_tarball_sha256": sdk_tarball_sha256,
            "sdk_rdb_sha256": runtime["sdk_rdb_sha256"], "sdk_rdx_sha256": runtime["sdk_rdx_sha256"],
            "external_package": runtime["external_package"], "n4m_r_version": runtime["n4m_r_version"],
            "n4m_r_so_sha256": runtime["n4m_r_so_sha256"], "library_revision": runtime["library_revision"],
            "native_library_sha256": runtime["native_library_sha256"],
            "traced_calls": {"fit": sdk["fit_calls"], "predict": sdk["predict_calls"]},
            "owner_proof": owner_proof,
            "timing_scope": "none: one correctness run of the R SDK entry point; no timing is claimed",
        },
        "recipe": {
            "language": "R", "engine": "nirs4all-r-sdk", "compute_dtype": "float64", "graph_kind": GRAPH_KIND,
            "r_native_recipe": sdk["recipe_text"],
            "pipeline": [
                {"operator": spec["symbol"], "params": {}, "id": "transform"},
                {"id": "observer", "operator": "qualification_capture_transformed_rows"},
            ],
        },
        "outputs": [{
            "name": "spectra", "sample_ids": evaluate["sample_ids"], "axis": evaluate["axis"],
            "axis_unit": evaluate["axis_unit"], "axis_provenance": "dataset.json axis kept by the R SDK column labels",
            "dtype": "float64", "shape": list(rows.shape), "raw_f64le_sha256": f64_digest(rows),
            "values": rows.tolist(),
        }],
        "metrics": {"stock_callable_equals_sdk": True, "n4m_role": spec["n4m"]},
    }


def scope_comparison(profile: str, run_rows, reference: dict, *, atol: float, label: str) -> dict:
    """Compare the held-out rows of the R SDK with the scope's binary32 reference rows.

    The reference is stored in binary32, so the binary64 rows are rounded to binary32 first, which is the storage
    precision of the compared operand. The unrounded difference is kept next to it. ``atol`` is the scope's own
    tolerance and is never widened.
    """
    left = np.asarray(run_rows, dtype=np.float64)
    right = np.asarray(reference["values"], dtype=np.float64)
    _require(left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right)),
             "The compared rows differ in shape or are not finite")
    rounded = float(np.max(np.abs(left.astype(np.float32).astype(np.float64) - right)))
    exact = float(np.max(np.abs(left - right)))
    _require(math.isfinite(atol) and atol >= 0, "The scope tolerance is invalid")
    return {
        "comparison": f"{PROFILES[profile]['symbol']} (R SDK) vs {label}", "atol": atol, "rtol": 0.0,
        "max_abs_error": rounded, "status": "pass" if rounded <= atol else "fail",
        "axis_equal": True, "sample_ids_equal": True, "shape_equal": True,
        "left_rounded_to_binary32": True, "max_abs_error_binary64": exact,
    }


def verify_third_party_archive(observed: dict, reference: dict, pins: Pins = PINS) -> None:
    """Check a Core-verified Methods ``third_party`` record of an R SDK run against the scope's reference record.

    The graph is the R-native SDK graph, never the Python one: same node identities and structure, another
    language, engine and graph kind. The profile's symbol, the package version and the owner link are recorded.
    """
    run, recipe, runtime = observed["run"], observed["recipe"], observed["run"]["runtime"]
    _require(observed["wire"] == "nirs4all-methods.pipeline-qualification" and run["role"] == "third_party"
             and run["method"] in BY_METHOD, "The record is not a Methods third-party run of an external-transform method")
    spec = PROFILES[BY_METHOD[run["method"]]]
    _require(recipe["language"] == "R" and recipe["engine"] == "nirs4all-r-sdk" and recipe["graph_kind"] == GRAPH_KIND
             and runtime["graph_kind"] == GRAPH_KIND and runtime["entrypoint"] == ENTRYPOINT
             and runtime["sdk"] == "nirs4all-r" and runtime["engine"] == "nirs4all-r-sdk",
             "The run is not an R-native SDK graph")
    structure = ("id", "kind", "inputs")
    shape = [{key: node[key] for key in structure if key in node} for node in recipe["pipeline"]]
    expected = [{key: node[key] for key in structure if key in node} for node in reference["recipe"]["pipeline"]]
    _require(shape == expected, "The R graph does not have the structure of the scope's graph")
    (step,) = (node for node in recipe["pipeline"] if node["id"] == "transform")
    _require(step["operator"] == spec["symbol"] and step.get("params") == {}, "The transform is not the profile's callable")
    _require(runtime["sdk_git_commit"] == pins.sdk_commit and runtime["sdk_source_dirty"] is False
             and runtime["library_revision"] == pins.methods_revision
             and runtime["native_library_sha256"] == pins.library_sha256 and runtime["R"] == pins.r_version
             and runtime["prospectr"] == runtime["external_package"]["version"] == pins.package_version
             and runtime["external_package"]["package"] == spec["package"]
             and runtime["traced_calls"] == {"fit": 1, "predict": 1} and runtime["owner_proof"]["wire"] == WIRE,
             "The runtime record is not the pinned one")


def library_row(observed: dict, difference: float, tolerance: float, passed: bool, note: str | None) -> dict:
    """The comparison row published for an R SDK third-party run."""
    runtime = observed["run"]["runtime"]
    symbol = next(node["operator"] for node in observed["recipe"]["pipeline"] if node["id"] == "transform")
    return {
        "name": runtime["external_package"]["package"], "symbol": symbol, "version": runtime["prospectr"],
        "language": "R", "status": "measured",
        "referenceDelta": {"metric": "Max absolute spectral difference", "value": difference, "tolerance": tolerance},
        "referenceCheck": "pass" if passed else "informational" if note else "fail", "externalWarning": bool(note),
        "note": note or ("Compared against the external reference after the R SDK's binary64 rows are rounded to the "
                         "binary32 storage of the reference. The stock callable ran in the R-native SDK graph on the "
                         "same rows."),
    }


def snv_adoption_blockers(scopes: list[dict], *, attested: bool = False) -> list[dict]:
    """Why stock R SNV may not yet replace the selected SNV reference, as a list of concrete blockers.

    Adoption in both execution modes needs a Methods scope that is centre + scale at ddof 1, has no exactly constant
    row in either block, and was run by the R SDK entry point on those exact rows; and the same-call identity of the
    stock callable inside the SDK must be attested. Each ``scopes`` item is ``{"id", "params", "dataset", "measured"}``.
    An empty list is the only state in which adoption may be proposed.
    """
    blockers = []
    eligible = [scope["id"] for scope in scopes
                if tuple(scope["params"].get(key) for key in ("with_mean", "with_std", "ddof")) == PROSPECTR_SNV_OPTIONS]
    matched = [scope["id"] for scope in scopes if scope["id"] in eligible
               and scope_refusal("prospectr.standardNormalVariate", scope["params"], scope["dataset"]) is None]
    if not eligible:
        blockers.append({"code": "no_ddof1_scope", "detail": "no SNV scope is centre + scale at ddof 1"})
    elif not matched:
        blockers.append({"code": "constant_rows_in_every_ddof1_scope",
                         "detail": f"every ddof 1 scope ({len(eligible)}) holds an exactly constant row, where the stock "
                                   "callable is undefined; no scope has rows it can stand for"})
    unmeasured = [scope_id for scope_id in matched
                  if not next(scope["measured"] for scope in scopes if scope["id"] == scope_id)]
    if unmeasured:
        blockers.append({"code": "matched_scope_not_run_by_r_sdk", "detail": f"not run by the R SDK: {unmeasured}"})
    if not attested:
        blockers.append({"code": "r_sdk_call_not_attested",
                         "detail": "no attestation records the stock callable's own call inside the R SDK run"})
    return blockers
