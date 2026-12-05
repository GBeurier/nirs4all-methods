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
KM_ROUTE = "r-mdatools-sdk"
KM_FAMILY = "kubelka_munk"
# What reaches the stock Kubelka-Munk forward. ``epsilon-clip`` runs the named Methods adapter ``epsilon_clip`` first:
# the n4m role's own clamp of the reflectance fraction to [epsilon, 1 - epsilon], the physical-domain precondition of
# the observed formula, which mdatools::prep.ref2km has no form for. ``raw-default`` is the stock callable on the
# unclipped fraction, kept as a separate external behaviour variant. The inverse has one protocol.
PROTOCOL_CLIP, PROTOCOL_RAW, PROTOCOL_STOCK = "epsilon-clip", "raw-default", "stock-default"
ADAPTER, ADAPTER_OPERATOR = "epsilon_clip", "reflectance_epsilon_clip"
RAW_ROUTE_SUFFIX = "-raw-default"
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
        "fitted_reference": False, "family": "prospectr", "library": "prospectr", "route": ROUTE,
    },
    "prospectr.msc": {
        "method": "preprocessing.scatter.msc", "package": "prospectr", "callable": "msc",
        "symbol": "prospectr::msc", "formals": ["X", "ref_spectrum"], "n4m": "nirs4all_msc()",
        "fitted_reference": True, "family": "prospectr", "library": "prospectr", "route": ROUTE,
    },
    # The Kubelka-Munk profiles take the Methods scope options. The forward has no form for ``epsilon``: it is a clamp
    # of the n4m role and of the NumPy reference, so a scope where it changes a value is a different external path.
    "mdatools.prep.ref2km": {
        "method": "preprocessing.signal_conversion.kubelka_munk", "package": "mdatools", "callable": "prep.ref2km",
        "symbol": "mdatools::prep.ref2km", "formals": ["data"], "n4m": "n4m::n4m_kubelka_munk",
        "fitted_reference": False, "family": KM_FAMILY, "library": "mdatools", "route": KM_ROUTE,
        "options": ("is_percent", "epsilon"),
    },
    "mdatools.prep.ref2km.uniroot_inverse": {
        "method": "preprocessing.signal_conversion.from_kubelka_munk", "package": "mdatools", "callable": "prep.ref2km",
        "symbol": "stats::uniroot over mdatools::prep.ref2km", "formals": ["data"], "n4m": "n4m::n4m_from_kubelka_munk",
        "fitted_reference": False, "family": KM_FAMILY, "library": "stats", "route": KM_ROUTE,
        "options": ("is_percent",),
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
# The Kubelka-Munk profiles shipped with the R SDK commit 7926d8e; ``stats`` is versioned with R.
KM_PINS = Pins(sdk_commit="7926d8e8997f858db4fbbc4fae8e29d3a43dc5d0", package_version="0.15.0")


def pins_for(profile: str) -> Pins:
    """The pinned runtime of a profile: its SDK commit and package version."""
    return KM_PINS if PROFILES[profile]["family"] == KM_FAMILY else PINS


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


def km_unit(params: dict) -> str:
    """The reflectance unit the R profile declares for the Methods option ``is_percent``."""
    return "percent" if params["is_percent"] else "fraction"


def km_option_refusal(profile: str, params: dict) -> str | None:
    """Why the declared options are not the ones the Kubelka-Munk profile runs, or None."""
    spec = PROFILES[profile]
    if not isinstance(params, dict) or set(params) != set(spec["options"]):
        return f"{spec['symbol']} runs the options {list(spec['options'])}; the scope declares {sorted(params or {})}"
    if not isinstance(params["is_percent"], bool):
        return "is_percent is not a boolean"
    epsilon = params.get("epsilon", 0.0)
    if isinstance(epsilon, bool) or not isinstance(epsilon, int | float) or not 0 <= epsilon < 0.5:
        return "epsilon is not a number in [0, 0.5)"
    return None


def km_domain_refusal(profile: str, params: dict, dataset: dict) -> str | None:
    """The reason the R SDK refuses the rows before calling the callable, or None: the domain is never clamped."""
    forward = profile == "mdatools.prep.ref2km"
    scale = 100.0 if params["is_percent"] else 1.0
    for block in ("fit", "evaluate"):
        x = np.asarray(dataset[block]["x"], dtype=float)
        bad = ~np.isfinite(x) | (x <= 0) | (x > scale) | (x / scale <= 0) if forward else ~np.isfinite(x) | (x < 0)
        if bad.any():
            where = f"reflectance in (0, {scale:g}]" if forward else "finite non-negative Kubelka-Munk values"
            return f"{block} holds {int(bad.sum())} values outside the domain of {PROFILES[profile]['symbol']} ({where})"
    return None


def km_clamp(params: dict, dataset: dict) -> dict:
    """Where the declared epsilon changes a reflectance: the n4m role and the NumPy reference clamp it to
    ``[epsilon, 1 - epsilon]``; ``mdatools::prep.ref2km`` has no such clamp."""
    scale, epsilon = (100.0 if params["is_percent"] else 1.0), float(params["epsilon"])
    blocks = {}
    for block in ("fit", "evaluate"):
        reflectance = np.asarray(dataset[block]["x"], dtype=float) / scale
        blocks[block] = {"below": int(np.sum(reflectance < epsilon)), "above": int(np.sum(reflectance > 1 - epsilon)),
                         "elements": int(reflectance.size)}
    return {"epsilon": epsilon, "blocks": blocks, "clamped": sum(b["below"] + b["above"] for b in blocks.values())}


def km_clamp_mask(params: dict, rows) -> np.ndarray:
    """The elements of a reflectance-unit matrix that the declared epsilon clamps."""
    reflectance = np.asarray(rows, dtype=float) / (100.0 if params["is_percent"] else 1.0)
    return (reflectance < float(params["epsilon"])) | (reflectance > 1 - float(params["epsilon"]))


def km_n4m_step(profile: str, params: dict) -> str:
    """The n4m role call a driver records, written as the driver writes it."""
    flag = "TRUE" if params["is_percent"] else "FALSE"
    if profile == "mdatools.prep.ref2km":
        return f"n4m::n4m_kubelka_munk(is_percent = {flag}, epsilon = {float(params['epsilon']):.17g})"
    return f"n4m::n4m_from_kubelka_munk(is_percent = {flag})"


def km_protocols(profile: str) -> tuple[str, ...]:
    """The protocols a profile can be measured under."""
    return (PROTOCOL_CLIP, PROTOCOL_RAW) if profile == "mdatools.prep.ref2km" else (PROTOCOL_STOCK,)


def km_protocol(profile: str, measurement: dict) -> str:
    """The protocol of a measurement; a record without one is the stock default of its profile."""
    found = measurement.get("protocol", km_protocols(profile)[-1])
    _require(found in km_protocols(profile), f"{found!r} is not a protocol of {profile}")
    return found


def km_route(profile: str, protocol: str) -> str:
    """The run id (and archive name) of a protocol: the raw-default variant never takes the adapted route."""
    route = PROFILES[profile]["route"]
    return route + RAW_ROUTE_SUFFIX if profile == "mdatools.prep.ref2km" and protocol == PROTOCOL_RAW else route


def km_step_unit(profile: str, params: dict, protocol: str) -> str:
    """The reflectance unit the SDK step runs: the adapter hands it a fraction, so its step is a fraction step."""
    return "fraction" if protocol == PROTOCOL_CLIP and profile == "mdatools.prep.ref2km" else km_unit(params)


def km_adapt(params: dict, rows) -> tuple[np.ndarray, np.ndarray, int, int]:
    """The named adapter, recomputed: the reflectance fraction clipped to ``[epsilon, 1 - epsilon]``, the clip mask and
    the counts below and above. Division and comparison are IEEE binary64, so it is bit for bit the R function."""
    scale, epsilon = (100.0 if params["is_percent"] else 1.0), float(params["epsilon"])
    reflectance = np.asarray(rows, dtype=float) / scale
    below, above = reflectance < epsilon, reflectance > 1 - epsilon
    clipped = np.where(below, epsilon, np.where(above, 1 - epsilon, reflectance))
    return clipped, below | above, int(below.sum()), int(above.sum())


def mask_digest(mask) -> str:
    """SHA-256 of a boolean mask as row-major bytes 0 and 1."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(mask, dtype=np.uint8)).tobytes()).hexdigest()


def adapter_record(params: dict, dataset: dict, *, function_sha256: str, file_sha256: str) -> dict:
    """What the adapter must have recorded on this dataset: its parameters, counts, mask and output digests."""
    epsilon = float(params["epsilon"])
    record = {"name": ADAPTER, "file_sha256": file_sha256, "function_sha256": function_sha256,
              "scale": 100.0 if params["is_percent"] else 1.0, "epsilon": epsilon, "lower": epsilon, "upper": 1 - epsilon}
    for part, block in (("calibration", "fit"), ("heldout", "evaluate")):
        clipped, mask, below, above = km_adapt(params, dataset[block]["x"])
        record[part] = {"elements": int(mask.size), "below": below, "above": above, "mask_sha256": mask_digest(mask),
                        "input_f64le_sha256": f64_digest(clipped)}
    return record


def scope_difference(profile: str, params: dict, dataset: dict) -> dict | None:
    """A declared setting the stock callable has no form for, that changes this scope's compared (held-out) rows; else None.

    The stock path still runs and is sealed, but as a deliberately different external path: its comparison is a
    documented difference with the declared setting named, never a match and never a refusal. A clamp that only
    touches calibration rows leaves the compared rows equal, so it is no difference of the comparison.
    """
    if profile != "mdatools.prep.ref2km" or km_option_refusal(profile, params):
        return None
    clamp = km_clamp(params, dataset)
    if not clamp["blocks"]["evaluate"]["below"] + clamp["blocks"]["evaluate"]["above"]:
        return None
    epsilon = clamp["epsilon"]
    where = ", ".join(f"{name} {block['below'] + block['above']}" for name, block in clamp["blocks"].items())
    total = sum(block["elements"] for block in clamp["blocks"].values())
    return {"kind": "epsilon_clamp", "clamp": clamp, "reason": (
        f"the declared epsilon {epsilon:g} clamps the reflectance to [{epsilon:g}, {1 - epsilon:g}] on "
        f"{clamp['clamped']} of {total} elements ({where}); mdatools::prep.ref2km has no clamp, so its rows differ "
        "from the reference there by definition")}


def heldout_disjoint(dataset: dict) -> dict:
    """Whether the held-out rows are other rows than the calibration rows: no shared sample id, no shared binary32 row."""
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    shared_ids = sorted(set(fit["sample_ids"]) & set(evaluate["sample_ids"]))
    calibration = {row.tobytes() for row in np.asarray(fit["x"], dtype=np.float32)}
    shared_rows = sum(row.tobytes() in calibration for row in np.asarray(evaluate["x"], dtype=np.float32))
    return {"shared_ids": shared_ids, "shared_rows": int(shared_rows), "disjoint": not shared_ids and not shared_rows}


def scope_refusal(profile: str, params: dict, dataset: dict) -> dict | None:
    """``{"kind", "reason"}`` when the stock callable cannot stand for this scope, else None.

    ``kind`` is ``option`` when the callable has no form for the options (a property of its signature, with no row
    needed) and ``domain`` when the rows make it undefined or refused (an exactly constant row, 0 / 0 or a zero slope;
    reflectance outside the Kubelka-Munk domain). The decision is a function of the scope's own options and rows, so
    a scope cannot be claimed by changing a label.
    """
    if profile not in PROFILES:
        raise ValueError(f"Unknown external profile {profile!r}")
    if PROFILES[profile]["family"] == KM_FAMILY:
        if reason := km_option_refusal(profile, params):
            return {"kind": "option", "reason": reason}
        if reason := km_domain_refusal(profile, params, dataset):
            return {"kind": "domain", "reason": reason}
        return None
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


def _verify_km_owner_record(record: dict, profile: str, pins: Pins) -> dict:
    """The owner record of a Kubelka-Munk profile: the stock callables, traced, the SDK equal to the direct process.

    The forward is one whole-matrix call per matrix (and per-value calls in the Methods reference script); the inverse
    is one ``stats::uniroot`` solve per value in both. The declared epsilon clamp must account for exactly the n4m
    elements that leave the predeclared rule; nothing else may.
    """
    spec = PROFILES[profile]
    run, result, recipe = record["run"], record["result"], record["recipe"]
    _require(spec["method"] == f"preprocessing.signal_conversion.{run['method']}", "The record names another method")
    runtime, direct = run["runtime"], run["direct_runtime"]
    package, observed, params = runtime["external_package"], result["observations"], recipe["methods_params"]
    _require(runtime["sdk"] == "nirs4all-r" and runtime["sdk_git_commit"] == pins.sdk_commit
             and str(runtime["sdk_source_dirty"]) in {"0", "False", "false"}, "The R SDK is not the pinned clean commit")
    _require(runtime["library_revision"] == pins.methods_revision
             and runtime["native_library_sha256"] == pins.library_sha256, "The Methods library is not the pinned one")
    _require(package["package"] == "mdatools" and package["version"] == pins.package_version
             and direct["mdatools"] == package and direct["R"] == runtime["R"] == pins.r_version
             and direct["stats"] == runtime["stats"] == pins.r_version,
             "The package, its version, R or stats differ between the direct process and the SDK process")
    _require(km_option_refusal(profile, params) is None and recipe["sdk"] == "nirs4all-r"
             and recipe["entrypoint"].startswith("nirs4all_r_pipeline_from_recipe"),
             "The recipe does not name the public R SDK entry point with the Methods options")
    unit = km_unit(params)
    step, model = json.loads(recipe["r_native_recipe"])["pipeline"]
    _require(step == {"class": f"r.{profile}", "params": {"reflectance_unit": unit}} and "model" in model,
             "The R-native recipe is not the profile with the declared unit")
    _require(observed["stock_callable"] == spec["symbol"] and observed["profile"] == profile
             and observed["params"] == {"reflectance_unit": unit} and observed["direct_process_loaded_nirs4all"] is False
             and observed["row_ids_and_axis_preserved"] is True and observed["preprocess_equals_predict_input"] in {True, None},
             "The direct process or the row identities are not as required")
    state = observed["fitted_state"]
    _require(state["profile"] == profile and state["package"] == "mdatools" and state["callable"] == "prep.ref2km"
             and state["package_version"] == pins.package_version and state["params"] == {"reflectance_unit": unit},
             "The fitted state is not the profile's")
    forward = profile == "mdatools.prep.ref2km"
    if not forward:
        _require(state["solver"] == "stats::uniroot"
                 and state["package_versions"] == {"mdatools": pins.package_version, "stats": pins.r_version},
                 "The composite inverse does not record both stock packages")
    refused = observed["predict_refusal"]
    outputs = {output["partition"]: output for output in result["outputs"]}
    _require(set(outputs) == ({"calibration", "heldout"} if refused is None else {"calibration"}),
             "The archived partitions do not match the predict outcome")
    for output in outputs.values():
        values = np.asarray(output["values"], dtype=float)
        _require(output["dtype"] == "float64" and list(values.shape) == output["shape"]
                 and f64_digest(values) == output["raw_f64le_sha256"] and np.all(np.isfinite(values)),
                 "An archived output differs from its digest or is not finite")
    elements = {part: int(np.prod(output["shape"])) for part, output in outputs.items()}
    reference = observed["direct_reference_calls"]
    one = {"prep.ref2km": 1, "uniroot": 0}
    none = {"prep.ref2km": 0, "uniroot": 0}
    if forward:
        _require(observed["fit_calls"] == one and observed["predict_calls"] == (one if refused is None else none)
                 and reference["calibration"] == {"prep.ref2km": elements["calibration"], "uniroot": 0},
                 "The traced calls are not one whole-matrix call per matrix, or the Methods script's per-value calls")
    else:
        _require(observed["fit_calls"] == reference["calibration"] and observed["fit_calls"]["uniroot"] == elements["calibration"]
                 and observed["predict_calls"] == (reference["heldout"] if refused is None else none)
                 and (refused is not None or observed["predict_calls"]["uniroot"] == elements["heldout"]),
                 "The traced calls are not one stock solve per value, equal to the Methods script")
    _require(observed["calibration_equals_methods_reference"] is True
             and (refused is not None or observed["heldout_equals_methods_reference"] is True)
             and (not forward or (observed["calibration_equals_documented_call"] is True
                                  and (refused is not None or observed["heldout_equals_documented_call"] is True))),
             "The SDK rows do not equal the stock callable's rows exactly")
    n4m = observed["n4m_cpp"]
    _require(n4m["atol"] == N4M_ATOL and n4m["rtol"] == N4M_RTOL and n4m["step"] == km_n4m_step(profile, params),
             "The n4m comparison is not the predeclared rule or role")
    own = km_clamp(params, record["dataset"]) if forward else None
    for part, block in (("calibration", "fit"), ("heldout", "evaluate")):
        comparison = n4m.get(part)
        if not comparison:
            continue
        clamped = own["blocks"][block]["below"] + own["blocks"][block]["above"] if forward else 0
        _require(isinstance(comparison["within_tolerance"], bool) and math.isfinite(comparison["max_abs"]),
                 f"The n4m {part} comparison is malformed")
        _require(comparison["outside_tolerance"] == clamped and comparison["within_tolerance"] == (clamped == 0),
                 f"The n4m {part} differences are not exactly the epsilon clamp of the declared options")
        if forward:
            recorded = n4m["clamp"][part]
            _require((recorded["below"], recorded["above"], recorded["elements"]) == (
                own["blocks"][block]["below"], own["blocks"][block]["above"], own["blocks"][block]["elements"]),
                f"The recorded {part} clamp is not the one the dataset gives")
    disjoint = heldout_disjoint(record["dataset"])
    _require(disjoint["disjoint"], "The held-out rows are not disjoint from the calibration rows")
    return {
        "archive_sha256": record["sha256"], "method": profile, "profile": profile, "scenario": run["scenario"],
        "dataset_sha256": record["datasetSha256"], "source": record["dataset"]["source"],
        "shape": {part: output["shape"] for part, output in outputs.items()},
        "fit_calls": observed["fit_calls"], "predict_calls": observed["predict_calls"], "predict_refusal": refused,
        "n4m_max_abs": {part: n4m[part]["max_abs"] for part in outputs if n4m.get(part)},
        "n4m_within_rule": {part: n4m[part]["within_tolerance"] for part in outputs if n4m.get(part)},
        "epsilon_clamped_elements": own["clamped"] if own else None, "heldout_disjoint": disjoint,
        "documented_difference": bool(own and own["clamped"]),
    }


def verify_owner_record(record: dict, pins: Pins | None = None) -> dict:
    """Check one owner archive (read under ``WIRE``) and summarise what it proves.

    The record must show the stock callable and the SDK agreeing exactly, the SDK routed through its public entry
    point with the traced call counts of the callable, and the equivalent n4m role compared under the predeclared
    rule. A result the rule does not accept is reported as a difference, never as a match.
    """
    _require(record.get("wire") == WIRE, "The record is not an external-transform qualification record")
    run, result, recipe = record["run"], record["result"], record["recipe"]
    profile = run.get("profile", run["method"])
    _require(profile in PROFILES and run["mode"] == "in-n4a" and run["role"] == OWNER_ROLE,
             "The record is not an SDK external-reference run of a known profile")
    spec = PROFILES[profile]
    pins = pins or pins_for(profile)
    if spec["family"] == KM_FAMILY:
        return _verify_km_owner_record(record, profile, pins)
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


def _verify_km_measurement(measurement: dict, dataset: dict, profile: str, pins: Pins) -> dict:
    """One rerun of a Kubelka-Munk profile on a scope's exact dataset: direct process against the SDK entry point.

    The stock functions are the same function bodies in both processes, called the traced number of times, and the
    SDK rows equal the direct rows bit for bit. The n4m role agrees under the predeclared rule everywhere the declared
    epsilon does not clamp, and only there.
    """
    direct, sdk, params = measurement["direct"], measurement["sdk"], measurement["params"]
    forward = profile == "mdatools.prep.ref2km"
    protocol = km_protocol(profile, measurement)
    clip = protocol == PROTOCOL_CLIP
    _require(direct["mode"] == "direct" and sdk["mode"] == "sdk" and direct["profile"] == sdk["profile"] == profile
             and direct["params"] == sdk["params"] == params and km_option_refusal(profile, params) is None,
             "The measurement does not hold one direct and one SDK run of the profile with the scope's options")
    _require(direct.get("protocol", protocol) == sdk.get("protocol", protocol) == protocol,
             "The two runs did not run the declared protocol")
    _require(direct["nirs4all_loaded"] is False, "The stock callable ran in a process that loaded the SDK")
    _require(direct["dataset_sha256"] == sdk["dataset_sha256"] == measurement["dataset_file_sha256"],
             "The direct and SDK runs did not read the same dataset file")
    package = sdk["runtime"]["external_package"]
    _require(package == direct["runtime"]["mdatools"] and package["package"] == "mdatools"
             and package["version"] == pins.package_version
             and sdk["runtime"]["R"] == direct["runtime"]["R"] == sdk["runtime"]["stats"] == direct["runtime"]["stats"]
             == pins.r_version, "The package, its version, R or stats differ between the two processes")
    _require(sdk["runtime"]["library_revision"] == pins.methods_revision
             and sdk["runtime"]["native_library_sha256"] == pins.library_sha256, "The Methods library is not the pinned one")
    _require(direct["callable_sha256"] == sdk["callable_sha256"] and set(sdk["callable_sha256"]) == {"prep.ref2km", "uniroot"},
             "The stock function bodies differ between the direct process and the SDK process")
    unit = km_step_unit(profile, params, protocol)
    step, model = json.loads(sdk["recipe_text"])["pipeline"]
    _require(sdk["rebuilt_profile"] == profile and sdk["rebuilt_params"] == {"reflectance_unit": unit}
             and step == {"class": f"r.{profile}", "params": {"reflectance_unit": unit}} and "model" in model,
             "The SDK did not run the profile through its exported R-native recipe with the declared unit")
    _require(not refusal_reasons(measurement), "The measurement recorded a refusal")
    _require(sdk["preprocess_equals_predict_input"] is True and sdk["calibration_labels_preserved"] is True
             and sdk["heldout_labels_preserved"] is True, "The preprocess equality or row labels are not as required")
    state = sdk["fitted_state"]
    _require(state["profile"] == profile and state["package"] == "mdatools" and state["callable"] == "prep.ref2km"
             and state["package_version"] == pins.package_version and state["params"] == {"reflectance_unit": unit}
             and state["n_features"] == len(dataset["fit"]["axis"])
             and (forward or (state["solver"] == "stats::uniroot" and state["package_versions"]
                              == {"mdatools": pins.package_version, "stats": pins.r_version})),
             "The fitted state is not the profile's")
    disjoint = heldout_disjoint(dataset)
    _require(disjoint["disjoint"], "The held-out rows are not disjoint from the calibration rows")
    adapter = direct.get("adapter")
    if clip:
        _require(adapter is not None and adapter == sdk.get("adapter") and adapter.get("name") == ADAPTER
                 and direct["callable_sha256"] == sdk["callable_sha256"],
                 "The adapter differs between the direct process and the SDK process")
        _require(adapter == adapter_record(params, dataset, function_sha256=adapter["function_sha256"],
                                           file_sha256=adapter["file_sha256"]),
                 "The adapter's options, clip counts, masks or output rows are not the dataset's own")
    else:
        _require(adapter is None and sdk.get("adapter") is None, "A protocol without the adapter recorded one")
    summary = {"profile": profile, "protocol": protocol, "dataset_sha256": measurement["dataset_file_sha256"],
               "fit_calls": sdk["fit_calls"], "predict_calls": sdk["predict_calls"], "heldout_disjoint": disjoint}
    own = km_clamp(params, dataset) if forward else None
    errors, relative = [], []
    for part, block, partition in (("calibration", "fit", "fit_calls"), ("heldout", "evaluate", "predict_calls")):
        left, right = _matrix(measurement, "direct", part), _matrix(measurement, "sdk", part)
        rows = dataset[block]
        elements = len(rows["sample_ids"]) * len(rows["axis"])
        _require(np.array_equal(left, right) and np.all(np.isfinite(left)), f"The SDK {part} rows are not the stock callable's rows")
        _require(left.shape == (len(rows["sample_ids"]), len(rows["axis"])), f"The {part} shape differs from the dataset")
        if forward:
            script = decode_matrix(direct["methods_script"][part])
            _require(np.array_equal(script, left) and direct["methods_script"][part]["calls"] == {"prep.ref2km": elements, "uniroot": 0},
                     f"The documented whole-matrix call and the Methods per-value script differ on the {part} rows")
            expected = {"prep.ref2km": 1, "uniroot": 0}
        else:
            expected = direct[part]["calls"]
            _require(expected["uniroot"] == elements and expected["prep.ref2km"] >= 2 * elements,
                     f"The stock solver did not run once per value on the {part} rows")
        _require(direct[part]["calls"] == sdk[partition] == expected,
                 f"The traced calls on the {part} rows are not the stock callables' calls")
        n4m = sdk["n4m"]
        _require(n4m["step"] == km_n4m_step(profile, params) and "refusal" not in n4m[part],
                 f"The n4m role did not run on the {part} rows")
        other = decode_matrix(n4m[part])
        inside = np.abs(left - other) <= N4M_ATOL + N4M_RTOL * np.abs(other)
        mask = km_clamp_mask(params, rows["x"]) if forward else np.zeros(left.shape, dtype=bool)
        if clip:
            # The n4m role gets the raw rows and the epsilon option; the stock callable gets the adapter's clip of them.
            _require(bool(np.all(inside)),
                     f"The n4m role leaves the predeclared rule on the {part} rows although the adapter applies its clamp")
        else:
            _require(np.array_equal(~inside, mask),
                     f"The n4m role leaves the predeclared rule on the {part} rows elsewhere than at the epsilon clamp")
        errors.append(np.abs(left - other).ravel())
        relative.append((np.abs(left - other) / np.abs(other)).ravel())
        summary[f"n4m_max_abs_{part}"] = float(np.max(np.abs(left - other)))
        summary[f"clamped_{part}"] = int(mask.sum())
        summary[f"n4m_outside_rule_{part}"] = int((~inside).sum())
    if own:
        _require(summary["clamped_calibration"] + summary["clamped_heldout"] == own["clamped"], "The clamp count is not the dataset's")
    error, relative_error = np.concatenate(errors), np.concatenate(relative)
    summary |= {"n4m_p95_abs": float(np.percentile(error, 95)), "n4m_max_abs": float(error.max()),
                "n4m_p95_rel": float(np.percentile(relative_error, 95)), "n4m_max_rel": float(relative_error.max()),
                "n4m_elements": int(error.size)}
    return summary


def verify_measurement(measurement: dict, dataset: dict, profile: str, pins: Pins | None = None) -> dict:
    """Check one rerun of the R SDK entry point on a scope's exact dataset; return what it proves.

    The SDK rows must equal the stock callable's rows bit for bit, each routed once through the callable, with row
    identities kept, a fitted reference equal to the calibration column means (MSC), and the n4m role inside the
    predeclared rule. Anything else raises: a measurement that disagrees is not a comparison.
    """
    spec = PROFILES[profile]
    pins = pins or pins_for(profile)
    if spec["family"] == KM_FAMILY:
        return _verify_km_measurement(measurement, dataset, profile, pins)
    _require(heldout_disjoint(dataset)["disjoint"], "The held-out rows are not disjoint from the calibration rows")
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


def _step_params(profile: str, methods_params: dict, protocol: str | None = None) -> dict:
    """The parameters of the profile's recipe step: none for prospectr, the unit the stock call runs for Kubelka-Munk."""
    if PROFILES[profile]["family"] != KM_FAMILY:
        return {}
    return {"reflectance_unit": km_step_unit(profile, methods_params, protocol or km_protocols(profile)[-1])}


def verify_variant_pair(adapted: dict, raw: dict, dataset: dict, profile: str) -> dict:
    """The adapted and the raw-default measurement of one scope: the same dataset and options, and stock rows that differ
    at exactly the elements the adapter clips, bit for bit, and nowhere else. Both are verified on their own first."""
    _require(profile == "mdatools.prep.ref2km" and km_protocol(profile, adapted) == PROTOCOL_CLIP
             and km_protocol(profile, raw) == PROTOCOL_RAW, "A variant pair is an adapted and a raw-default forward run")
    _require(adapted["params"] == raw["params"] and adapted["dataset_file_sha256"] == raw["dataset_file_sha256"],
             "The two protocols did not run the same dataset and options")
    verify_measurement(adapted, dataset, profile)
    verify_measurement(raw, dataset, profile)
    differing = {}
    for part, block in (("calibration", "fit"), ("heldout", "evaluate")):
        left, right = _matrix(adapted, "direct", part), _matrix(raw, "direct", part)
        mask = km_clamp_mask(adapted["params"], dataset[block]["x"])
        _require(np.array_equal(left != right, mask),
                 f"The two protocols' {part} rows do not differ at exactly the elements the adapter clips")
        differing[part] = int(mask.sum())
    return {"differing_elements": differing, "equal_elsewhere": True}


def _expected_calls(profile: str, dataset: dict, traced: dict) -> bool:
    """Whether the traced stock calls are the profile's: one call per fit and predict, one whole-matrix call for the
    Kubelka-Munk forward, one ``stats::uniroot`` solve per value for its inverse."""
    if PROFILES[profile]["family"] != KM_FAMILY:
        return traced == {"fit": 1, "predict": 1}
    if profile == "mdatools.prep.ref2km":
        return traced == {"fit": {"prep.ref2km": 1, "uniroot": 0}, "predict": {"prep.ref2km": 1, "uniroot": 0}}
    solves = {key: len(dataset[block]["sample_ids"]) * len(dataset[block]["axis"])
              for key, block in (("fit", "fit"), ("predict", "evaluate"))}
    return all(set(traced[key]) == {"prep.ref2km", "uniroot"} and traced[key]["uniroot"] == solves[key]
               and traced[key]["prep.ref2km"] >= 2 * solves[key] for key in solves)


def third_party_run(measurement: dict, dataset: dict, profile: str, *, owner_proof: dict, sdk_tarball_sha256: str,
                    pins: Pins | None = None) -> dict:
    """The Methods ``third_party`` run of one scope: its R-native recipe, runtime record and held-out rows.

    The outputs are the SDK's held-out rows exactly as it returned them (binary64). Nothing is rounded here; the
    comparison with the binary32 reference rounds them and says so.
    """
    spec = PROFILES[profile]
    pins = pins or pins_for(profile)
    verify_measurement(measurement, dataset, profile, pins)
    sdk = measurement["sdk"]
    runtime = sdk["runtime"]
    rows = decode_matrix(sdk["heldout"])
    evaluate = dataset["evaluate"]
    km = spec["family"] == KM_FAMILY
    methods_params = measurement["params"] if km else None
    protocol = km_protocol(profile, measurement) if km else None
    adapter = sdk.get("adapter") if km else None
    steps = [{"operator": spec["symbol"], "params": _step_params(profile, methods_params, protocol), "id": "transform"},
             {"id": "observer", "operator": "qualification_capture_transformed_rows"}]
    if adapter:
        # The named step runs before the external node and is recorded with what it did on this dataset.
        steps.insert(0, {"operator": ADAPTER_OPERATOR, "id": ADAPTER, "params": adapter})
    return {
        "id": km_route(profile, protocol) if km else spec["route"], "mode": "in-n4a", "role": "third_party",
        "runtime": {
            "R": runtime["R"], spec["package"]: runtime["external_package"]["version"],
            **({"stats": runtime["stats"], "callable_sha256": sdk["callable_sha256"]} if km else {}),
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
            **({"methods_params": methods_params, "protocol": protocol} if km else {}),
            "pipeline": steps,
        },
        "outputs": [{
            "name": "spectra", "sample_ids": evaluate["sample_ids"], "axis": evaluate["axis"],
            "axis_unit": evaluate["axis_unit"], "axis_provenance": "dataset.json axis kept by the R SDK column labels",
            "dtype": "float64", "shape": list(rows.shape), "raw_f64le_sha256": f64_digest(rows),
            "values": rows.tolist(),
        }],
        "metrics": {"stock_callable_equals_sdk": True,
                    "n4m_role": sdk["n4m"]["step"] if km else spec["n4m"]},
    }


def scope_comparison(profile: str, run_rows, reference: dict, *, atol: float, label: str,
                     note: str | None = None, protocol: str | None = None) -> dict:
    """Compare the held-out rows of the R SDK with the scope's binary32 reference rows.

    The reference is stored in binary32, so the binary64 rows are rounded to binary32 first, which is the storage
    precision of the compared operand. The unrounded difference is kept next to it, and the signed differences
    (rounded rows minus reference) with the number of elements beyond the tolerance. ``atol`` is the scope's own
    tolerance and is never widened. A difference carries its documentation (``note``) or none: ``library_row``
    publishes it as a documented external path only if the note is the scope's own declared-setting difference.
    """
    left = np.asarray(run_rows, dtype=np.float64)
    right = np.asarray(reference["values"], dtype=np.float64)
    _require(left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right)),
             "The compared rows differ in shape or are not finite")
    _require(math.isfinite(atol) and atol >= 0, "The scope tolerance is invalid")
    signed = left.astype(np.float32).astype(np.float64) - right
    rounded = float(np.max(np.abs(signed)))
    passed = rounded <= atol
    _require(not (passed and note), "A documentation was given for a comparison inside the scope tolerance")
    worst = np.unravel_index(int(np.argmax(np.abs(signed))), signed.shape)
    return {
        "comparison": f"{PROFILES[profile]['symbol']} (R SDK) vs {label}", "atol": atol, "rtol": 0.0,
        "max_abs_error": rounded, "status": "pass" if passed else "fail",
        "axis_equal": True, "sample_ids_equal": True, "shape_equal": True,
        "left_rounded_to_binary32": True, "max_abs_error_binary64": float(np.max(np.abs(left - right))),
        "signed_error": {"min": float(signed.min()), "max": float(signed.max()), "elements": int(signed.size),
                         "elements_beyond_atol": int(np.sum(np.abs(signed) > atol)),
                         "worst": {"row": int(worst[0]), "column": int(worst[1]), "signed": float(signed[worst])}},
        **({"external_note": note} if note else {}),
        **({"protocol": protocol} if protocol else {}),
    }


def verify_third_party_archive(observed: dict, reference: dict, pins: Pins | None = None, route: str | None = None) -> None:
    """Check a Core-verified Methods ``third_party`` record of an R SDK run against the scope's reference record.

    The graph is the R-native SDK graph, never the Python one: same node identities and structure, another
    language, engine and graph kind. The profile's symbol, the package version, the declared options and the owner
    link are recorded. ``route`` is the run id the case lists for the archive: it must be the route of the run's protocol,
    so a raw-default run can never be published as the adapted one.
    """
    run, recipe, runtime = observed["run"], observed["recipe"], observed["run"]["runtime"]
    _require(observed["wire"] == "nirs4all-methods.pipeline-qualification" and run["role"] == "third_party"
             and run["method"] in BY_METHOD, "The record is not a Methods third-party run of an external-transform method")
    profile = BY_METHOD[run["method"]]
    spec, pins = PROFILES[profile], pins or pins_for(profile)
    _require(recipe["language"] == "R" and recipe["engine"] == "nirs4all-r-sdk" and recipe["graph_kind"] == GRAPH_KIND
             and runtime["graph_kind"] == GRAPH_KIND and runtime["entrypoint"] == ENTRYPOINT
             and runtime["sdk"] == "nirs4all-r" and runtime["engine"] == "nirs4all-r-sdk",
             "The run is not an R-native SDK graph")
    km = spec["family"] == KM_FAMILY
    protocol = recipe.get("protocol") if km else None
    pipeline = recipe["pipeline"]
    _require(not km or protocol in km_protocols(profile), "The run does not name a protocol of its profile")
    _require(route is None or route == (km_route(profile, protocol) if km else spec["route"]),
             "The run id is not the route of its protocol")
    adapter = [node for node in pipeline if node["id"] == ADAPTER]
    _require(len(adapter) == (1 if protocol == PROTOCOL_CLIP else 0)
             and (not adapter or pipeline[0] is adapter[0]),
             "The adapter step is missing, repeated, or not before the external node (or present in a protocol without it)")
    structure = ("id", "kind", "inputs")
    shape = [{key: node[key] for key in structure if key in node} for node in pipeline if node["id"] != ADAPTER]
    expected = [{key: node[key] for key in structure if key in node} for node in reference["recipe"]["pipeline"]]
    _require(shape == expected, "The R graph does not have the structure of the scope's graph")
    (step,) = (node for node in pipeline if node["id"] == "transform")
    (own,) = (node for node in reference["recipe"]["pipeline"] if node["id"] == "transform")
    if km:
        _require(recipe.get("methods_params") == own["params"] and km_option_refusal(profile, own["params"]) is None
                 and runtime["stats"] == pins.r_version,
                 "The run does not carry the scope's declared options")
    if adapter:
        # The recorded clip is the one the archived dataset gives, recomputed here from the rows the archive carries.
        node = adapter[0]
        _require(node["operator"] == ADAPTER_OPERATOR and node["params"] == adapter_record(
            own["params"], observed["dataset"], function_sha256=node["params"].get("function_sha256"),
            file_sha256=node["params"].get("file_sha256")),
                 "The adapter step is not the exact clip of this dataset's rows")
    _require(step["operator"] == spec["symbol"] and step.get("params") == _step_params(
        profile, own["params"] if km else None, protocol),
             "The transform is not the profile's callable with the unit it ran")
    _require(runtime["sdk_git_commit"] == pins.sdk_commit and runtime["sdk_source_dirty"] is False
             and runtime["library_revision"] == pins.methods_revision
             and runtime["native_library_sha256"] == pins.library_sha256 and runtime["R"] == pins.r_version
             and runtime[spec["package"]] == runtime["external_package"]["version"] == pins.package_version
             and runtime["external_package"]["package"] == spec["package"]
             and runtime["owner_proof"]["wire"] == WIRE and _expected_calls(profile, observed["dataset"], runtime["traced_calls"]),
             "The runtime record is not the pinned one")
    _require(heldout_disjoint(observed["dataset"])["disjoint"], "The held-out rows are not disjoint from the calibration rows")


def _clip_note(observed: dict) -> str:
    """The sentence that states what the named epsilon adapter did on the rows of an adapted run."""
    record = next(node["params"] for node in observed["recipe"]["pipeline"] if node["id"] == ADAPTER)
    clipped = sum(record[part]["below"] + record[part]["above"] for part in ("calibration", "heldout"))
    total = sum(record[part]["elements"] for part in ("calibration", "heldout"))
    return (f" The named Methods step {ADAPTER} ran first: it divides by the declared scale and clips the reflectance "
            f"fraction to [{record['lower']:g}, {record['upper']:g}], the clamp of the n4m role, on {clipped} of "
            f"{total} elements (held-out {record['heldout']['below'] + record['heldout']['above']}); the stock "
            "callable then received that fraction unchanged.")


ADOPTED_ROUTE = "r-mdatools-reference"
ADOPTION_SCHEMA = "nirs4all-methods.reference-adoption.v1"
# What a promotion may change. The members below are the source archive's, byte for byte.
ADOPTION_UNCHANGED = ("dataset.json", "recipe.json", "result.json")


def derivation(source_archive: str, source_sha256: str) -> dict:
    """What a promoted archive records of the sealed third-party archive it was minted from."""
    return {"schema": ADOPTION_SCHEMA, "source_archive": source_archive, "source_archive_sha256": source_sha256,
            "source_route": KM_ROUTE, "source_role": "third_party", "operation": "role promotion",
            "unchanged_members": list(ADOPTION_UNCHANGED)}


def adopted_run(members: dict, source_archive: str, source_sha256: str) -> dict:
    """The ``reference`` run minted from the members of one sealed R SDK ``third_party`` archive.

    Only the role, the run id and the ``derived_from`` record differ from the source: the dataset, the R-native recipe
    and the held-out rows are the source's own, so the promoted archive is the very execution of the stock callable.
    """
    run = members["run.json"]
    _require(run["role"] == "third_party" and run["mode"] == "in-n4a" and run["method"] in BY_METHOD
             and members["recipe.json"]["language"] == "R" and "derived_from" not in run["runtime"],
             "Only a sealed R SDK third-party run of an external-transform method can be promoted")
    _require(members["recipe.json"].get("protocol") != PROTOCOL_RAW,
             "The raw stock default is an external behaviour variant and is never promoted")
    return {"id": ADOPTED_ROUTE, "mode": "in-n4a", "role": "reference",
            "runtime": {**run["runtime"], "derived_from": derivation(source_archive, source_sha256)},
            "recipe": members["recipe.json"], "outputs": members["result.json"]["outputs"],
            "metrics": members["result.json"]["metrics"]}


def is_adopted_reference(observed: dict) -> bool:
    """Whether a Core-verified record is a stock R SDK run promoted to the scope's reference."""
    run = observed.get("run") or {}
    derived = (run.get("runtime") or {}).get("derived_from")
    return (run.get("role") == "reference" and (observed.get("recipe") or {}).get("language") == "R"
            and isinstance(derived, dict) and derived.get("schema") == ADOPTION_SCHEMA)


def adopted_view(observed: dict) -> dict:
    """The record as the third-party run it was promoted from: the role and the derivation record removed."""
    runtime = {key: value for key, value in observed["run"]["runtime"].items() if key != "derived_from"}
    return {**observed, "run": {**observed["run"], "role": "third_party", "runtime": runtime}}


def verify_adopted_reference(observed: dict, control: dict, pins: Pins | None = None) -> dict:
    """Check a promoted reference against the scope's analytical control and return its derivation record.

    It must be a ``reference`` run of an R SDK execution that passes every check of the third-party run it was
    promoted from (the graph structure and options of the scope, the exact clip of the dataset, the pinned runtime),
    on the control's own dataset, held-out identities and axis.
    """
    _require(is_adopted_reference(observed) and observed["run"]["mode"] == "in-n4a"
             and observed["wire"] == "nirs4all-methods.pipeline-qualification", "The record is not a promoted stock reference")
    derived = observed["run"]["runtime"]["derived_from"]
    _require(derived == derivation(derived["source_archive"], derived["source_archive_sha256"]),
             "The derivation record is not the promotion of a sealed third-party archive")
    _require(control["run"]["role"] == "reference" and observed["datasetSha256"] == control["datasetSha256"]
             and (observed["run"]["method"], observed["run"]["scenario"]) == (control["run"]["method"], control["run"]["scenario"]),
             "The promoted reference and the control are not the same scope")
    view = adopted_view(observed)
    protocol = view["recipe"].get("protocol")
    _require(protocol != PROTOCOL_RAW, "The raw stock default cannot be the scope's reference")
    verify_third_party_archive(view, control, pins=pins, route=KM_ROUTE)
    (left,), (right,) = (record["result"]["outputs"] for record in (observed, control))
    _require(all(left.get(key) == right.get(key) for key in ("name", "axis", "axis_unit", "sample_ids", "shape")),
             "The promoted reference and the control differ in coordinates")
    return derived


def reference_operand(observed: dict) -> dict:
    """The reference row a promoted stock R SDK run publishes: the same callable and version as the direct call."""
    row = library_row(adopted_view(observed), 0.0, 0.0, True, None)
    protocol = observed["recipe"].get("protocol")
    note = (f"R SDK {observed['run']['runtime']['sdk_version']} · R {observed['run']['runtime']['R']} · the stock callable "
            "runs in an R-native graph on the scope's rows and is compared after rounding to the binary32 storage of the "
            "Methods operand. The same callable and package version run directly in the matched CLI call.")
    return {key: row[key] for key in ("name", "symbol", "version", "language", "status")} | {
        "note": note + (_clip_note(observed) if protocol == PROTOCOL_CLIP else "")}


def reference_comparison(binding_rows, reference_rows, *, atol: float, symbol: str) -> dict:
    """The Methods operand against the promoted stock R rows: the binary64 rows are rounded to the binary32 storage of the
    operand, the signed difference (rounded stock minus Methods) and the unrounded one are kept, ``atol`` is the scope's."""
    left = np.asarray(binding_rows, dtype=np.float64)
    right = np.asarray(reference_rows, dtype=np.float64)
    _require(left.shape == right.shape and np.all(np.isfinite(left)) and np.all(np.isfinite(right)),
             "The compared rows differ in shape or are not finite")
    _require(math.isfinite(atol) and atol >= 0, "The scope tolerance is invalid")
    signed = right.astype(np.float32).astype(np.float64) - left
    worst = np.unravel_index(int(np.argmax(np.abs(signed))), signed.shape)
    rounded = float(np.max(np.abs(signed)))
    return {
        "left": "python-binding", "right": ADOPTED_ROUTE, "comparison": f"SDK-hosted Methods vs stock {symbol} (R SDK)",
        "atol": atol, "rtol": 0.0, "max_abs_error": rounded, "status": "pass" if rounded <= atol else "fail",
        "axis_equal": True, "sample_ids_equal": True, "shape_equal": True,
        "right_rounded_to_binary32": True, "max_abs_error_binary64": float(np.max(np.abs(right - left))),
        "signed_error": {"min": float(signed.min()), "max": float(signed.max()), "elements": int(signed.size),
                         "elements_beyond_atol": int(np.sum(np.abs(signed) > atol)),
                         "worst": {"row": int(worst[0]), "column": int(worst[1]), "signed": float(signed[worst])}},
    }


def library_row(observed: dict, difference: float, tolerance: float, passed: bool, note: str | None) -> dict:
    """The comparison row published for an R SDK third-party run.

    A difference is published as an informational external path only when it is the scope's own declared-setting
    difference, recomputed here from the archived dataset and options; any other failure stays a failure.
    """
    runtime = observed["run"]["runtime"]
    symbol = next(node["operator"] for node in observed["recipe"]["pipeline"] if node["id"] == "transform")
    profile = BY_METHOD[observed["run"]["method"]]
    spec = PROFILES[profile]
    protocol = observed["recipe"].get("protocol")
    if note:
        found = scope_difference(profile, observed["recipe"].get("methods_params", {}), observed["dataset"])
        _require(protocol == PROTOCOL_RAW and not passed and found is not None and note == found["reason"],
                 "The documented difference is not the declared setting of this scope, run as the raw stock default")
    _require(protocol != PROTOCOL_RAW or note, "A raw-default run is published only as the documented external variant")
    name = spec["library"]
    base = ("Compared against the external reference after the R SDK's binary64 rows are rounded to the binary32 storage "
            "of the reference. The stock callable ran in the R-native SDK graph on the same rows.")
    if protocol == PROTOCOL_CLIP:
        base += _clip_note(observed)
    elif protocol == PROTOCOL_RAW:
        note = ("External behaviour variant, the raw stock default (no epsilon clip): " + note)
    return {
        "name": name, "symbol": symbol, "version": runtime["stats"] if name == "stats" else runtime[spec["package"]],
        "language": "R", "status": "measured",
        "referenceDelta": {"metric": "Max absolute spectral difference", "value": difference, "tolerance": tolerance},
        "referenceCheck": "pass" if passed else "informational" if note else "fail", "externalWarning": bool(note),
        "note": note or base,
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
