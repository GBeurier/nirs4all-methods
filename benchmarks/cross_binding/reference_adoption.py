"""The contract that lets a sealed stock R SDK run become the reference of a Methods scope (standard library only).

The producer (``adopt_stock_reference``), the stager's checks and the aggregate (``aggregate_staged_previews``) read this one
contract, so the three cannot drift apart. A case that was adopted carries ``referenceAdoption``: the path and sha256 of a
method-level proof file (``reference-adoption.json``). The proof binds, for each case, the *old* reference (the analytical NumPy
archive, its comparison, row, identity proof and C++ receipt, all kept) to the *new* one (an archive minted from the sealed R SDK
run: its dataset, recipe and result are that run's own bytes, only the role and a ``derived_from`` record differ). Everything the
proof states is re-derived here from the archives; nothing is taken on trust.

Adopted scopes are the ones listed in ``SCOPES``; another scope is refused, not generalised. The tolerance is the case's typed
spectral tolerance (an absolute bound on the maximum spectral difference): it is read from the case, never from the proof, and the
proof may not state a wider one. The only rounding is the one the archives themselves imply: a binary64 result is compared at the
binary32 storage of the archive it is compared with, and only for that dtype pair.
"""

import hashlib
import json
import math
import struct
import zipfile
from pathlib import Path

SCHEMA = "nirs4all-methods.reference-adoption.v1"
PROOF = "reference-adoption.json"
IDENTITY_PROOF = "reference-identity.json"
ADOPTED_ROUTE = "r-mdatools-reference"
SOURCE_ROUTE = "r-mdatools-sdk"
PREVIOUS_ROUTE = "python-reference"
# The members of the promoted archive that are the source archive's own bytes.
UNCHANGED = ("dataset.json", "recipe.json", "result.json")
MEMBERS = ("manifest.json", *UNCHANGED, "run.json")
# The scopes an adoption is defined for, with the stock callable each declares and the protocol its recipe must state.
SCOPES = {
    "preprocessing.signal_conversion.kubelka_munk": ("mdatools::prep.ref2km", "epsilon-clip"),
    "preprocessing.signal_conversion.from_kubelka_munk": ("stats::uniroot over mdatools::prep.ref2km", "stock-default"),
}
ADAPTER, ADAPTER_OPERATOR = "epsilon_clip", "reflectance_epsilon_clip"
# Only these case files may differ between the earlier case and its adoption: the C++ archive measured against the old reference.
REMEASURED_PREFIX = "native-cpp/"
LINK_KEYS = {"left": "python-binding", "right": PREVIOUS_ROUTE}


def derivation(source_archive: str, source_sha256: str) -> dict:
    """What a promoted archive records of the sealed third-party archive it was minted from."""
    return {"schema": SCHEMA, "source_archive": source_archive, "source_archive_sha256": source_sha256, "source_route": SOURCE_ROUTE,
            "source_role": "third_party", "operation": "role promotion", "unchanged_members": list(UNCHANGED)}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def members(archive: Path) -> dict:
    """The members of a sealed archive parsed from its exact bytes, with the sha256 of every member."""
    with zipfile.ZipFile(archive) as container:
        return {name: json.loads(container.read(name)) for name in (*UNCHANGED, "run.json")} | {
            "bytes": {name: hashlib.sha256(container.read(name)).hexdigest() for name in MEMBERS}}


def promotion(source: Path, adopted: Path, derived: dict) -> dict:
    """Prove that ``adopted`` is ``source`` under the reference role: the members that must not change do not, and the run
    record differs only by its role and the derivation record. Returns the digests a proof records."""
    one, two = members(source), members(adopted)
    for name in UNCHANGED:
        if one["bytes"][name] != two["bytes"][name]:
            raise ValueError(f"{adopted.name}: {name} differs from the sealed source archive")
    old, new = one["run.json"], two["run.json"]
    runtime = {key: value for key, value in new["runtime"].items() if key != "derived_from"}
    if (new["runtime"].get("derived_from") != derived or runtime != old["runtime"]
            or {**new, "role": old["role"], "runtime": runtime} != old or (new["role"], old["role"]) != ("reference", "third_party")):
        raise ValueError(f"{adopted.name}: the run record is not the source's with only the role and the derivation changed")
    return {"members_unchanged": {name: one["bytes"][name] for name in UNCHANGED},
            "source_run": {key: old[key] for key in ("method", "scenario", "mode", "role")},
            "adopted_run": {key: new[key] for key in ("method", "scenario", "mode", "role")}}


def derived_from(archive: Path) -> dict | None:
    """The derivation record of an archive's run, ``None`` when it carries none."""
    with zipfile.ZipFile(archive) as container:
        run = json.loads(container.read("run.json"))
    value = (run.get("runtime") or {}).get("derived_from")
    return value if isinstance(value, dict) else None


def check_proof(root: Path, method: str, case: dict) -> dict:
    """Re-check the proof a case pins against the files it names; returns the proof record of the case.

    Raises ``ValueError``: a missing or edited proof, an adopted archive that is not the case's reference or not a promotion of the
    sealed source, a source or previous archive whose bytes differ from the proof, an unrelated scope."""
    label = f"{method}/{case.get('id')}"
    if method not in SCOPES:
        raise ValueError(f"{label}: a reference adoption is defined for {sorted(SCOPES)} only")
    receipt = case.get("referenceAdoption")
    expected = f"{method}/{PROOF}"
    if not isinstance(receipt, dict) or receipt.get("proof") != expected or not isinstance(receipt.get("sha256"), str):
        raise ValueError(f"{label}: referenceAdoption must pin {expected} by its sha256")
    document = (root / expected).resolve()
    if not document.is_relative_to(root.resolve()) or not document.is_file() or digest(document) != receipt["sha256"]:
        raise ValueError(f"{label}: the reference adoption proof is missing or differs from its digest")
    whole = json.loads(document.read_bytes())
    if whole.get("schema") != SCHEMA or whole.get("method") != method:
        raise ValueError(f"{label}: the reference adoption proof is not a {SCHEMA} proof of this method")
    proof = whole["cases"].get(case["id"])
    if proof is None:
        raise ValueError(f"{label}: the reference adoption proof holds no record of this case")
    directory = f"{method}/{case['id']}/"
    adopted, source, previous = proof["adopted"], proof["source"], proof["previous"]
    if (adopted["archive"] != case["reference"] or adopted["archive"] != f"{directory}{ADOPTED_ROUTE}.n4a"
            or source["archive"] != f"{directory}{SOURCE_ROUTE}.n4a" or previous["reference_archive"] != f"{directory}{PREVIOUS_ROUTE}.n4a"):
        raise ValueError(f"{label}: the case reference is not the adopted archive of its proof, or the proof names archives of another case")
    for name, wanted in ((adopted["archive"], adopted["archive_sha256"]), (source["archive"], source["archive_sha256"]),
                         (previous["reference_archive"], previous["reference_archive_sha256"])):
        if not (root / name).is_file() or digest(root / name) != wanted:
            raise ValueError(f"{label}: {name} differs from the digest of the proof")
    stated = derivation(source["archive"], source["archive_sha256"])
    if adopted["derived_from"] != stated:
        raise ValueError(f"{label}: the adopted archive does not derive from the source archive of its proof")
    if promotion(root / source["archive"], root / adopted["archive"], stated) != proof["promotion"]:
        raise ValueError(f"{label}: the promotion differs from its proof")
    if previous.get("reference_identity_sha256") is not None and (
            not (root / method / IDENTITY_PROOF).is_file() or digest(root / method / IDENTITY_PROOF) != previous["reference_identity_sha256"]):
        raise ValueError(f"{label}: the earlier reference identity proof is missing or differs from the proof's digest")
    return proof


def binary32(value: float) -> float:
    """``value`` rounded to the binary32 storage of an archive (round to nearest even)."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError as error:
        raise ValueError(f"{value!r} is outside the binary32 range") from error


def _leaves(values):
    if isinstance(values, list):
        for item in values:
            yield from _leaves(item)
    else:
        yield values


def single_output(result: dict) -> dict:
    outputs = result.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != 1:
        raise ValueError("the result must hold exactly one output")
    return outputs[0]


def difference(previous: dict, adopted: dict) -> dict:
    """The largest absolute difference between the earlier reference's output and the adopted one, with its rounding rule.

    Coordinates (name, axis, unit, sample identities, shape) must be equal. The rows of a binary64 adopted output are rounded to the
    binary32 storage of the earlier output, and only for that dtype pair; equal dtypes are compared as stored, any other pair is
    refused (there is no rounding policy to choose)."""
    one, two = single_output(previous), single_output(adopted)
    if any(one.get(key) != two.get(key) for key in ("name", "axis", "axis_unit", "sample_ids", "shape")):
        raise ValueError("the adopted reference and the earlier one differ in coordinates")
    dtypes = (one.get("dtype"), two.get("dtype"))
    if dtypes not in (("float32", "float64"), ("float32", "float32"), ("float64", "float64")):
        raise ValueError(f"no rounding rule compares a {dtypes[1]} output with a {dtypes[0]} one")
    before, after = list(_leaves(one["values"])), list(_leaves(two["values"]))
    if len(before) != len(after) or not before:
        raise ValueError("the adopted reference and the earlier one differ in shape or hold no value")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) for value in (*before, *after)):
        raise ValueError("the compared rows are not finite numbers")
    rounded = dtypes == ("float32", "float64")
    stored = [binary32(value) for value in after] if rounded else after
    return {"elements": len(before), "right_rounded_to_binary32": rounded,
            "max_abs_difference": max(abs(a - b) for a, b in zip(before, stored)),
            "max_abs_difference_binary64": max(abs(a - b) for a, b in zip(before, after))}


def typed_tolerance(case: dict) -> float:
    """The case's typed spectral tolerance: an absolute bound on the maximum spectral difference."""
    tolerance, comparison = case.get("tolerance"), case.get("comparison") or {}
    if case.get("kind") != "spectra" or not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool) \
            or not math.isfinite(tolerance) or tolerance <= 0 or "absolute" not in str(comparison.get("metric", "")).lower():
        raise ValueError(f"{case.get('id')}: the case declares no typed absolute spectral tolerance")
    return float(tolerance)


def _is_hex(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def declared_transform(method: str, previous: dict, adopted: dict) -> dict:
    """The transform parameters the earlier reference was fitted with and the adopted run declares are identical, and the adopted
    run runs the declared stock callable under the declared protocol (the forward under the named clip adapter, never the raw stock
    default). Returns the adapter identity the recipe states (``None`` for the inverse)."""
    symbol, protocol = SCOPES[method]
    steps = {step.get("id"): step for step in previous.get("pipeline", [])}
    if "transform" not in steps or "params" not in steps["transform"]:
        raise ValueError("the earlier reference recipe has no transform step")
    params = adopted.get("methods_params")
    if params != steps["transform"]["params"]:
        raise ValueError(f"the adopted run declares the parameters {params}, not the earlier reference's {steps['transform']['params']}")
    if adopted.get("language") != "R" or adopted.get("protocol") != protocol:
        raise ValueError(f"the adopted run is not an R run under the {protocol} protocol (it declares {adopted.get('protocol')!r})")
    nodes = {node.get("id"): node for node in adopted.get("pipeline", [])}
    if nodes.get("transform", {}).get("operator") != symbol:
        raise ValueError(f"the adopted run does not run the declared stock callable {symbol}")
    if protocol != "epsilon-clip":
        if ADAPTER in nodes:
            raise ValueError("the inverse declares no adapter")
        return {}
    adapter = nodes.get(ADAPTER)
    epsilon = params["epsilon"]
    if (adapter is None or adapter.get("operator") != ADAPTER_OPERATOR or adapter["params"].get("name") != ADAPTER
            or adapter["params"].get("epsilon") != epsilon or adapter["params"].get("lower") != epsilon
            or not math.isclose(adapter["params"].get("upper", math.nan), 1 - epsilon, rel_tol=0, abs_tol=1e-12)
            or adapter["params"].get("scale") != (100 if params["is_percent"] else 1)
            or not _is_hex(adapter["params"].get("file_sha256")) or not _is_hex(adapter["params"].get("function_sha256"))):
        raise ValueError("the adopted run does not declare the named epsilon-clip adapter of the earlier reference's parameters")
    return {"file_sha256": adapter["params"]["file_sha256"], "function_sha256": adapter["params"]["function_sha256"]}


def check_case(root: Path, method: str, case: dict, scenario: dict) -> dict:
    """Everything the tree of one adopted case can prove by itself (the aggregate re-runs it on its own files).

    The proof is intact (``check_proof``), the adopted run declares the earlier reference's parameters and the declared stock
    callable and adapter, it reproduces the earlier reference's rows within the case's typed tolerance, the proof states that same
    tolerance (never a wider one), the case keeps the earlier reference as its scientific control and in its library rows, and no
    pass is stated that the measured numbers do not give. Returns the record the merge report keeps."""
    proof = check_proof(root, method, case)
    tolerance = typed_tolerance(case)
    previous, adopted = proof["previous"], proof["adopted"]
    one, two = members(root / previous["reference_archive"]), members(root / adopted["archive"])
    if one["bytes"]["dataset.json"] != two["bytes"]["dataset.json"]:
        raise ValueError(f"{method}/{case['id']}: the adopted and the earlier reference archives hold different datasets")
    adapter = declared_transform(method, one["recipe.json"], two["recipe.json"])
    measured = difference(one["result.json"], two["result.json"])
    if measured["max_abs_difference"] > tolerance:
        raise ValueError(f"{method}/{case['id']}: the adopted reference moves the earlier reference rows by "
                         f"{measured['max_abs_difference']:.3e}, outside the typed spectral tolerance {tolerance}")
    stated = proof["comparison"]
    if (stated.get("atol") != tolerance or stated.get("rtol") != 0.0 or stated.get("right") != ADOPTED_ROUTE
            or stated.get("left") != "python-binding" or stated.get("status") != "pass"
            or stated.get("right_rounded_to_binary32") is not True):
        raise ValueError(f"{method}/{case['id']}: the proof states another tolerance, rounding or comparison than the case's typed one")
    comparison = case.get("comparison") or {}
    value = comparison.get("value")
    if not isinstance(value, (int, float)) or comparison.get("status") != ("pass" if value <= tolerance else "fail"):
        raise ValueError(f"{method}/{case['id']}: the case comparison states a status its value does not give")
    if case.get("scientificControl") != {"archive": previous["reference_archive"], "comparison": previous["comparison"]}:
        raise ValueError(f"{method}/{case['id']}: the case does not keep the earlier reference as its scientific control")
    control = scenario.get("libraries") or []
    named = previous["reference_row"].get("name")
    if not any(row.get("name") == named and row.get("analyticalControl") is True for row in control):
        raise ValueError(f"{method}/{case['id']}: the earlier reference {named!r} is not kept as an analytical control library row")
    if {"label": "NumPy control archive", "path": previous["reference_archive"]} not in (case.get("libraryArchives") or []):
        raise ValueError(f"{method}/{case['id']}: the earlier reference archive is not listed among the case's library archives")
    return {"proof_sha256": case["referenceAdoption"]["sha256"], "tolerance": tolerance, "earlier_reference_rows": measured,
            "adapter": adapter, "source_archive_sha256": proof["source"]["archive_sha256"],
            "adopted_archive_sha256": adopted["archive_sha256"], "earlier_reference_archive_sha256": previous["reference_archive_sha256"]}


def previous_state_error(proof: dict, case: dict, scenario: dict) -> str | None:
    """What the proof states of the earlier case must be that case, row for row (an altered historical receipt is refused)."""
    previous = proof["previous"]
    for key, found in (("reference_archive", case.get("reference")), ("comparison", case.get("comparison")),
                       ("reference_identity", case.get("referenceIdentity")), ("cpp_native", case.get("cppNative")),
                       ("reference_row", scenario.get("reference"))):
        if previous.get(key) != found:
            return f"the proof does not state the earlier case's {key}"
    return None


def link_retained(old: dict, rows: list[dict]) -> bool:
    """A comparison link of the earlier receipt is still there: as it was, or with the routing keys naming its two archives."""
    return old in rows or {**old, **LINK_KEYS} in rows
