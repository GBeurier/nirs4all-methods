# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the generic transform role of every host binding on the exact direct spectral inputs.

The direct spectral receipt (``live-spectral-v1.json``) records, for each scenario, the dataset
bytes and recipe parameters on which the standalone C ABI probe and the Python binding were run
and compared with an independent reference. This cohort takes those scenarios as they are and
adds the other bindings of the same generic role:

- the standalone C++ operand, run again here by ``n4m_spectral_estimator_probe`` from the build of
  the receipt's revision (library and probe digests are checked against the receipt);
- the installed R package, the npm package over ``n4m.wasm``, the Octave MEX package and the Rust
  crate linked and dynamically loaded, each through its own generic role entry point
  (``n4m_estimator_fit`` / ``methodClass`` / ``n4m.RolePipeline`` / ``roles::Estimator``). The
  drivers (``direct_spectral.*``) hold no method-specific code: the method id, its typed
  parameters and its fit inputs come from the request.

Nothing is relabelled. A host reads the receipt's own arrays, written as little-endian binary64
files whose digests are recorded before and after the run; doubles in the parameters travel as
IEEE-754 bit patterns. A binding passes when its output agrees with the independent reference by
the recorded rule or matches the portable C++ output exactly. The report retains both comparisons,
including the count of differing entries and their distance in units in the last place. The C++
verdict against the reference remains separate. Only a measured binding output can pass.
``data_errors`` re-derives every claim from the stored arrays and the archived cells and is what the
documentation build runs before it publishes the receipt.

Only the generic ``fit_transform`` role is admitted. The other recorded operations (augmentation,
masks, diagnostics, predictions) and the entries that need a dedicated API are listed with their
reason in ``groups`` and never counted. Execution is recorded with the mode ``out-n4a`` and the
role ``binding``: no SDK, Core or DAG code runs, so this is not n4a evidence.

    python -m benchmarks.cross_binding.run_matched_direct_spectral_hosts --out DIR \
        --archive LIVE_SPECTRAL_DIR --library LIB --revision SHA --node NODE --wasm-package DIST \
        --octave-home ENV --octave-package PKG --r-library DIR --rust-linked BIN --rust-dynamic BIN \
        --method preprocessing.baselines.beads

    python -m benchmarks.cross_binding.run_matched_direct_spectral_hosts --verify DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import struct
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import spectral_estimator_probe as probe_module
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.cross_binding.run_matched_diagnostic_hosts import (
    git,
    library_identity,
    sha256,
    store,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    AXIS_RESULTS,
    canonical_scores,
    gram_matrix,
)
from benchmarks.cross_binding.spectral_replay_evidence import WASM_TERMINAL

REPO = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).with_name("qualification_drivers")
ARTIFACT = "matched-direct-spectral-hosts-v1.json"
SCHEMA = "nirs4all-methods.matched-direct-spectral-hosts.v1"
REQUEST_SCHEMA = "n4m.direct-spectral-host-request.v1"
MODE = "out-n4a"
ROLE = "binding"
PROFILE = "matched-direct-spectral-v1"
# binding route -> host family of the shared host launcher
ROUTES = {
    "r": "r",
    "js_wasm": "js-wasm",
    "octave": "octave",
    "rust_linked": "rust-linked",
    "rust_dynamic": "rust-dynamic",
}
LABELS = {
    "r": "R binding (n4m_estimator_fit / n4m_estimator_transform)",
    "js_wasm": "npm package over WASM (methodClass role)",
    "octave": "Octave MEX n4m.RolePipeline",
    "rust_linked": "Rust crate, linked runtime (roles::Estimator)",
    "rust_dynamic": "Rust crate, dynamic runtime (roles::Estimator)",
}
HOST_DRIVERS = {"python": "direct_spectral.py", "r": "direct_spectral.R", "js-wasm": "direct_spectral.mjs", "octave": "direct_spectral"}
TRANSFORM_ROLES = {"transformer", "selector"}
INPUTS = {"X", "X_eval", "y", "axis", "X_target"}
# These methods are scored on the orientation of their components, as the receipt does.
ORIENTED = ("_pca", "_svd")
NEGATIVE_CONTROLS = ("perturb-parameter", "reverse-rows")


# Bindings whose output is compared with the canonical reference. Python is the receipt's own binding operand,
# carried unchanged; the other five are the hosts of this cohort.
REFERENCE_ROUTES = ("python", *ROUTES)
# The accepted rule of a recorded comparison is everything but its operands and its result.
RESULT_FIELDS = {"left", "right", "status", "max_absolute_delta", "recorded_status", "value", "reason"}
EXACT_RULE = {"metric": "elementwise_allclose", "output": "output", "rtol": 0, "atol": 0}
LAYOUT = "row-major little-endian binary64"


def operand_name(route: str) -> str:
    return f"{route}_roles"


def double_bits(value: float) -> str:
    return struct.pack(">d", float(value)).hex()


def digest_of(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def accepted_rule(edge: dict) -> dict:
    """The comparison rule a receipt recorded for an edge: metric, output and tolerances, never operands or result."""
    return {key: value for key, value in edge.items() if key not in RESULT_FIELDS}


def canonical_edge(cell: dict) -> dict | None:
    """The archived comparison of the C++ operand with the cell's independent reference, whose rule binds every host."""
    reference = cell.get("canonical_reference")
    return next((edge for edge in cell["comparisons"]
                 if edge["left"] == "native_c_abi" and edge["right"] == reference
                 and edge["metric"] == "elementwise_allclose"), None)


def ordered(values: np.ndarray) -> np.ndarray:
    """Binary64 bit patterns mapped monotonically onto unsigned integers: adjacent doubles differ by one."""
    bits = np.ascontiguousarray(values, dtype="<f8").view("<u8")
    return np.where(bits >> np.uint64(63), ~bits, bits | np.uint64(1 << 63))


def bit_difference(host: np.ndarray, native: np.ndarray) -> dict:
    """How far apart two outputs are bit for bit: entries that differ and the largest distance in units in the last place.

    Any NaN equals any NaN. A difference involving a NaN on one side has no ulp distance (``max_ulp`` is None)."""
    if host.shape != native.shape:
        return {"identical": False, "entries": int(native.size), "differing_entries": None, "max_ulp": None}
    a, b = np.ascontiguousarray(host, dtype="<f8"), np.ascontiguousarray(native, dtype="<f8")
    both_nan = np.isnan(a) & np.isnan(b)
    differing = ~(both_nan | (a.view("<u8") == b.view("<u8")))
    count = int(differing.sum())
    if not count:
        return {"identical": True, "entries": int(a.size), "differing_entries": 0, "max_ulp": 0}
    comparable = differing & ~np.isnan(a) & ~np.isnan(b)
    one, two = ordered(a)[comparable], ordered(b)[comparable]
    distance = np.where(one > two, one - two, two - one)
    return {"identical": False, "entries": int(a.size), "differing_entries": count,
            "max_ulp": int(distance.max()) if comparable.sum() == count else None}


# --- admission -------------------------------------------------------------------------------


def classify(cell: dict, methods: dict) -> tuple[str, str]:
    """(group, reason): ``admitted`` for the generic transform role, else why the entry is not."""
    method, operation = cell["method"], cell["operation"]
    if operation != "fit_transform":
        return "operation", f"{operation} is not the generic fit and transform role"
    entry = methods.get(method)
    if entry is None:
        return "dedicated_entry", "the catalog declares no generic role; the scenario uses a dedicated API"
    if not set(entry["roles"]) <= TRANSFORM_ROLES:
        return "role", f"declared roles {sorted(entry['roles'])} are not transformer or selector"
    if method in AXIS_RESULTS:
        return "output_axis", "the receipt also compares the published output axis; the host adapters return the matrix only"
    if unsupported := set(cell["scenario"]["inputs"]) - INPUTS:
        return "input", f"the scenario takes {sorted(unsupported)}, which the generic fit entry does not"
    return "admitted", ""


def family_of(method: str) -> str:
    return ".".join(method.split(".")[:2])


def select(cells: list[dict], methods: dict, wanted: list[str], families: list[str], everything: bool):
    """Admitted cells chosen by method id, by family (``preprocessing.baselines``) or all of them."""
    chosen, groups = [], []
    for cell in cells:
        group, reason = classify(cell, methods)
        wanted_here = (
            everything
            or cell["method"] in wanted
            or any(family_of(cell["method"]) == family for family in families)
        )
        if not wanted_here:
            continue
        if group == "admitted":
            chosen.append(cell)
        else:
            groups.append({"method": cell["method"], "scenario": cell["scenario"]["id"], "group": group,
                           "reason": reason})
    return chosen, groups


# --- inputs ----------------------------------------------------------------------------------


def typed_params(entry: dict, params: dict) -> list[dict]:
    """The scenario parameters typed by the native manifest; nothing is defaulted or invented here."""
    declared = {item["name"]: item for item in entry["params"]}
    if unknown := set(params) - set(declared):
        raise ValueError(f"{entry['method_id']}: unknown parameters {sorted(unknown)}")
    typed = []
    for name, value in params.items():
        kind = declared[name]["type"]
        if isinstance(value, bool) != (kind == "bool"):
            raise ValueError(f"{entry['method_id']}: {name}={value!r} does not have the declared type {kind}")
        # The dedicated C ABI, used by the direct probe, records the public LVSE and GCU integer codes.
        if type(value) is int and (entry["method_id"], name) == ("preprocessing.feature_selection.spectral_encoding", "kind"):
            value = {0: "lvse", 1: "gcu"}.get(value, value)
        if kind == "enum" and value not in declared[name]["choices"]:
            raise ValueError(f"{entry['method_id']}: {name}={value!r} is not a native choice")
        if kind == "int" and (not isinstance(value, int) or isinstance(value, bool)):
            raise ValueError(f"{entry['method_id']}: {name}={value!r} is not an integer")
        if kind not in {"int", "double", "bool", "enum", "double_array", "int_array"}:
            raise ValueError(f"{entry['method_id']}: unsupported parameter type {kind}")
        if kind == "int_array" and (not isinstance(value, list)
                or any(type(item) is not int or not -(2**31) < item < 2**31 for item in value)):
            raise ValueError(f"{entry['method_id']}: {name} must be an array of exactly representable portable integers")
        typed.append({
            "name": name, "type": kind,
            "int": int(value) if kind == "int" else 0,
            "bits": double_bits(value) if kind == "double" else "",
            "bool": bool(value) if kind == "bool" else False,
            "text": str(value) if kind == "enum" else "",
            "list": [double_bits(item) for item in value] if kind == "double_array" else [],
            **({"integers": value} if kind == "int_array" else {}),
        })
    return typed


def perturb(typed: list[dict]) -> str:
    """Negative control: move one double parameter of the hosts' request only; names what moved."""
    for item in typed:
        if item["type"] == "double":
            old = struct.unpack(">d", bytes.fromhex(item["bits"]))[0]
            item["bits"] = double_bits(old * 1.5 + 0.5)
            return item["name"]
    for item in typed:
        if item["type"] == "int":
            item["int"] += 1
            return item["name"]
    raise ValueError("no numeric parameter to perturb")


def raw(array: np.ndarray) -> bytes:
    return np.ascontiguousarray(array, dtype="<f8").tobytes()


def matrix(array: np.ndarray) -> np.ndarray:
    return array.reshape(-1, 1) if array.ndim == 1 else array


def read_archived(archive: Path, ref: dict) -> np.ndarray:
    return read_output(archive, ref)


def write_case(work: Path, archive: Path, cell: dict, entry: dict, control: str | None) -> tuple[dict, dict]:
    """The host request of one scenario and the arrays the C++ probe takes, from the receipt's own arrays."""
    arrays = {name: read_archived(archive, ref) for name, ref in cell["scenario"]["inputs"].items()}
    return write_array_request(work, cell, entry, arrays, control)


def write_array_request(work: Path, cell: dict, entry: dict, arrays: dict, control=None) -> tuple[dict, dict]:
    """Write the same host contract from arrays verified by another qualification route."""
    typed = typed_params(entry, cell["scenario"]["parameters"])
    moved = perturb(typed) if control == "perturb-parameter" else None
    directory = work / re.sub(r"[^A-Za-z0-9_.-]+", "_", cell["scenario"]["id"])
    directory.mkdir(parents=True, exist_ok=True)
    files, digests, shapes = {}, {}, {}
    for name, key in (("X", "x"), ("X_eval", "x_eval"), ("y", "y"), ("axis", "axis"), ("X_target", "x_target"),
                      ("sample_weight", "sample_weight"), ("external_parameter", "external_parameter"),
                      ("evaluate_parameter", "evaluate_parameter")):
        files[key] = ""
        if name not in arrays:
            continue
        values = arrays[name]
        if control == "reverse-rows" and name in {"X", "X_eval"}:
            values = values[::-1]
        path = directory / f"{key}.bin"
        path.write_bytes(raw(values))
        files[key] = str(path)
        digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        shapes[name] = list(values.shape)
    x = arrays["X"]
    request = {
        "id": cell["scenario"]["id"], "method_id": cell["method"],
        "rows": int(x.shape[0]), "x_cols": int(x.shape[1]),
        "eval_rows": int(arrays["X_eval"].shape[0]) if "X_eval" in arrays else int(x.shape[0]),
        "eval_cols": int(arrays["X_eval"].shape[1]) if "X_eval" in arrays else int(x.shape[1]),
        "target_rows": int(arrays["X_target"].shape[0]) if "X_target" in arrays else 0,
        "y_cols": int(matrix(arrays["y"]).shape[1]) if "y" in arrays else 0,
        "files": files, "params": typed, "output": str(directory / "output.bin"),
    }
    record = {"files_sha256": digests, "shapes": shapes, "control": control, "perturbed": moved, "layout": LAYOUT,
              # What the scenario recorded and what the hosts were sent (typed by the manifest; moved by a control).
              "parameters_sha256": digest_of(cell["scenario"]["parameters"]),
              "request_parameters_sha256": digest_of(typed)}
    return request, {"arrays": arrays, "record": record, "directory": directory}


def package_versions(source: Path) -> dict:
    """Versions of the packages built from the clean candidate tree the hosts run."""
    def field(path: str, pattern: str) -> str:
        match = re.search(pattern, (source / path).read_text(), re.MULTILINE)
        if not match:
            raise SystemExit(f"{source / path} does not state its version")
        return match[1]

    return {
        "npm": json.loads((source / "bindings/js/package.json").read_text())["version"],
        "rust_crate": field("bindings/rust/n4m/Cargo.toml", r'^version\s*=\s*"([^"]+)"'),
        "r_package": field("bindings/r/n4m/DESCRIPTION", r"^Version:\s*(\S+)"),
    }


def terminal_step(methods: dict) -> dict:
    entry = methods[WASM_TERMINAL["class"].removeprefix("n4m:")]
    return {"method_id": entry["method_id"], "params": typed_params(entry, WASM_TERMINAL["params"])}


# --- execution -------------------------------------------------------------------------------


def run_native(probe: Path, identity: dict, cell: dict, arrays: dict) -> np.ndarray:
    """The standalone C ABI estimator probe on the exact arrays of the scenario."""
    evaluation = arrays.get("X_eval", arrays["X"])
    values, _ = probe_module.probe_transform(
        probe, Path(identity["path"]), identity["git_revision"], identity["version"], cell["method"],
        cell["scenario"]["parameters"], arrays["X"], evaluation, arrays.get("y"), arrays.get("axis"), False, None,
        target_domain=arrays.get("X_target"),
    )
    return values


def output_path(request: dict, family: str) -> Path:
    return Path(request["output"]).with_name(f"output-{family}.bin")


def run_hosts(settings: dict, work: Path, requests: list[dict], families: list[str], terminal: dict) -> dict:
    """One resilient host process per family: a crashed batch is split until the failing case is alone."""

    from benchmarks.cross_binding import splitter_host_routes as hosts

    def attempt(family: str, cases: list[dict], depth: int = 0) -> dict:
        folder = work / f"batch-{family}-{depth}-{cases[0]['id'][-24:].replace('/', '_')}-{len(cases)}"
        folder.mkdir(parents=True, exist_ok=True)
        result = hosts.run_family(family, settings, folder, cases, schema=REQUEST_SCHEMA, drivers=HOST_DRIVERS,
                                  extra={"terminal": terminal})
        if result["cases"] or len(cases) == 1:
            return result
        middle = len(cases) // 2
        left, right = attempt(family, cases[:middle], depth + 1), attempt(family, cases[middle:], depth + 1)
        return {"runtime": left["runtime"] or right["runtime"], "cases": left["cases"] + right["cases"],
                "process": {"split": [left["process"], right["process"]]}}

    return {
        family: attempt(family, [{**request, "output": str(output_path(request, family))} for request in requests])
        for family in families
    }


def host_output(entry: dict | None, path: Path) -> np.ndarray | str:
    """The matrix a host wrote, or the reason there is none."""
    if entry is None:
        return "the host process returned no result for the case"
    if entry["status"] != "ok":
        return " ".join(str(entry.get("reason", "")).split()) or "refused"
    data = np.frombuffer(path.read_bytes(), dtype="<f8")
    if data.size != entry["rows"] * entry["cols"]:
        return f"output file holds {data.size} values, expected {entry['rows']}x{entry['cols']}"
    return data.reshape(entry["rows"], entry["cols"]).copy()


def bits_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Bit-identical outputs; any NaN equals any NaN, nothing else is rounded or tolerated."""
    if left.shape != right.shape:
        return False
    both_nan = np.isnan(left) & np.isnan(right)
    return bool(np.all(both_nan | (left.view("<u8") == right.view("<u8"))))


def oriented(method: str, values: np.ndarray) -> np.ndarray:
    return canonical_scores(values) if method.endswith(ORIENTED) else values


def lvse_gram(cell: dict) -> bool:
    return (cell["method"] == "preprocessing.feature_selection.spectral_encoding"
            and cell["scenario"]["id"].endswith("/lvse-heldout-gram"))


def carry(out: Path, archive: Path, ref: dict) -> dict:
    """An archived array, byte for byte under its own digest (an integer reference stays an integer array)."""
    read_archived(archive, ref)
    target = out / ref["path"]
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        shutil.copyfile(archive / ref["path"], target)
    read_archived(out, ref)
    return dict(ref)


def build_cell(out: Path, archive: Path, cell: dict, native: np.ndarray, outputs: dict, prepared: dict,
               identity: dict, runtimes: dict, terminal_targets: dict) -> dict:
    """The receipt cell: the archived operands and edges, the fresh C++ operand, the host operands."""
    method = cell["method"]
    for ref in cell["scenario"]["inputs"].values():
        carry(out, archive, ref)
    operands = {}
    for key, operand in cell["operands"].items():
        operands[key] = dict(operand)
        if "output" in operand:
            operands[key]["output"] = carry(out, archive, operand["output"])
    recorded = cell["operands"]["native_c_abi"]["output"]["sha256"]
    gram = lvse_gram(cell)
    fresh = gram_matrix(native) if gram else oriented(method, native)
    operands["native_c_abi"] = {**cell["operands"]["native_c_abi"], "output": store(out, fresh), "status": "measured"}
    operands["native_c_abi"].pop("timing", None)
    if gram:
        operands["native_c_abi"]["raw_output"] = store(out, native)
    bit_exact, bit_identity = {}, {}
    for route, family in ROUTES.items():
        key = operand_name(route)
        runtime = runtimes.get(family)
        value = outputs.get(route)
        base = {"symbol": LABELS[route], "language": {"r": "R", "js_wasm": "JavaScript", "octave": "Octave"}.get(
            route, "Rust"), "runtime": runtime}
        if isinstance(value, str) or value is None:
            operands[key] = {**base, "status": "refused", "reason": value or "no result"}
            continue
        bit_exact[route] = bits_equal(value, native)
        bit_identity[route] = bit_difference(value, native)
        observed = gram_matrix(value) if gram else oriented(method, value)
        operands[key] = {**base, "status": "measured", "output": store(out, observed)}
        if gram:
            operands[key]["raw_output"] = store(out, value)
        if route == "octave":
            operands[key]["terminal_targets"] = terminal_targets.get("octave")
    comparisons = []
    for edge in cell["comparisons"]:
        comparisons.append({k: v for k, v in edge.items() if k not in {"status", "max_absolute_delta"}})
    for route in ROUTES:
        if operand_name(route) in operands and operands[operand_name(route)]["status"] == "measured":
            comparisons.append({"left": operand_name(route), "right": "native_c_abi", **EXACT_RULE,
                                "output": "raw_output" if gram else "output"})
    # Each binding output is also compared with the independent reference, by the rule the receipt recorded for the
    # C++ output of the same scenario: nothing is widened for a binding and nothing is inferred from the C++ delta.
    canonical = cell["canonical_reference"]
    if (rule := canonical_edge(cell)) is not None and canonical in operands and "output" in operands[canonical]:
        for route in REFERENCE_ROUTES:
            operand = operands.get(operand_name(route))
            if operand is not None and operand["status"] == "measured":
                comparisons.append({"left": operand_name(route), "right": canonical, **accepted_rule(rule)})
    cell_out = {
        "method": method, "operation": cell["operation"], "family": family_of(method),
        "source_kind": cell["source_kind"], "canonical_reference": cell["canonical_reference"],
        "profile_id": cell["profile_id"], "profile": PROFILE, "mode": MODE, "role": ROLE,
        "scenario": cell["scenario"], "operands": operands, "comparisons": [],
        "archived_cell_sha256": digest_of(cell),
        "inputs": prepared["record"], "fresh_native_equals_recorded": operands["native_c_abi"]["output"]["sha256"] == recorded,
    }
    for edge in comparisons:
        replayed = replay(out, cell_out, {**edge, "status": "unmeasured"})
        replayed.pop("recorded_status", None)
        cell_out["comparisons"].append({**edge, **replayed})
    cell_out["bit_exact_vs_native"] = bit_exact
    cell_out["bit_identity_vs_native"] = bit_identity
    cell_out["binding_status"] = binding_status(operands, bit_exact)
    reference = [e for e in cell_out["comparisons"] if e["right"] == canonical and e["left"] == "native_c_abi"]
    cell_out["reference_status"] = reference[0]["status"] if reference else "unmeasured"
    cell_out["binding_reference_status"] = {
        route: next((e["status"] for e in cell_out["comparisons"]
                     if e["left"] == operand_name(route) and e["right"] == canonical), "unmeasured")
        for route in REFERENCE_ROUTES}
    cell_out["status"] = "pass" if (
        cell_out["reference_status"] == "pass" and bindings_pass(cell_out, outputs)
    ) else "fail"
    return cell_out


def binding_status(operands: dict, bit_exact: dict) -> str:
    states = [operands[operand_name(route)]["status"] for route in ROUTES]
    if any(state != "measured" for state in states):
        return "incomplete"
    return "exact" if all(bit_exact.get(route) for route in ROUTES) else "differs"


def bindings_pass(cell: dict, routes: Iterable[str]) -> bool:
    """Require each selected binding to pass a measured reference or native comparison."""
    passing = {
        edge["left"] for edge in cell["comparisons"]
        if edge["status"] == "pass" and edge["right"] in {cell["canonical_reference"], "native_c_abi"}
    }
    return all(operand_name(route) in passing for route in ("python", *routes))


# --- driver ----------------------------------------------------------------------------------


def run(args) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    work = out / "work"
    work.mkdir()
    library = args.library.resolve()
    identity = library_identity(library)
    archive = args.archive.resolve()
    receipt = json.loads((archive / "live-spectral-v1.json").read_text())
    if receipt["release_sha"] != args.revision or identity["git_revision"] != args.revision or receipt["source_dirty"]:
        raise SystemExit("the archive, the library and the requested revision must name one clean candidate")
    if identity["sha256"] != receipt["native_library_sha256"] or (
            args.library_sha256 and identity["sha256"] != args.library_sha256):
        raise SystemExit("the library is not the build the archive was measured on")
    source = args.methods_source.resolve()
    if git(source, "rev-parse", "HEAD") != args.revision or git(source, "status", "--porcelain"):
        raise SystemExit("--methods-source must be the clean candidate revision")
    probe = probe_module.find_probe(library)
    if sha256(probe) != receipt["native_probe_sha256"]:
        raise SystemExit("the C ABI probe is not the one the archive was measured with")
    from n4m.roles import manifest

    methods = {entry["method_id"]: entry for entry in manifest()["methods"]}
    chosen, refused = select(receipt["cells"], methods, args.method or [], args.family or [], args.all_admitted)
    if not chosen:
        raise SystemExit("no admitted scenario matches the selection")
    wanted = [route for route in ROUTES if not args.routes or route in args.routes]
    families = [ROUTES[route] for route in wanted]
    settings = {
        "library": library, "timeout": args.timeout, "node": str(args.node), "wasm_package": args.wasm_package.resolve(),
        "expect_wasm_sha256": args.expect_wasm_sha256, "octave_home": args.octave_home.resolve(),
        "octave_package": args.octave_package.resolve(), "r_library": args.r_library.resolve(),
        "rust_linked": args.rust_linked.resolve(), "rust_dynamic": args.rust_dynamic.resolve(),
        "revision": args.revision, "library_sha256": identity["sha256"],
    }
    if "js_wasm" in wanted:
        package = settings["wasm_package"]
        wasm = package / "n4m.wasm"
        if not (package / "index.js").is_file() or not wasm.is_file():
            raise SystemExit("--wasm-package must name the built directory containing index.js and n4m.wasm")
        if args.expect_wasm_sha256 and sha256(wasm) != args.expect_wasm_sha256:
            raise SystemExit("the WASM package is not the requested build")
    terminal = terminal_step(methods)
    requests, prepared, natives = [], {}, {}
    for cell in chosen:
        request, info = write_case(work / "inputs", archive, cell, methods[cell["method"]], args.negative_control)
        requests.append(request)
        prepared[request["id"]] = info
        natives[request["id"]] = run_native(probe, identity, cell, info["arrays"])
    results = run_hosts(settings, work / "hosts", requests, families, terminal)
    cells = []
    for cell, request in zip(chosen, requests, strict=True):
        info = prepared[request["id"]]
        for key, digest in info["record"]["files_sha256"].items():
            path = {"X": "x", "X_eval": "x_eval", "y": "y", "axis": "axis", "X_target": "x_target"}[key]
            if hashlib.sha256(Path(request["files"][path]).read_bytes()).hexdigest() != digest:
                raise SystemExit(f"{request['id']}: input {key} changed while the hosts ran")
        outputs, runtimes, targets = {}, {}, {}
        for route in wanted:
            family = ROUTES[route]
            result = results[family]
            runtimes[family] = result["runtime"]
            entry = next((row for row in result["cases"] if row["id"] == request["id"]), None)
            outputs[route] = host_output(entry, output_path(request, family))
            if route == "octave" and entry is not None:
                targets["octave"] = entry.get("terminal_targets")
        cells.append(build_cell(out, archive, cell, natives[request["id"]], outputs, info, identity, runtimes, targets))
    payload = assemble(args, out, archive, receipt, identity, probe, settings, cells, refused, wanted, results)
    (out / ARTIFACT).write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n")
    write_table(out, payload)
    if not args.keep_binaries:
        # The request matrices and host outputs are recorded by digest (inputs) and as arrays (outputs).
        for path in work.rglob("*.bin"):
            path.unlink()
    print(json.dumps(payload["summary"], indent=1))
    failures = "binding_not_exact" if args.negative_control else "binding_parity_failures"
    return int(payload["summary"][failures] > 0)


def assemble(args, out, archive, receipt, identity, probe, settings, cells, refused, wanted, results) -> dict:
    harness = {"head": git(REPO, "rev-parse", "HEAD"), "status": git(REPO, "status", "--porcelain"),
               "drivers": {name: sha256(DRIVERS / name) for name in (
                   "direct_spectral.R", "direct_spectral.mjs", "direct_spectral.m",
                   "direct_spectral_rust/src/main.rs")},
               "module": sha256(Path(__file__))}
    runtime = {family: results[family]["runtime"] for family in results}
    executables = {route: {"path": str(settings[route]), "sha256": sha256(settings[route])}
                   for route in ("rust_linked", "rust_dynamic") if route in wanted}
    states = Counter(cell["binding_status"] for cell in cells)
    per_route = {route: Counter(
        ("exact" if cell["bit_exact_vs_native"].get(route) else
         "refused" if cell["operands"][operand_name(route)]["status"] != "measured" else "differs")
        for cell in cells) for route in wanted}
    families = {}
    for cell in cells:
        row = families.setdefault(cell["family"], {"scenarios": 0, "exact": 0, "differs": 0, "incomplete": 0})
        row["scenarios"] += 1
        row[cell["binding_status"]] += 1
    return {
        "schema": SCHEMA, "profile": PROFILE, "mode": MODE, "role": ROLE,
        "revision": args.revision, "negative_control": args.negative_control,
        "source_archive": {"path": str(archive), "sha256": sha256(archive / "live-spectral-v1.json"),
                           "release_sha": receipt["release_sha"]},
        "native": {**identity, "probe": str(probe), "probe_sha256": sha256(probe)},
        "packages": package_versions(args.methods_source.resolve()),
        "source": {"path": str(args.methods_source.resolve()), "revision": args.revision},
        "hosts": runtime, "executables": executables,
        "terminal": WASM_TERMINAL, "harness": harness,
        "platform": {"python": platform.python_version(), "system": platform.platform()},
        "cells": cells,
        "groups": {"admitted_families": families, "not_admitted": summarize_refused(refused)},
        "summary": {
            "scenarios": len(cells), "routes": wanted, "binding_exact": states["exact"],
            "binding_not_exact": len(cells) - states["exact"], "by_route": {k: dict(v) for k, v in per_route.items()},
            "binding_parity_failures": sum(not bindings_pass(cell, wanted) for cell in cells),
            # The verdict of each binding output against the independent reference, by the receipt's own rule.
            "by_route_reference": {route: dict(Counter(cell["binding_reference_status"][route] for cell in cells))
                                   for route in REFERENCE_ROUTES if route == "python" or route in wanted},
            "reference_failures": sum(cell["reference_status"] != "pass" for cell in cells),
            "fresh_native_equals_recorded": sum(cell["fresh_native_equals_recorded"] for cell in cells),
        },
    }


def summarize_refused(refused: list[dict]) -> list[dict]:
    counts = Counter((row["group"], row["reason"]) for row in refused)
    return [{"group": group, "reason": reason, "scenarios": count} for (group, reason), count in sorted(counts.items())]


def write_table(out: Path, payload: dict) -> None:
    """The shared table: the canonical comparison of C++ next to every host's difference from C++."""
    def delta(edge: dict, missing: str) -> str:
        value = edge.get("max_absolute_delta")
        return f"{value:.3g}" if value is not None else edge.get("reason") or edge.get("status", missing)

    routes = payload["summary"]["routes"]
    header = ["scenario", "method", "reference", "reference_bound", "cpp_vs_reference", "cpp_vs_reference_status",
              *[f"{route}_delta_vs_cpp" for route in routes], *[f"{route}_vs_reference" for route in ("python", *routes)],
              "binding_status"]
    lines = ["\t".join(header)]
    for cell in payload["cells"]:
        edges = {(e["left"], e["right"]): e for e in cell["comparisons"]}
        ref = edges.get(("native_c_abi", "spectral_reference"), {})
        bound = f"rtol={ref.get('rtol')} atol={ref.get('atol')}" if ref else ""
        deltas = []
        for route in routes:
            edge = edges.get((operand_name(route), "native_c_abi"), {})
            deltas.append(delta(edge, "refused"))
        for route in ("python", *routes):
            edge = edges.get((operand_name(route), cell["canonical_reference"]))
            deltas.append("unmeasured" if edge is None else f"{delta(edge, 'unmeasured')} {edge['status']}")
        reference = cell["operands"]["spectral_reference"]
        label = f"{reference.get('symbol')} · {reference.get('language')} {reference.get('version')}"
        lines.append("\t".join([cell["scenario"]["id"], cell["method"], label, bound,
                                delta(ref, "unmeasured"), ref.get("status", "unmeasured"),
                                *deltas, cell["binding_status"]]))
    (out / "table.tsv").write_text("\n".join(lines) + "\n")


def data_errors(directory: Path, payload: dict, archived: dict[str, dict]) -> list[str]:
    """Everything a receipt claims that can be re-derived from its own stored arrays and the archived cells.

    ``archived`` maps scenario id to the cell of the frozen live-spectral receipt (read from the archive or from the
    verified family evidence). No host, library or toolchain is needed, so the documentation build runs the same check."""
    errors = []
    if payload["schema"] != SCHEMA or payload["mode"] != MODE or payload["role"] != ROLE:
        errors.append("wrong schema, mode or role")
    if payload["profile"] != PROFILE or payload["native"]["git_revision"] != payload["revision"]:
        errors.append("wrong profile or native revision")
    if payload.get("negative_control"):
        errors.append(f"a negative control ({payload['negative_control']}) is not evidence")
    for cell in payload["cells"]:
        name = cell["scenario"]["id"]
        source = archived.get(name)
        if source is None or source["scenario"] != cell["scenario"]:
            errors.append(f"{name}: scenario differs from the archive")
            continue
        if digest_of(source) != cell["archived_cell_sha256"]:
            errors.append(f"{name}: archived cell digest differs")
        try:
            errors += [f"{name}: {message}" for message in cell_errors(directory, payload, cell, source)]
        except (KeyError, TypeError, ValueError, OSError) as error:
            errors.append(f"{name}: unreadable or incomplete cell ({type(error).__name__}: {error})")
    return errors


def cell_errors(directory: Path, payload: dict, cell: dict, source: dict) -> list[str]:
    errors = []
    record = cell["inputs"]
    for key, ref in cell["scenario"]["inputs"].items():
        values = read_output(directory, ref)
        if record["files_sha256"].get(key) != hashlib.sha256(raw(values)).hexdigest():
            errors.append(f"the bytes the hosts received for {key} are not the archived array")
        if record["shapes"].get(key) != list(values.shape):
            errors.append(f"the shape the hosts received for {key} is not the archived one")
    if record.get("layout") != LAYOUT or record.get("control"):
        errors.append("the inputs are not recorded as the archived arrays in the declared layout")
    if record.get("parameters_sha256") != digest_of(cell["scenario"]["parameters"]):
        errors.append("the recorded parameter digest is not the scenario's")
    if not record.get("request_parameters_sha256"):
        errors.append("the parameters the hosts were sent are not recorded")
    canonical = cell["canonical_reference"]
    archived_rule = canonical_edge(source)
    own = {operand_name(route) for route in REFERENCE_ROUTES}
    if archived_rule is None or canonical != source["canonical_reference"]:
        errors.append("the archived cell records no comparison with its independent reference")
        return errors
    for key in (canonical, "python_roles", "pybaselines"):
        if key in source["operands"] and "output" in source["operands"][key] and (
                cell["operands"].get(key, {}).get("output") != source["operands"][key]["output"]):
            errors.append(f"the {key} output is not the archived one")
    reference = source["operands"][canonical]
    carried = cell["operands"][canonical]
    if {k: v for k, v in carried.items() if k != "timing"} != {k: v for k, v in reference.items() if k != "timing"}:
        errors.append("the reference identity differs from the archive")
    native = cell["operands"]["native_c_abi"]
    if native["library_sha256"] != payload["native"]["sha256"] or native["library_revision"] != payload["revision"]:
        errors.append("the C++ operand is not the candidate library")
    expected = accepted_rule(archived_rule)
    raw_gram = lvse_gram(cell)
    if raw_gram and not bits_equal(gram_matrix(read_output(directory, native["raw_output"])),
                                   read_output(directory, native["output"])):
        errors.append("the C++ Gram matrix differs from the recorded raw encoding")
    seen = set()
    for edge in cell["comparisons"]:
        again = replay(directory, cell, {**edge, "status": "unmeasured"})
        if again["status"] != edge["status"] or again.get("max_absolute_delta") != edge.get("max_absolute_delta"):
            errors.append(f"{edge['left']} vs {edge['right']} does not replay")
        if edge["left"] == "native_c_abi" and edge["right"] == canonical and accepted_rule(edge) != expected:
            errors.append("C++ vs the reference does not use the rule the archive recorded")
        if edge["left"] not in own:
            continue
        if edge["right"] == "native_c_abi":
            output = "raw_output" if raw_gram and edge["left"] != operand_name("python") else "output"
            rule = {**EXACT_RULE, "output": output}
            if accepted_rule(edge) != rule:
                errors.append(f"{edge['left']} vs C++ is not the exact rule")
        elif edge["right"] == canonical:
            if accepted_rule(edge) != expected:
                errors.append(f"{edge['left']} vs the reference does not use the rule the archive recorded")
            seen.add(edge["left"])
        else:
            errors.append(f"{edge['left']} is compared with {edge['right']}")
    measured = {operand_name(route) for route in REFERENCE_ROUTES
                if cell["operands"].get(operand_name(route), {}).get("status") == "measured"}
    if seen != measured:
        errors.append("a measured binding has no comparison with the reference, or a refused one has")
    for route in ROUTES:
        operand = cell["operands"].get(operand_name(route))
        if operand is None:
            continue
        exact = cell["bit_exact_vs_native"].get(route)
        edge = next((e for e in cell["comparisons"] if e["left"] == operand_name(route) and e["right"] == "native_c_abi"), None)
        measured_here = operand["status"] == "measured"
        if (measured_here and edge is None) or measured_here != (route in cell["bit_exact_vs_native"]):
            errors.append(f"{route} verdict is inconsistent")
            continue
        if not measured_here:
            continue
        observed = "raw_output" if raw_gram else "output"
        host, fresh = read_output(directory, operand[observed]), read_output(directory, native[observed])
        if raw_gram and not bits_equal(gram_matrix(host), read_output(directory, operand["output"])):
            errors.append(f"{route}: the Gram matrix differs from its raw encoding")
        identity = cell["bit_identity_vs_native"].get(route)
        if bool(identity and identity["identical"]) != bool(exact) or (edge["status"] == "pass") != bool(exact):
            errors.append(f"{route}: the recorded bit identity is not its verdict")
        if not cell["method"].endswith(ORIENTED):
            # The stored arrays are the raw outputs: bit identity and the ulp distance are re-derived from them.
            if identity != bit_difference(host, fresh) or exact != bits_equal(host, fresh):
                errors.append(f"{route}: bit identity does not replay")
        elif exact and not bits_equal(host, fresh):
            errors.append(f"{route}: recorded exact but the stored oriented outputs differ")
    if cell["binding_status"] == "exact" and not all(cell["bit_exact_vs_native"].get(route) for route in payload["summary"]["routes"]):
        errors.append("exact without bit identity")
    status = {route: next((e["status"] for e in cell["comparisons"] if e["left"] == operand_name(route) and e["right"] == canonical),
                          "unmeasured") for route in REFERENCE_ROUTES}
    if status != cell["binding_reference_status"]:
        errors.append("the recorded verdicts against the reference are not the replayed ones")
    cpp_reference = next(
        (edge["status"] for edge in cell["comparisons"] if edge["left"] == "native_c_abi" and edge["right"] == canonical),
        "unmeasured",
    )
    expected_status = "pass" if cpp_reference == "pass" and bindings_pass(cell, payload["summary"]["routes"]) else "fail"
    if cell["reference_status"] != cpp_reference or cell["status"] != expected_status:
        errors.append("the recorded qualification verdict does not match the reference and binding comparisons")
    return errors


def verify(directory: Path) -> int:
    """Re-derive every recorded verdict from the stored arrays and re-check the identities."""
    directory = directory.resolve()
    payload = json.loads((directory / ARTIFACT).read_text())
    errors = []
    archive = Path(payload["source_archive"]["path"])
    if sha256(archive / "live-spectral-v1.json") != payload["source_archive"]["sha256"]:
        errors.append("the source archive changed")
    if sha256(Path(payload["native"]["path"])) != payload["native"]["sha256"]:
        errors.append("the native library changed")
    expected = Path(payload["native"]["path"]).resolve()
    for family, runtime in payload["hosts"].items():
        mapped = {Path(path).resolve() for path in runtime.get("mapped_libn4m", [])}
        if family != "js-wasm" and mapped != {expected}:
            errors.append(f"{family}: mapped libn4m {sorted(map(str, mapped))} is not the candidate")
        if family.startswith("rust") and runtime["git_revision"] != payload["revision"]:
            errors.append(f"{family}: libn4m revision differs")
    for route, executable in payload["executables"].items():
        if sha256(Path(executable["path"])) != executable["sha256"]:
            errors.append(f"{route}: the host executable changed")
    archived = {cell["scenario"]["id"]: cell for cell in json.loads((archive / "live-spectral-v1.json").read_text())["cells"]}
    errors += data_errors(directory, payload, archived)
    for error in errors:
        print(error, file=sys.stderr)
    print(f"{len(payload['cells'])} scenarios, {len(errors)} errors")
    return int(bool(errors))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", type=Path, help="verify an existing run directory and exit")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--archive", type=Path, help="directory of live-spectral-v1.json and its arrays/")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--methods-source", type=Path, help="clean checkout of the candidate revision")
    parser.add_argument("--revision")
    parser.add_argument("--library-sha256")
    parser.add_argument("--node", type=Path)
    parser.add_argument("--wasm-package", type=Path)
    parser.add_argument("--expect-wasm-sha256")
    parser.add_argument("--octave-home", type=Path, help="conda prefix providing Octave and Rscript")
    parser.add_argument("--octave-package", type=Path)
    parser.add_argument("--r-library", type=Path)
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    parser.add_argument("--method", action="append", help="catalog id to run (repeatable)")
    parser.add_argument("--family", action="append", help="method family such as preprocessing.baselines (repeatable)")
    parser.add_argument("--all-admitted", action="store_true", help="every admitted scenario of the archive")
    parser.add_argument("--routes", nargs="+", choices=sorted(ROUTES), help="binding routes to run (default: all)")
    parser.add_argument("--negative-control", choices=NEGATIVE_CONTROLS,
                        help="alter the hosts' request only; every cell must then be reported as not exact")
    parser.add_argument("--keep-binaries", action="store_true", help="keep the host request and output binaries")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args(argv)
    if not args.verify:
        required = ("out", "archive", "library", "methods_source", "revision", "node", "wasm_package", "octave_home", "octave_package",
                    "r_library", "rust_linked", "rust_dynamic")
        if missing := [name for name in required if getattr(args, name) is None]:
            parser.error("missing " + ", ".join("--" + name.replace("_", "-") for name in missing))
        if not (args.method or args.family or args.all_admitted):
            parser.error("select scenarios with --method, --family or --all-admitted")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    return verify(args.verify) if args.verify else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
