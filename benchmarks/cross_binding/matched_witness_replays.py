# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay the dedicated native witnesses through every default host binding.

Seven dedicated methods (ranking options, HDBSCAN, model-agnostic and tree
SHAP, preflight qualification, fANOVA and mixed effects) have a standalone C++
witness program and, per host, a route driver that calls the public API on the
same embedded inputs and prints the same rows. This module compiles each
witness against a candidate build, runs it and the six host routes, and turns
every row into a cell of the matched-hosts receipt, compared exactly with the
C++ row of the same case and build.

The witnesses run on the portable build. fANOVA and mixed effects also run on
the analysis-all build (and the npm route on the ``emscripten-analysis``
WASM), the only builds that compile their optional backends; on the portable
build every route must report the backend as absent, which is recorded as a
matched refusal, never as agreement.

The R, Octave and Rust routes are the owner drivers of the candidate source
tree; the Python and npm routes are ``qualification_drivers/replay_witness``.
Rows that present the same mathematical result in different layouts are
compared in one reversible canonical form (``canonical_rows``): the native
fANOVA pair array is reduced to its unique i < j pairs only after the mirrored
cells and the NaN diagonal are checked and the reduction restores it exactly.
Each native process runs with ``LD_DEBUG=libs`` so the receipt records which
libn4m image it initialised.
"""

from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

import numpy as np

DRIVERS = Path(__file__).with_name("qualification_drivers")
DRIVER_DIR = "benchmarks/cross_binding/qualification_drivers"
BACKEND_OFF = "backend_off"
# method: (driver key, fixture, native source, row prefix, Rust test, builds)
WITNESSES = {
    "model_selection.ranking": (
        "ranking", "parity/fixtures/ranking_binding_v1.txt", f"{DRIVER_DIR}/ranking_native.cpp",
        "N4M_RANKING_ROUTE_ROW ", "ranking_native_witness", ("portable",)),
    "diagnostics.hdbscan": (
        "hdbscan", "parity/fixtures/hdbscan_v1.json", "cpp/tests/test_hdbscan.cpp",
        "N4M_HDBSCAN_ROUTE_ROW ", "hdbscan::hdbscan_native_witness", ("portable",)),
    "diagnostics.explain.model_agnostic": (
        "modelshap", None, f"{DRIVER_DIR}/modelshap_native.cpp", "MODELSHAP ",
        "model_shap_witness::native_witness", ("portable",)),
    "diagnostics.explain.tree_shap": (
        "treeshap", None, f"{DRIVER_DIR}/treeshap_native.cpp", "TREESHAP ",
        "tree_shap_witness::native_witness", ("portable",)),
    "diagnostics.preflight_qualification": (
        "preflight", None, f"{DRIVER_DIR}/preflight_native.cpp", "PREFLIGHT ",
        "preflight_witness::native_witness", ("portable",)),
    "model_selection.fanova": (
        "fanova", None, f"{DRIVER_DIR}/fanova_native.cpp", "FANOVA ",
        "fanova_witness::native_witness", ("portable", "analysis")),
    "model_selection.mixed_effects": (
        "mixed", None, f"{DRIVER_DIR}/mixed_native.cpp", "MIXED ",
        "mixed_effects_witness::native_witness", ("portable", "analysis")),
}
# Order in which a JSON witness row is flattened into binary64 values.
JSON_FIELDS = {
    "N4M_RANKING_ROUTE_ROW ": ("candidates", "summary"),
    "N4M_HDBSCAN_ROUTE_ROW ": (
        "labels", "cluster_sizes", "membership", "outlier_scores", "persistence", "tree_parent", "tree_size",
        "tree_label", "tree_lambda_birth", "tree_lambda_death", "tree_stability"),
}
HEX = re.compile(r"[0-9a-f]{16}")
# Owner API limitations measured on these witnesses. A cell outside the native row only in the
# listed value positions (or a listed route refusal, position None) is recorded as an API
# limit with this reason; it is never counted as agreement, and any other difference fails.
# The three entries describe the 34576da4 bindings. Later bindings carry the nonfinite kind
# (``nonfinite_diagnostics``) and take a bigint seed, so these limits no longer arise there.
API_LIMITS = {
    ("model_selection.mixed_effects", "python", "analysis", "rank_deficient"): ((25,), (
        "The Python mixed-effects result maps every nonfinite diagnostic to None "
        "(component_analysis.py:35, :182), so the native +Inf condition number reads back as NaN.")),
    ("model_selection.mixed_effects", "js_wasm", "analysis", "rank_deficient"): ((25,), (
        "The npm mixed-effects result maps every nonfinite diagnostic to null (componentAnalysis.ts:7, :55), "
        "so the native +Inf condition number reads back as NaN.")),
    ("model_selection.fanova", "js_wasm", "analysis", None): (None, (
        "The npm fanova options accept only a safe-integer number seed (componentAnalysis.ts:36, :40, :113); "
        "the witness seed 9007199254740993 exceeds 2^53, so the route refuses it.")),
}

# Measured runtime portability limits, keyed (method, route, build). A cell outside the native
# row only in these canonical positions is recorded as ``runtime_limit``: never agreement, with
# its measured deltas kept; any other difference fails. The fANOVA positions are the p = 2
# witness values that depend on the fitted forest (mains, pair, marginal evaluations, variance,
# remainder and train/validation metrics); fit state, n, p, trees and informative trees must
# still be identical.
RUNTIME_LIMITS = {
    ("model_selection.fanova", "js_wasm", "analysis"): ((*range(6), *range(11, 17)), (
        "The forest draws its bootstrap rows, feature order and split points through "
        "std::uniform_int_distribution, std::shuffle, std::uniform_real_distribution and "
        "std::bernoulli_distribution, whose results are implementation-defined. The std::mt19937_64 "
        "stream is identical, but libstdc++ (native) and Emscripten libc++ (WASM) map it to different "
        "draws, so the same exact seed fits a different forest (docs/FANOVA.md, "
        "qualification_drivers/rng_portability_probe.cpp).")),
}

FANOVA_FORM = "fanova_unique_pairs/1"
FANOVA_DIAGNOSTICS = 11  # trailing summary values; index 2 is the feature count p


def canonical_fanova(values: np.ndarray) -> tuple[np.ndarray, dict]:
    """Reduce a fANOVA witness row to ``fanova_unique_pairs/1``.

    Canonical: mains (2p), the pairs i < j in row-major order (2 values each), then the
    summary. The C ABI row holds the full p x p x 2 pair array, documented symmetric with a
    NaN diagonal (fanova.h). It is reduced only after checking that every (j, i) cell is
    bit-identical to (i, j), the diagonal is NaN and mirroring the reduction restores the
    row bit for bit. A row that already lists unique pairs (the Python and npm results) is
    canonical as printed; no value is added or inferred.
    """
    v = np.asarray(values, dtype=float).ravel()
    p = int(v[-FANOVA_DIAGNOSTICS + 2]) if v.size > FANOVA_DIAGNOSTICS and np.isfinite(
        v[-FANOVA_DIAGNOSTICS + 2]) else 0
    full, unique = 2 * p + 2 * p * p + FANOVA_DIAGNOSTICS, 2 * p + p * (p - 1) + FANOVA_DIAGNOSTICS
    if p < 1 or v.size not in (full, unique):
        return v, {"form": FANOVA_FORM, "layout": "unrecognized", "values": int(v.size), "valid": False}
    if v.size == unique:
        return v, {"form": FANOVA_FORM, "layout": "unique_pairs", "valid": True}
    pairs = v[2 * p:2 * p + 2 * p * p].reshape(p, p, 2)
    upper = np.triu_indices(p, 1)
    bits = pairs.view("<u8")
    mirrored = bool(np.array_equal(bits[upper], bits[upper[1], upper[0]]))
    diagonal_nan = bool(np.isnan(pairs[np.arange(p), np.arange(p)]).all())
    canonical = np.concatenate([v[:2 * p], pairs[upper].ravel(), v[-FANOVA_DIAGNOSTICS:]])
    restored = np.full((p, p, 2), np.nan)
    restored[upper] = restored[upper[1], upper[0]] = pairs[upper]
    restores = bool(np.array_equal(restored.view("<u8"), bits))
    return canonical, {"form": FANOVA_FORM, "layout": "full_pair_array", "mirror_bitwise_equal": mirrored,
                       "diagonal_nan": diagonal_nan, "restores_bitwise": restores,
                       "valid": mirrored and diagonal_nan and restores}


CANONICAL_FORMS = {FANOVA_FORM: canonical_fanova}
CANONICAL = {"FANOVA ": FANOVA_FORM}


def canonical_rows(rows: dict, prefix: str) -> dict:
    """Put parsed rows of a prefix with a canonical form into it (backend-off rows unchanged)."""
    form = CANONICAL.get(prefix)
    for case, row in rows.items() if form else ():
        if case == BACKEND_OFF:
            continue
        values, check = CANONICAL_FORMS[form](row["values"])
        row.update(raw_values=row["values"], values=values[None, :], canonicalization=check,
                   parsed=[case, *(struct.pack(">d", value).hex() for value in values)])
    return rows


def _number(value) -> float:
    """JSON witness value: null (nonfinite), a number, or IEEE bits as 16 hex digits."""
    if value is None:
        return float("nan")
    if isinstance(value, str) and HEX.fullmatch(value):
        return struct.unpack(">d", bytes.fromhex(value))[0]
    return float(value)


def parse_rows(stdout: str, prefix: str) -> dict[str, dict]:
    """Rows of one witness log, keyed by case id, as parsed rows and binary64 vectors."""
    rows = {}
    for line in stdout.splitlines():
        if not line.startswith(prefix):
            continue
        text = line.removeprefix(prefix)
        if prefix in JSON_FIELDS:
            parsed = json.loads(text)
            case = parsed["id"]
            values = [_number(v) for key in JSON_FIELDS[prefix] for v in parsed[key]]
        else:
            fields = text.split()
            case, parsed = fields[0], fields
            if not all(HEX.fullmatch(f) for f in fields[1:]):
                raise ValueError(f"{prefix.strip()} row {case} is not a list of IEEE bit patterns")
            values = [struct.unpack(">d", bytes.fromhex(f))[0] for f in fields[1:]]
        if case in rows:
            raise ValueError(f"Duplicate {prefix.strip()} row {case}")
        rows[case] = {"parsed": parsed, "values": np.array(values, float)[None, :]}
    return rows


def ld_libraries(prefix: Path) -> list[str]:
    """libn4m images initialised by a process run with LD_DEBUG=libs, then drop the trace."""
    found = []
    for trace in sorted(prefix.parent.glob(prefix.name + ".*")):
        for line in trace.read_text(errors="replace").splitlines():
            match = re.search(r"calling init: (\S*libn4m[^\s]*)", line)
            if match:
                found.append(os.path.realpath(match.group(1)))
        trace.unlink()
    return sorted(set(found))


def build_rust_witnesses(out: Path, source: Path, cargo: str, env: dict, commands: list, run_logged) -> dict:
    """Compile the owner dedicated Rust test binary of the candidate tree, linked and dynamic."""
    binaries = {}
    for route, features in (("rust_linked", []), ("rust_dynamic", ["--no-default-features", "--features", "dynamic"])):
        target = out / f"rust-target-{route.removeprefix('rust_')}"
        receipt = run_logged(out, f"build-witness-{route}", [
            cargo, "test", "--offline", "--locked", "--release", "--no-run", "--test", "dedicated",
            "--message-format", "json", *features],
            {**env, "CARGO_TARGET_DIR": str(target), "CARGO_BUILD_JOBS": "2"}, cwd=source / "bindings/rust/n4m")
        commands.append(receipt)
        if receipt["exit"]:
            raise SystemExit(f"Rust witness build failed; see {receipt['stderr']['path']}")
        log = (out / receipt["stdout"]["path"]).read_text()
        binaries[route] = Path(next(
            row["executable"] for row in map(json.loads, log.splitlines())
            if row.get("executable") and row.get("target", {}).get("name") == "dedicated"))
    return binaries


def run_witnesses(out: Path, args, env: dict, commands: list, run_logged, store, compare, sha256,
                  builds: dict, octave_package: Path, rust: dict, methods=None) -> dict:
    """Return the witness scenario rows, cells and per-process library identities.

    ``methods`` restricts the replay to these WITNESSES keys (default: all).
    """
    source = args.methods_source
    bins = out / "witness-bin"
    bins.mkdir()
    traces = out / "ld-trace"
    traces.mkdir()
    scenario_rows, cells, identities = [], [], []
    sources = {}

    def launch(name: str, command: list[str], extra: dict, cwd: Path | None = None) -> tuple[dict, str, list]:
        trace = traces / name
        receipt = run_logged(out, name, command, {**env, **extra, "LD_DEBUG": "libs",
                                                  "LD_DEBUG_OUTPUT": str(trace)}, cwd=cwd or source)
        commands.append(receipt)
        return receipt, (out / receipt["stdout"]["path"]).read_text(), ld_libraries(trace)

    for method, (key, fixture, native_source, prefix, rust_test, method_builds) in WITNESSES.items():
        if methods is not None and method not in methods:
            continue
        fixture_path = source / fixture if fixture else None
        for path in filter(None, (fixture_path, source / native_source)):
            sources[str(path.relative_to(source))] = sha256(path)
        for build_name in method_builds:
            build = builds[build_name]
            library = Path(build["path"])
            lib_dir = str(library.parent)
            binary = bins / f"{build_name}-{key}"
            flags, run_args = [], [str(fixture_path)] if fixture_path else []
            native_args = run_args
            if key == "hdbscan":
                flags = ["-DN4M_BINDING_WITNESS", f'-DN4M_PARITY_FIXTURE_DIR="{fixture_path.parent}"']
                native_args = []  # the witness reads the fixture directory compiled in
            compiled = run_logged(out, f"compile-witness-{build_name}-{key}", [
                env.get("CXX", "c++"), "-std=c++17", "-I", str(source / "cpp/include"),
                "-I", build["generated"], *flags, str(source / native_source), str(library), "-o", str(binary)],
                env)
            commands.append(compiled)
            if compiled["exit"]:
                raise SystemExit(f"Witness compile failed for {method} ({build_name})")
            native_env = {"LD_LIBRARY_PATH": f"{lib_dir}:{env['LD_LIBRARY_PATH']}"}
            receipt, stdout, loaded = launch(f"witness-{build_name}-{key}-native", [str(binary), *native_args],
                                             native_env)
            identities.append({"build": build_name, "method": method, "route": "native_c_abi", "loaded": loaded,
                               "binary": {"path": str(binary), "sha256": sha256(binary)}})
            if receipt["exit"]:
                raise SystemExit(f"Native witness failed for {method} ({build_name})")
            native_rows = canonical_rows(parse_rows(stdout, prefix), prefix)

            preload = {"LD_PRELOAD": str(library)}
            # Runtime-loading routes read either variable; both name this build.
            selected = {"N4M_LIB_PATH": str(library), "N4M_LIBRARY_PATH": str(library)}
            r_driver = source / DRIVER_DIR / f"{key}.R"
            fixture_arg = f"'{fixture_path}'" if fixture_path else ""
            routes = {
                "python": ([args.python, str(DRIVERS / "replay_witness.py"), key, *run_args],
                           {**selected, "LD_LIBRARY_PATH": f"{lib_dir}:{env['LD_LIBRARY_PATH']}"}),
                "r": (["Rscript", "--vanilla", str(r_driver), *run_args], preload),
                "octave": (["octave-cli", "--quiet", "--norc", "--eval",
                            f"addpath('{source / DRIVER_DIR}'); {key}_route({fixture_arg});"],
                           {**preload, "OCTAVE_PATH": str(octave_package)}),
                "js_wasm": ([args.node, str(DRIVERS / "replay_witness.mjs"), str(build["wasm_dist"] / "index.js"),
                             key, *run_args], {}),
                "rust_linked": ([str(rust["rust_linked"]), "--exact", rust_test, "--nocapture",
                                 "--test-threads=1"], preload),
                "rust_dynamic": ([str(rust["rust_dynamic"]), "--exact", rust_test, "--nocapture",
                                  "--test-threads=1"], selected),
            }
            host_rows = {}
            route_receipts = {}
            for route, (command, extra) in routes.items():
                receipt, stdout, loaded = launch(f"witness-{build_name}-{key}-{route}", command, extra)
                route_receipts[route] = receipt
                # The Rust test harness prints the marker after its "test NAME ... " prefix.
                marker = f"N4M_DEDICATED_RUNTIME {route}" in stdout
                entry = {"build": build_name, "method": method, "route": route, "loaded": loaded,
                         "runtime_marker": marker, "exit": receipt["exit"]}
                if route == "js_wasm":
                    entry["revision"] = next((line.split()[1] for line in stdout.splitlines()
                                              if line.startswith("N4M_REPLAY_LIBRARY ")), None)
                identities.append(entry)
                try:
                    host_rows[route] = (canonical_rows(parse_rows(stdout, prefix), prefix)
                                        if receipt["exit"] == 0 and marker else None)
                except ValueError as error:
                    host_rows[route] = None
                    entry["parse_error"] = str(error)

            for case, native in native_rows.items():
                refusal = case == BACKEND_OFF
                scenario_id = f"witness/{method}/{build_name}/{case}"
                row = {"id": scenario_id, "method": method, "build": build_name,
                       "description": f"Dedicated native witness {key} case {case}",
                       "tolerance": {"rtol": 0.0, "atol": 0.0}, "expected_refusal": refusal,
                       "inputs": {}, "inputs_embedded_in": {
                           "native": native_source, **({"fixture": fixture} if fixture else {})},
                       "native": {"symbol": f"{native_source} (standalone C++ witness)",
                                  "executable": str(binary), "library": build["sha256"]}}
                if refusal:
                    row["native"].update(status="refused", message="optional backend not compiled in this build")
                else:
                    row["native"].update(status="ok", output=store(out, native["values"]))
                    if "canonicalization" in native:
                        row["native"].update(raw_output=store(out, native["raw_values"]),
                                             canonicalization=native["canonicalization"])
                scenario_rows.append(row)
                for route in routes:
                    rows = host_rows[route]
                    cell = {"scenario_id": scenario_id, "method": method, "route": route, "build": build_name}
                    refusal_limit = API_LIMITS.get((method, route, build_name, None))
                    if rows is None and refusal_limit and route_receipts[route]["exit"]:
                        stderr = (out / route_receipts[route]["stderr"]["path"]).read_text().strip().splitlines()
                        cell.update(status="refused", message=next(
                            (line for line in reversed(stderr) if "Error" in line), stderr[-1] if stderr else ""),
                            api_limit=refusal_limit[1])
                        route_receipts[route]["api_limit"] = refusal_limit[1]
                    elif rows is None:
                        cell.update(status="fail", message="route did not complete; see its log")
                    elif case not in rows:
                        cell.update(status="missing")
                    elif refusal:
                        cell.update(status="refused", message="optional backend not compiled in this build",
                                    exact_row_match=rows[case]["parsed"] == native["parsed"])
                    elif not rows[case].get("canonicalization", {"valid": True})["valid"]:
                        cell.update(status="fail", raw_output=store(out, rows[case]["raw_values"]),
                                    canonicalization=rows[case]["canonicalization"],
                                    message="row is not a valid layout of the canonical form")
                    else:
                        result = rows[case]
                        if "canonicalization" in result:
                            cell.update(raw_output=store(out, result["raw_values"]),
                                        canonicalization=result["canonicalization"])
                        cell.update(status="ok", output=store(out, result["values"]),
                                    exact_row_match=result["parsed"] == native["parsed"],
                                    vs_native=compare(result["values"], native["values"], 0.0, 0.0))
                        if not cell["exact_row_match"] and result["values"].shape == native["values"].shape:
                            left, right = result["values"].ravel(), native["values"].ravel()
                            differs = np.flatnonzero(left.view("<u8") != right.view("<u8"))
                            cell["differing_positions"] = differs.tolist()
                            limit = API_LIMITS.get((method, route, build_name, case))
                            runtime = RUNTIME_LIMITS.get((method, route, build_name))
                            if limit and set(differs.tolist()) <= set(limit[0]):
                                cell["api_limit"] = limit[1]
                            elif runtime and set(differs.tolist()) <= set(runtime[0]):
                                cell["runtime_limit"] = runtime[1]
                    extra_rows = sorted(set(rows or {}) - set(native_rows))
                    if extra_rows:
                        cell["unexpected_rows"] = extra_rows
                    cells.append(cell)
    return {"sources": sources, "scenarios": scenario_rows, "cells": cells, "identities": identities}


def canonicalization_errors(label: str, entry: dict, load) -> list[str]:
    """Recompute a stored canonical output from the stored raw row (receipts with the field)."""
    check = entry.get("canonicalization")
    if check is None:
        return []
    values, again = CANONICAL_FORMS[check["form"]](load(entry["raw_output"]))
    errors = [] if again == check else [f"{label}: canonicalization check differs"]
    if "output" in entry and not np.array_equal(
            np.atleast_2d(values).view("<u8"), np.atleast_2d(load(entry["output"])).view("<u8")):
        errors.append(f"{label}: canonical output differs from its raw row")
    return errors


def identity_errors(witness: dict, builds: dict) -> list[str]:
    errors = []
    for entry in witness["identities"]:
        build = builds[entry["build"]]
        label = f"witness {entry['build']} {entry['method']} {entry['route']}"
        if entry["route"] == "js_wasm":
            if entry.get("revision") != build["git_revision"]:
                errors.append(f"{label}: WASM revision differs")
        elif not entry["loaded"]:
            errors.append(f"{label}: no libn4m image initialised")
        elif entry["loaded"] != [build["path"]]:
            errors.append(f"{label}: initialised {entry['loaded']}")
        if entry["route"] != "native_c_abi" and not entry.get("runtime_marker"):
            errors.append(f"{label}: runtime marker missing (exit {entry.get('exit')})")
    return errors
