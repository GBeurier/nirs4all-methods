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
API_LIMITS = {
    ("model_selection.fanova", "python", "analysis", "interaction"): ((8, 9), (
        "The Python fANOVA result lists interactions for i < j only (n4m.component_analysis, "
        "component_analysis.py:331-333); the native pair array also holds the mirrored (1, 0) cell.")),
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
                  builds: dict, octave_package: Path, rust: dict) -> dict:
    """Return the witness scenario rows, cells and per-process library identities."""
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
            native_rows = parse_rows(stdout, prefix)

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
                    host_rows[route] = parse_rows(stdout, prefix) if receipt["exit"] == 0 and marker else None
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
                    else:
                        result = rows[case]
                        cell.update(status="ok", output=store(out, result["values"]),
                                    exact_row_match=result["parsed"] == native["parsed"],
                                    vs_native=compare(result["values"], native["values"], 0.0, 0.0))
                        if not cell["exact_row_match"] and result["values"].shape == native["values"].shape:
                            left, right = result["values"].ravel(), native["values"].ravel()
                            differs = np.flatnonzero(left.view("<u8") != right.view("<u8"))
                            cell["differing_positions"] = differs.tolist()
                            limit = API_LIMITS.get((method, route, build_name, case))
                            if limit and set(differs.tolist()) <= set(limit[0]):
                                cell["api_limit"] = limit[1]
                    extra_rows = sorted(set(rows or {}) - set(native_rows))
                    if extra_rows:
                        cell["unexpected_rows"] = extra_rows
                    cells.append(cell)
    return {"sources": sources, "scenarios": scenario_rows, "cells": cells, "identities": identities}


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
