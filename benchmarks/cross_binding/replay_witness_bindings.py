# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay dedicated native witnesses through working-tree Python and npm bindings.

A binding-only change (no native rebuild) is measured against frozen candidate
assets. For the selected witnesses of ``matched_witness_replays`` the script
compiles each standalone C++ witness against the frozen portable and
analysis-all libraries. It runs the Python route from ``--python-src`` and the
npm route from TypeScript compiled out of ``--js-source``, staged with each
build's frozen WASM. The R, Octave and Rust routes reuse a verified
matched-hosts run's prebuilt artifacts (``--baseline-run``) or build the Rust
drivers against the candidate with a supplied ``--octave-package``.
Every row is compared exactly with the C++ row of its build,
in the same canonical form and with the same outcome rules as the matched-hosts
receipt.

    python -m benchmarks.cross_binding.replay_witness_bindings --out DIR \\
        --methods-source FROZEN_TREE --revision SHA --library PORTABLE_SO \\
        --analysis-library ANALYSIS_SO --baseline-run RUN_DIR --r-library DIR \\
        --reference-r ENV --node NODE --tsc TSC_JS \\
        [--python-src bindings/python/src] [--js-source bindings/js] \\
        [--method model_selection.fanova --method model_selection.mixed_effects]

    python -m benchmarks.cross_binding.replay_witness_bindings --verify DIR
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from benchmarks.cross_binding import matched_witness_replays as replays
from benchmarks.cross_binding import run_matched_diagnostic_hosts as hosts

ARTIFACT = "witness-binding-replay-v1.json"
SCHEMA = "nirs4all-methods.witness-binding-replay.v1"
DEFAULT_METHODS = ("model_selection.fanova", "model_selection.mixed_effects")


def stage_js(out: Path, args, env: dict, commands: list) -> Path:
    """Compile the working-tree npm API once (tsc, as ``npm run build``)."""
    compiled = out / "js-compiled"
    receipt = hosts.run_logged(out, "build-js", [args.node, str(args.tsc), "-p", str(args.js_source),
                                                 "--outDir", str(compiled)], env)
    commands.append(receipt)
    if receipt["exit"]:
        raise SystemExit("TypeScript build failed; see logs/build-js.stderr.log")
    return compiled


def stage_wasm(out: Path, compiled: Path, source: Path, preset: str) -> Path:
    """Working-tree JS API with the frozen WASM of ``preset`` (as ``npm run stage:wasm``)."""
    dist = out / f"js-dist-{preset}"
    shutil.copytree(compiled, dist)
    for file in ("n4m.js", "n4m.wasm"):
        shutil.copyfile(source / "build" / preset / "bindings/js" / file, dist / file)
    return dist


def run(args) -> int:
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = args.methods_source.resolve()
    if hosts.git(source, "rev-parse", "HEAD") != args.revision or hosts.git(source, "status", "--porcelain"):
        raise SystemExit("--methods-source must be the clean candidate revision")
    if args.baseline_run:
        baseline = args.baseline_run.resolve()
        baseline_receipt = json.loads((baseline / hosts.ARTIFACT).read_text())
        if hosts.verification_errors(baseline, baseline_receipt):
            raise SystemExit(f"{baseline} does not verify")
        rust = {}
        for route, ref in baseline_receipt["witness"]["rust_tests"].items():
            if hosts.sha256(Path(ref["path"])) != ref["sha256"]:
                raise SystemExit(f"Baseline {route} witness binary changed")
            rust[route] = Path(ref["path"])
        octave_package = baseline / "octave-package"
        host_setup = {"path": str(baseline), "artifact_sha256": hosts.sha256(baseline / hosts.ARTIFACT),
                      "reused": ["octave-package", "rust witness test binaries"]}
    else:
        octave_package = args.octave_package.resolve(strict=True)
        host_setup = {"octave_package": str(octave_package), "rust": "built from candidate source"}
    library, analysis = args.library.resolve(), args.analysis_library.resolve()
    reference_r = args.reference_r.resolve()
    python_src = args.python_src.resolve()
    env = {
        **os.environ,
        "N4M_LIB_PATH": str(library), "N4M_LIBRARY_PATH": str(library), "N4M_LIB_DIR": str(library.parent),
        "N4M_INCLUDE_DIR": str(source / "cpp/include"),
        "N4M_GENERATED_DIR": str(library.parents[2] / "generated"),
        "LD_LIBRARY_PATH": f"{library.parent}:{reference_r / 'lib'}", "R_LIBS": str(args.r_library.resolve()),
        "OCTAVE_HOME": str(reference_r), "OCTAVE_PATH": str(octave_package), "CC": "/usr/bin/gcc",
        "CXX": "/usr/bin/g++", "PYTHONPATH": str(python_src),
        "PATH": f"{reference_r / 'bin'}:{Path(args.node).parent}:{os.environ['PATH']}",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
    }
    commands: list[dict] = []
    if not args.baseline_run:
        rust = replays.build_rust_witnesses(out, source, args.cargo, env, commands, hosts.run_logged)
    compiled = stage_js(out, args, env, commands)
    builds = {}
    for name, lib, preset, expected in (("portable", library, args.wasm_preset, args.library_sha256),
                                         ("analysis", analysis, args.analysis_wasm_preset,
                                          args.analysis_library_sha256)):
        build = {**hosts.build_identity(lib, env), "generated": str(lib.parents[2] / "generated"),
                 "wasm_preset": preset, "wasm_dist": stage_wasm(out, compiled, source, preset)}
        if build["git_revision"] != args.revision or (expected and build["sha256"] != expected):
            raise SystemExit(f"{lib} is not the expected {name} build of {args.revision}")
        build["wasm_sha256"] = hosts.sha256(build["wasm_dist"] / "n4m.wasm")
        builds[name] = build
    module = subprocess.run([args.python, "-c", "import n4m; print(n4m.__file__)"], env=env,
                            capture_output=True, text=True, check=True).stdout.strip()
    if not Path(module).is_relative_to(python_src):
        raise SystemExit(f"Python route imports {module}, not --python-src")

    replay = replays.run_witnesses(out, args, env, commands, hosts.run_logged, hosts.store, hosts.compare,
                                   hosts.sha256, builds, octave_package, rust, methods=set(args.method))
    for cell in replay["cells"]:
        row = next(r for r in replay["scenarios"] if r["id"] == cell["scenario_id"])
        cell["outcome"] = hosts.outcome(cell, row["native"], row["expected_refusal"])

    def tree_state(tree: Path, paths: list[str]) -> dict:
        return {"revision": hosts.git(tree, "rev-parse", "HEAD"),
                "dirty": bool(hosts.git(tree, "status", "--porcelain", "--", *paths))}

    binding_tree = Path(hosts.git(python_src, "rev-parse", "--show-toplevel"))
    receipt = {
        "schema": SCHEMA,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "candidate": {"revision": args.revision, "source": str(source)},
        "bindings": {"tree": str(binding_tree), **tree_state(binding_tree, ["bindings/python", "bindings/js"]),
                     "python_module": module, "js_source": str(args.js_source.resolve()),
                     "files": {rel: hosts.sha256(binding_tree / rel) for rel in (
                         "bindings/python/src/n4m/component_analysis.py",
                         "bindings/js/src/componentAnalysis.ts")}},
        "driver_source": {**tree_state(hosts.REPO, ["benchmarks/cross_binding"]),
                          "files": {str(p.relative_to(hosts.REPO)): hosts.sha256(p) for p in (
                              Path(__file__), replays.DRIVERS / "replay_witness.py",
                              replays.DRIVERS / "replay_witness.mjs",
                              hosts.REPO / "benchmarks/cross_binding/matched_witness_replays.py")}},
        **({"baseline_run": host_setup} if args.baseline_run else {"host_setup": host_setup}),
        "builds": {name: {k: (str(v) if isinstance(v, Path) else v) for k, v in b.items()}
                   for name, b in builds.items()},
        "tools": {"python": sys.version.split()[0],
                  "node": subprocess.run([args.node, "--version"], capture_output=True, text=True, check=False).stdout.strip()},
        "commands": commands,
        "methods": sorted(args.method),
        "witness": {"sources": replay["sources"], "identities": replay["identities"],
                    "identity_errors": replays.identity_errors(replay, builds),
                    "runtime_limits": {" | ".join(key): {"positions": list(value[0]), "reason": value[1]}
                                       for key, value in replays.RUNTIME_LIMITS.items()}},
        "scenarios": replay["scenarios"],
        "cells": replay["cells"],
    }
    receipt["summary"] = summarize(receipt)
    (out / ARTIFACT).write_text(json.dumps(receipt, indent=1, allow_nan=True) + "\n")
    print(json.dumps(receipt["summary"], indent=1))
    return 0 if not receipt["summary"]["errors"] else 1


def summarize(receipt: dict) -> dict:
    errors = list(receipt["witness"]["identity_errors"])
    errors += [f"{c['name']}: exit {c['exit']}" for c in receipt["commands"] if c["exit"] and not c.get("api_limit")]
    for row in receipt["scenarios"]:
        if not row["native"].get("canonicalization", {"valid": True})["valid"]:
            errors.append(f"{row['id']}: standalone C++ row is not a valid layout of its canonical form")
    counts: dict = {}
    for cell in receipt["cells"]:
        entry = counts.setdefault(cell["method"], {}).setdefault(cell["build"], {}).setdefault(cell["route"], {})
        entry[cell["outcome"]] = entry.get(cell["outcome"], 0) + 1
        if cell["outcome"] == "fail":
            errors.append(f"{cell['scenario_id']} {cell['route']}: {cell['status']}")
    return {"scenarios": len(receipt["scenarios"]), "cells": len(receipt["cells"]), "outcomes": counts,
            "errors": errors}


def verification_errors(root: Path, receipt: dict) -> list[str]:
    """Recompute the dedicated comparisons and validate the claimed binding coverage."""
    if receipt["schema"] != SCHEMA:
        raise ValueError("Unexpected witness replay schema")
    errors = []
    load = lambda ref: hosts.load(root, ref)
    for command in receipt["commands"]:
        for key in ("stdout", "stderr"):
            if hosts.sha256(root / command[key]["path"]) != command[key]["sha256"]:
                errors.append(f"{command['name']}: {key} log digest differs")
    rows = {row["id"]: row for row in receipt["scenarios"]}
    expected_cells = {(identifier, route) for identifier in rows for route in hosts.ROUTES}
    actual_cells = {(cell["scenario_id"], cell["route"]) for cell in receipt["cells"]}
    if len(rows) != len(receipt["scenarios"]) or len(actual_cells) != len(receipt["cells"]) or actual_cells != expected_cells:
        errors.append("Dedicated witness cases and binding routes are incomplete or duplicated")
    if any(build["git_revision"] != receipt["candidate"]["revision"] for build in receipt["builds"].values()):
        errors.append("Dedicated witness build revisions differ")
    if replays.identity_errors(receipt["witness"], receipt["builds"]) != receipt["witness"]["identity_errors"]:
        errors.append("Dedicated witness runtime identity checks differ")
    for row in receipt["scenarios"]:
        errors += replays.canonicalization_errors(row["id"], row["native"], load)
    for cell in receipt["cells"]:
        row, label = rows[cell["scenario_id"]], f"{cell['scenario_id']} {cell['route']}"
        errors += replays.canonicalization_errors(label, cell, load)
        if "vs_native" in cell and hosts.compare(load(cell["output"]), load(row["native"]["output"]),
                                                 0.0, 0.0) != cell["vs_native"]:
            errors.append(f"{label}: vs-native recomputation differs")
        if hosts.outcome(cell, row["native"], row["expected_refusal"]) != cell["outcome"]:
            errors.append(f"{label}: outcome differs")
    if summarize(receipt) != receipt["summary"]:
        errors.append("summary recomputation differs")
    return errors + receipt["summary"]["errors"]


def verify(root: Path) -> int:
    receipt = json.loads((root / ARTIFACT).read_text())
    errors = verification_errors(root, receipt)
    print(json.dumps({"verified": not errors, "errors": errors[:20], "cells": len(receipt["cells"]),
                      "recorded_errors": receipt["summary"]["errors"]}, indent=1))
    return 0 if not errors else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--methods-source", type=Path, help="clean frozen candidate tree (drivers, WASM builds)")
    parser.add_argument("--revision")
    parser.add_argument("--library", type=Path, help="frozen portable libn4m")
    parser.add_argument("--library-sha256")
    parser.add_argument("--analysis-library", type=Path, help="frozen analysis-all libn4m")
    parser.add_argument("--analysis-library-sha256")
    parser.add_argument("--wasm-preset", default="emscripten")
    parser.add_argument("--analysis-wasm-preset", default="emscripten-analysis")
    host = parser.add_mutually_exclusive_group()
    host.add_argument("--baseline-run", type=Path, help="verified matched-hosts run with Octave/Rust artifacts")
    host.add_argument("--octave-package", type=Path, help="compiled Octave package; build the Rust witnesses for this run")
    parser.add_argument("--r-library", type=Path)
    parser.add_argument("--reference-r", type=Path, help="conda prefix providing R and octave-cli")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--python-src", type=Path, default=hosts.REPO / "bindings/python/src")
    parser.add_argument("--js-source", type=Path, default=hosts.REPO / "bindings/js")
    parser.add_argument("--node", default="node")
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--tsc", type=Path, help="TypeScript compiler entry (typescript/bin/tsc)")
    parser.add_argument("--method", action="append", choices=sorted(replays.WITNESSES))
    args = parser.parse_args()
    if args.verify:
        return verify(args.verify.resolve())
    if not (args.baseline_run or args.octave_package):
        parser.error("Provide --baseline-run or --octave-package when running witnesses")
    args.method = args.method or list(DEFAULT_METHODS)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
