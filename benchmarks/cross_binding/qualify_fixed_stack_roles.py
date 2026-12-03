"""Qualify the two fixed stack recipes through all six public host routes."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from benchmarks.cross_binding.qualify_binding_roles import (
    DRIVERS,
    ROOT,
    artifact,
    capture,
    linked_library,
    run_route,
    verify_artifact,
    wasm_runtime,
)
from benchmarks.cross_binding.qualify_predict import digest

ARTIFACT = "fixed-stack-roles-evidence-v1.json"
STACKS = {
    "moment_stack": ("models.ensembles.moment_stack", "portable_fixed_ridge_pls_roles_v1"),
    "linear_ridge_stack": ("aom_pop.linear_ridge_stack", "portable_fixed_views_roles_v1"),
}
ROUTES = ("python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic")
OUTPUTS = ("oof_predictions", "base_predictions", "predictions")
PYTHON_TEST = "bindings/python/tests/test_catalog_aom_profiles.py"


def fixture(profile: str) -> Path:
    return ROOT / "parity" / "fixtures" / f"{profile}_fixed_roles_v1.json"


def witnesses(profile: str, rust: dict[str, Path]) -> dict[str, list[str]]:
    case_path = fixture(profile)
    return {
        "python": [
            sys.executable, "-m", "pytest", "-q", "-s",
            f"{PYTHON_TEST}::test_fixed_stack_roles_portable_recipes[{profile}]",
        ],
        "r": ["Rscript", "--vanilla", str(DRIVERS / "fixed_stack_roles.R"), str(case_path)],
        "js_wasm": ["node", "bindings/js/test/run_fixed_stack_roles.mjs", str(case_path)],
        "octave": [
            "octave-cli", "--quiet", "--norc", "--eval",
            f"addpath('{DRIVERS}'); fixed_stack_roles('{case_path}');",
        ],
        **{
            route: [str(binary), "--exact", f"{profile}_fixed_roles", "--nocapture"]
            for route, binary in rust.items()
        },
    }


def measurements(log: str, profile: str, route: str) -> dict[str, float]:
    output = {}
    case = json.loads(fixture(profile).read_bytes())
    for name in OUTPUTS:
        values = re.findall(rf"^{route} {name} ([0-9.eE+-]+)$", log, re.MULTILINE)
        if len(values) != 1:
            raise ValueError(f"{profile}/{route}: missing or duplicate {name} measurement")
        value = float(values[0])
        reference = case[name]
        flat = (item for row in reference for item in row) if name != "predictions" else reference
        if not 0 <= value <= 2e-8 * (1 + max(map(abs, flat))):
            raise ValueError(f"{profile}/{route}: {name} differs from the frozen reference")
        output[name] = value
    if route.startswith("rust_") and not re.search(
        rf"^test {profile}_fixed_roles \.\.\. ok$", log, re.MULTILINE
    ):
        raise ValueError(f"{profile}/{route}: Cargo witness did not execute")
    if route == "python" and not re.search(r"^1 passed", log, re.MULTILINE):
        raise ValueError(f"{profile}/{route}: pytest witness did not execute")
    return output


def verify(directory: Path, revision: str, portable_sha: str | None) -> tuple[dict, list[str]]:
    try:
        raw = (directory / ARTIFACT).read_bytes()
        data = json.loads(raw)
        if (data["schema_version"] != 1 or data["release_sha"] != revision
                or data["source_dirty"] is not False or not portable_sha
                or data["native"]["sha256"] != portable_sha):
            raise ValueError("Fixed stack receipt has an unexpected source or native revision")
        native = verify_artifact(directory, data["native"])
        if revision.encode() not in native.read_bytes():
            raise ValueError("Fixed stack native revision is missing from the bound library")
        if data["wasm_runtime"]["revision"] != revision or revision.encode() not in (
            verify_artifact(directory, data["wasm"]).read_bytes()
        ):
            raise ValueError("Fixed stack WASM revision differs")
        if set(data["routes"]) != {"r", "octave", "rust_linked", "rust_dynamic"}:
            raise ValueError("Unexpected fixed stack host runtime inventory")
        for route, runtime in data["routes"].items():
            verify_artifact(directory, runtime["artifact"])
            if route != "rust_dynamic":
                verify_artifact(directory, runtime["dependency"])
                if runtime["dependency"]["sha256"] != portable_sha:
                    raise ValueError(f"{route} fixed stack host used a different Methods binary")
        if set(data["fixtures"]) != set(STACKS):
            raise ValueError("Unexpected fixed stack fixture inventory")
        for profile in STACKS:
            if verify_artifact(directory, data["fixtures"][profile]).read_bytes() != fixture(profile).read_bytes():
                raise ValueError(f"{profile} fixed stack fixture differs from the published bytes")
        seen = set()
        for cell in data["cells"]:
            profile, route = cell["recipe"], cell["route"]
            method, profile_id = STACKS[profile]
            if ((profile, route) in seen or route not in ROUTES or cell["status"] != "pass"
                    or cell["method_id"] != method or cell["profile_id"] != profile_id
                    or cell["run"]["exit"] != 0):
                raise ValueError("Invalid or duplicate fixed stack measured route")
            seen.add((profile, route))
            verify_artifact(directory, cell["run"]["stderr"])
            log = verify_artifact(directory, cell["run"]["log"]).read_text(encoding="utf-8")
            if measurements(log, profile, route) != cell["max_absolute_differences"]:
                raise ValueError(f"{profile}/{route}: fixed stack numerical record differs from process output")
        if seen != {(profile, route) for profile in STACKS for route in ROUTES}:
            raise ValueError("Incomplete fixed stack profile cross-host evidence")
        return {"sha256": digest(raw), "cell_count": len(seen), "status": "checked"}, []
    except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
        return {}, [str(error)]


def main() -> int:
    import ctypes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--runtime-revision", required=True)
    parser.add_argument("--octave-package", type=Path, required=True)
    parser.add_argument("--rust-linked", type=Path, required=True)
    parser.add_argument("--rust-dynamic", type=Path, required=True)
    args = parser.parse_args()
    revision = args.runtime_revision
    out, native = args.out.resolve(), args.native.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / ARTIFACT).exists():
        raise FileExistsError(out / ARTIFACT)
    runtime = ctypes.CDLL(str(native))
    runtime.n4m_get_git_revision.restype = ctypes.c_char_p
    if (capture(["git", "rev-parse", "HEAD"]) != revision
            or capture(["git", "status", "--porcelain"])
            or runtime.n4m_get_git_revision().decode() != revision):
        parser.error("Use a clean worktree and a native build stamped with the requested revision")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(ROOT / "bindings/python/src"), str(ROOT))),
        "N4M_LIB_PATH": str(native),
        "N4M_LIBRARY_PATH": str(native),
        "LD_LIBRARY_PATH": str(native.parent) + os.pathsep + os.environ.get("LD_LIBRARY_PATH", ""),
        "OCTAVE_PATH": str(args.octave_package.resolve()),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    wasm = wasm_runtime(env)
    if wasm["revision"] != revision:
        raise ValueError("Fixed stack WASM and native revisions differ")
    rust = {"rust_linked": args.rust_linked.resolve(), "rust_dynamic": args.rust_dynamic.resolve()}
    host_binaries = {
        "r": Path(capture([
            "Rscript", "--vanilla", "-e",
            'library(n4m); cat(getLoadedDLLs()[["n4m"]][["path"]])',
        ], env)),
        "octave": Path(capture([
            "octave-cli", "--quiet", "--norc", "--eval",
            "printf('%s', which('n4m.n4m_procedure_mex'));",
        ], env)),
        **rust,
    }
    routes = {
        route: {
            "artifact": artifact(out, binary),
            **({"dependency": linked_library(out, binary, env)} if route != "rust_dynamic" else {}),
        }
        for route, binary in host_binaries.items()
    }
    native_ref = artifact(out, native)
    if any(r["dependency"]["sha256"] != native_ref["sha256"]
           for r in routes.values() if "dependency" in r):
        raise ValueError("A fixed stack host resolves a different Methods binary")
    cells = []
    for profile, (method, profile_id) in STACKS.items():
        for route, command in witnesses(profile, rust).items():
            run, stdout = run_route(out, f"{profile}-{route}", command, env)
            if run["exit"] != 0:
                raise RuntimeError(f"{profile}/{route}: witness failed; see retained process logs")
            cells.append({
                "recipe": profile, "method_id": method, "profile_id": profile_id,
                "route": route, "status": "pass", "run": run,
                "max_absolute_differences": measurements(stdout, profile, route),
            })
    receipt = {
        "schema_version": 1, "release_sha": revision, "source_dirty": False,
        "native": native_ref, "wasm_runtime": wasm,
        "wasm": artifact(out, ROOT / "bindings/js/dist/n4m.wasm"),
        "routes": routes,
        "fixtures": {profile: artifact(out, fixture(profile)) for profile in STACKS},
        "cells": cells,
    }
    (out / ARTIFACT).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
