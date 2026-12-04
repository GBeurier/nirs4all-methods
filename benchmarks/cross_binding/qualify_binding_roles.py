"""Generate fresh generic-role parity evidence from the public host bindings."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).parent / "qualification_drivers"
sys.path.insert(0, str(ROOT / "catalog/scripts"))
from catalog_loader import load_methods


def artifact(root: Path, path: Path) -> dict:
    payload = path.read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    relative = Path("payloads") / sha256 / path.name
    target = root / relative
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    return {"path": relative.as_posix(), "sha256": sha256}


def capture(command: list[str], env: dict | None = None) -> str:
    return subprocess.check_output(
        command, cwd=ROOT, env=env, text=True, timeout=30
    ).strip()


def run_route(out: Path, name: str, command: list[str], env: dict) -> tuple[dict, str]:
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    # Keep path components portable while preserving the original test ID in the receipt.
    filename = quote(name, safe="")
    log = out / f"{filename}.log"
    log.write_text(result.stdout, encoding="utf-8")
    stderr = out / f"{filename}.stderr.log"
    stderr.write_text(result.stderr, encoding="utf-8")
    return {
        "command": command,
        "log": artifact(out, log),
        "stderr": artifact(out, stderr),
        "exit": result.returncode,
    }, result.stdout


def numeric_operand(operand: dict) -> dict:
    return {
        **operand,
        "actual": list(map(float, operand["actual"])),
        "reference": list(map(float, operand["reference"])),
        "max_scaled_error": float(operand["max_scaled_error"]),
        "tolerance": float(operand["tolerance"]),
    }


def json_lines(stdout: str) -> list[dict]:
    rows = [
        json.loads(line)
        for line in stdout.splitlines()
        if line.startswith('{"method_id":')
    ]
    for row in rows:
        if "operands" in row:
            row["operands"] = [numeric_operand(operand) for operand in row["operands"]]
    return rows


def rust_lines(stdout: str) -> list[dict]:
    rows = []
    operands = []
    for line in stdout.splitlines():
        if line.startswith("BINDING_ROLE_OPERAND "):
            operands.append(json.loads(line.removeprefix("BINDING_ROLE_OPERAND ")))
        if line.startswith("BINDING_ROLE_PASS "):
            _, method, operation = line.split()
            rows.append(
                {
                    "method_id": method,
                    "operation": operation,
                    "status": "pass",
                    "operands": operands,
                }
            )
            operands = []
    if operands:
        raise ValueError("Incomplete Rust operand transcript")
    return rows


def r_results(stdout: str) -> list[dict]:
    prefixes = {
        "Python N4ME state predicts identically in R: ": "replay",
        "R fit reproduces the Python fit: ": "fit",
        "R procedure reproduces the Python run: ": "run",
    }
    cells = []
    data = json.loads(stdout)
    operands = {}
    for item in data["operands"]:
        key = (item["method_id"], item["operation"])
        operands.setdefault(key, []).append(numeric_operand(item["operand"]))
    for test in data["tests"]:
        for prefix, operation in prefixes.items():
            if test["test"].startswith(prefix) and not test["skipped"]:
                cells.append(
                    {
                        "method_id": test["test"].removeprefix(prefix),
                        "operation": operation,
                        "status": "failure"
                        if test["failed"] or test["error"]
                        else "pass",
                        "assertions": test["nb"],
                        "operands": operands.get(
                            (test["test"].removeprefix(prefix), operation), []
                        ),
                    }
                )
    return cells


CONSUMER_DECODERS = {
    "js_wasm": json_lines,
    "r": r_results,
    "rust_linked": rust_lines,
    "rust_dynamic": rust_lines,
    "octave": json_lines,
}


def verify_artifact(root: Path, description: dict) -> Path:
    relative = Path(description["path"])
    sha256 = description["sha256"]
    if (
        relative.is_absolute()
        or len(relative.parts) != 3
        or relative.parts[:2] != ("payloads", sha256)
        or relative.name in {"", ".", ".."}
        or re.fullmatch(r"[a-f0-9]{64}", sha256) is None
    ):
        raise ValueError(f"Invalid binding evidence artifact path: {relative}")
    path = root / relative
    if path.resolve(strict=True) != path:
        raise ValueError(f"Binding evidence must not use symlinks: {relative}")
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Binding evidence artifact digest mismatch: {relative}")
    return path


def case_sha256(case: dict) -> str:
    encoded = json.dumps(case, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def expected_keys(fixture: dict) -> set[tuple[str, str, str]]:
    expected = set()
    for case in fixture["procedures"]:
        method_id = case["method_id"]
        expected.update(
            (method_id, route, "run") for route in ["python", *CONSUMER_DECODERS]
        )
    for case in fixture["cases"]:
        method_id = case["method_id"]
        serializable = case["n4me_base64"] is not None
        fit_and_replay = "fit_and_replay" if serializable else "fit"
        if "predict" in case or "predict_labels" in case:
            octave_operation = "terminal_fit"
        elif "transform" in case:
            octave_operation = "intermediate_fit_transform"
        else:
            octave_operation = "training_filter_ridge_prediction"
        expected.update((method_id, route, "fit") for route in ("python", "r"))
        if serializable:
            expected.add((method_id, "r", "replay"))
        expected.update(
            (method_id, route, fit_and_replay)
            for route in ("js_wasm", "rust_linked", "rust_dynamic")
        )
        expected.add((method_id, "octave", octave_operation))
    return expected


def verify_binding_roles(
    path: Path,
    revision: str,
    *,
    artifact_revision: str | None = None,
    native_sha256: str | None = None,
) -> dict:
    """Verify packages, case inventory and saved numeric/comparison transcripts."""
    root = path.parent.resolve()
    if path.is_symlink() or not path.is_file():
        raise ValueError("Binding qualification requires a regular report file")
    report = json.loads(path.read_text(encoding="utf-8"))
    native_revision = artifact_revision or revision
    if (
        report["schema_version"] != 1
        or report["profile"] != "generic_role_binding_parity_v1"
        or report["source_revision"] != revision
        or report["native"]["revision"] != native_revision
        or report["status"] != "pass"
    ):
        raise ValueError("Wrong or unsuccessful binding role qualification")
    if artifact_revision is None and report["source_status"]:
        raise ValueError("Binding qualification source had local changes")
    native_path = verify_artifact(root, report["native"])
    if native_revision.encode() not in native_path.read_bytes() or (
        native_sha256 is not None and report["native"]["sha256"] != native_sha256
    ):
        raise ValueError("Native binding library revision or release digest mismatch")
    fixture = json.loads(
        verify_artifact(root, report["reference"]["fixture"]).read_text()
    )
    verify_artifact(root, report["reference"]["r_fixture"])
    if fixture["abi"] != report["native"]["abi"]:
        raise ValueError("Fixture ABI differs from the native version")
    cases = {
        case["method_id"]: case
        for group in ("cases", "procedures")
        for case in fixture[group]
    }
    catalog = {method["method_id"]: method for method in load_methods()}
    if cases.keys() != {
        name for name, method in catalog.items() if method.get("estimator")
    }:
        raise ValueError(
            "Role fixture does not match the catalog generic-role method inventory"
        )
    if (
        len(fixture["cases"]) + len(fixture["procedures"]) != len(cases)
        or {item["method_id"] for item in report["dedicated_catalog_routes"]}
        != catalog.keys() - cases.keys()
    ):
        raise ValueError(
            "Duplicate fixture case or missing non-generic catalog evidence entry"
        )
    expected = expected_keys(fixture)
    recorded = set()
    by_route = {name: [] for name in ["python", *CONSUMER_DECODERS]}
    for cell in report["cells"]:
        key = (cell["method_id"], cell["route"], cell["operation"])
        if key in recorded or key not in expected:
            raise ValueError(f"Unexpected or duplicate binding cell: {key}")
        required_status = "baseline" if cell["route"] == "python" else "pass"
        if cell["status"] != required_status or cell[
            "reference_case_sha256"
        ] != case_sha256(cases[key[0]]):
            raise ValueError(f"Unsuccessful or mismatched binding cell: {key}")
        recorded.add(key)
        by_route[cell["route"]].append(cell)
    if expected != recorded or by_route.keys() != report["routes"].keys():
        raise ValueError("Generic binding role coverage is incomplete")
    for route, receipt in report["routes"].items():
        if receipt["exit"] != 0:
            raise ValueError(f"Failed binding route: {route}")
        log = verify_artifact(root, receipt["log"])
        verify_artifact(root, receipt["stderr"])
        runtime = receipt["runtime"]
        if not runtime.get("language"):
            raise ValueError(f"Missing language runtime for {route}")
        if route != "octave" and not runtime.get("package_version"):
            raise ValueError(f"Missing package version for {route}")
        if (
            route in {"r", "octave", "js_wasm"}
            and runtime["native_version"] != report["native"]["version"]
        ):
            raise ValueError(f"Native package version mismatch for {route}")
        if route == "python":
            continue
        artifacts = [verify_artifact(root, value) for value in receipt["artifacts"]]
        if not artifacts or receipt["runtime_revision"] != native_revision:
            raise ValueError(f"Unqualified package revision for {route}")
        if route == "js_wasm":
            by_name = {path.name: path for path in artifacts}
            if (
                not {"index.js", "n4m.js", "n4m.wasm"} <= by_name.keys()
                or report["native"]["abi"] != receipt["runtime"]["abi"]
                or receipt["runtime"]["revision"] != native_revision
                or native_revision.encode() not in by_name["n4m.wasm"].read_bytes()
            ):
                raise ValueError(
                    "WASM package is missing qualification artifacts or build revision"
                )
        if route in {"r", "rust_linked", "octave"}:
            libraries = receipt["linked_libraries"]
            if len(libraries) != len(artifacts) or any(
                verify_artifact(root, endpoint) != native_path for endpoint in libraries
            ):
                raise ValueError(f"Wrong native dependency for {route}")
        actual = CONSUMER_DECODERS[route](log.read_text(encoding="utf-8"))
        projected = [
            {
                k: v
                for k, v in cell.items()
                if k not in {"route", "reference_case_sha256"}
            }
            for cell in by_route[route]
        ]
        if actual != projected:
            raise ValueError(
                f"{route} binding cells differ from the execution transcript"
            )
        for cell in actual:
            for operand in cell.get("operands", []):
                ref = operand["reference"]
                got = operand["actual"]
                if not len(ref) == len(got) == operand["samples"]:
                    raise ValueError("Binding numeric operand size mismatch")
                err = max(
                    (abs(a - b) / (1 + abs(b)) for a, b in zip(got, ref)), default=0
                )
                if (
                    not all(map(math.isfinite, [*ref, *got]))
                    or not 0 <= operand["tolerance"] <= 1e-9
                    or err > operand["tolerance"]
                    or err != operand["max_scaled_error"]
                ):
                    raise ValueError("Binding numeric operand comparison mismatch")
    return report


def linked_library(root: Path, path: Path, env: dict) -> dict:
    output = capture(["ldd", str(path.resolve())], env)
    match = re.search(
        r"^\s*libn4m\.so[^ ]* => (.+?) \(0x[0-9a-f]+\)$", output, re.MULTILINE
    )
    if not match:
        raise ValueError(f"{path} does not resolve a linked libn4m")
    return artifact(root, Path(match[1]).resolve())


def wasm_runtime(env: dict) -> dict:
    command = [
        "node",
        "--input-type=module",
        "-e",
        """
        import {abiVersion, getModule, loadModule, version} from "./bindings/js/dist/index.js";
        import {readFileSync} from "node:fs";
        const pkg = JSON.parse(readFileSync("./bindings/js/package.json"));
        await loadModule();
        const wasm = getModule();
        const pointer = wasm.ccall("n4m_get_git_revision", "number", [], []);
        console.log(JSON.stringify({native_version: version(), abi: abiVersion().join("."),
            revision: wasm.UTF8ToString(pointer), language: "Node.js", language_version: process.version,
            package: pkg.name, package_version: pkg.version}));
        """,
    ]
    return json.loads(capture(command, env))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument(
        "--runtime-revision", required=True, help="Expected embedded native Git SHA"
    )
    parser.add_argument("--rust-linked", type=Path, required=True)
    parser.add_argument("--rust-dynamic", type=Path, required=True)
    parser.add_argument("--octave-package", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "binding-role-evidence-v1.json").exists():
        raise FileExistsError(f"Binding role evidence already exists in {args.out}")
    native = args.native.resolve()
    fixture_path = args.out / "fresh-roles.json"
    r_fixture = args.out / "fresh-roles.R"
    env = {
        **os.environ,
        "N4M_LIB_PATH": str(native),
        "N4M_LIBRARY_PATH": str(native),
        "N4M_ROLE_FIXTURE": str(fixture_path),
        "N4M_ROLE_FIXTURE_R": str(r_fixture),
        "OCTAVE_PATH": str(args.octave_package.resolve()),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LD_LIBRARY_PATH": os.pathsep.join(
            filter(
                None,
                (
                    str(native.parent),
                    os.environ.get("LD_LIBRARY_PATH"),
                ),
            )
        ),
        "PYTHONPATH": os.pathsep.join((str(ROOT / "bindings/python/src"), str(ROOT))),
    }
    library = ctypes.CDLL(str(native))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    library.n4m_get_version_string.restype = ctypes.c_char_p
    native_revision = library.n4m_get_git_revision().decode()
    if native_revision != args.runtime_revision:
        raise ValueError(
            f"{native} reports native revision {native_revision}, expected {args.runtime_revision}"
        )

    python, _ = run_route(
        args.out,
        "python",
        [
            sys.executable,
            "scripts/generate_estimator_fixtures.py",
            "--out",
            str(fixture_path),
            "--r-out",
            str(r_fixture),
        ],
        env,
    )
    if python["exit"]:
        raise RuntimeError(f"Fixture generation failed. See {python['stderr']['path']}")
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    native_artifact = artifact(args.out, native)
    case_groups = {"cases": "fit", "procedures": "run"}
    cases = {case["method_id"]: case for key in case_groups for case in fixture[key]}
    rows = [
        {
            "method_id": row["method_id"],
            "route": "python",
            "operation": operation,
            "status": "baseline",
        }
        for key, operation in case_groups.items()
        for row in fixture[key]
    ]
    python_metadata = (ROOT / "bindings/python/pyproject.toml").read_text()
    python_package = re.search(
        r'^name = "([^"]+)"$', python_metadata, re.MULTILINE
    ).group(1)
    python_version = re.search(
        r'^version = "([^"]+)"$', python_metadata, re.MULTILINE
    ).group(1)
    routes = {
        "python": {
            **python,
            "runtime": {
                "language": platform.python_implementation(),
                "language_version": platform.python_version(),
                "package": python_package,
                "package_version": python_version,
                "package_kind": "source tree",
            },
        }
    }
    octave_dir = args.octave_package / "+n4m"
    r_dll = Path(
        capture(
            [
                "Rscript",
                "-e",
                'library(n4m); cat(getLoadedDLLs()[["n4m"]][["path"]])',
            ],
            env,
        )
    )
    dist = ROOT / "bindings/js/dist"
    wasm_artifacts = [*sorted(dist.glob("*.js")), dist / "n4m.wasm"]
    wasm = wasm_runtime(env)
    if wasm["revision"] != native_revision or wasm["abi"] != fixture["abi"]:
        raise ValueError(
            "WASM package revision/ABI differs from the native qualification build"
        )
    octave_artifacts = [
        octave_dir / filename
        for filename in (
            "n4m_role_pipeline_mex.mex",
            "n4m_procedure_mex.mex",
            "n4m_version_mex.mex",
        )
    ]
    jobs = (
        (
            "js_wasm",
            ["node", "bindings/js/test/run_estimator_roles.mjs"],
            json_lines,
            wasm_artifacts,
        ),
        ("r", ["Rscript", str(DRIVERS / "role_report.R")], r_results, [r_dll]),
        (
            "rust_linked",
            [str(args.rust_linked.resolve()), "--nocapture", "--test-threads=1"],
            rust_lines,
            [args.rust_linked],
        ),
        (
            "rust_dynamic",
            [str(args.rust_dynamic.resolve()), "--nocapture", "--test-threads=1"],
            rust_lines,
            [args.rust_dynamic],
        ),
        (
            "octave",
            [
                "octave-cli",
                "--quiet",
                "--norc",
                "--eval",
                f"addpath('{DRIVERS}'); exit(!role_pipeline(getenv('N4M_ROLE_FIXTURE')))",
            ],
            json_lines,
            octave_artifacts,
        ),
    )
    all_good = True
    for route, command, decode, paths in jobs:
        receipt, stdout = run_route(args.out, route, command, env)
        routes[route] = {
            **receipt,
            "artifacts": [artifact(args.out, path) for path in paths],
            "runtime_revision": native_revision,
        }
        if route in {"r", "rust_linked", "octave"}:
            libraries = [linked_library(args.out, path, env) for path in paths]
            if any(path["sha256"] != native_artifact["sha256"] for path in libraries):
                raise ValueError(f"{route} loads a different native library")
            routes[route]["linked_libraries"] = libraries
        if route == "js_wasm":
            routes[route]["runtime"] = wasm
        elif route == "r":
            routes[route]["runtime"] = json.loads(stdout)["runtime"]
        elif route == "octave":
            routes[route]["runtime"] = next(
                json.loads(line)["runtime"]
                for line in stdout.splitlines()
                if line.startswith('{"runtime":')
            )
        else:
            marker = re.search(r"N4M_BINDING_RUNTIME (linked|dynamic) (\S+)", stdout)
            if marker is None:
                raise ValueError(f"{route} did not identify its runtime")
            mode, package_version = marker.groups()
            if route != f"rust_{mode}":
                raise ValueError(
                    f"{route} launched a binary built for the {mode} feature"
                )
            routes[route]["runtime"] = {
                "language": "Rust",
                "link_mode": mode,
                "package": "n4m",
                "package_version": package_version,
                "verification_host_compiler": capture(["rustc", "--version"], env),
            }
        routes[route]["operand_metric"] = (
            "max(abs(actual - reference) / (1 + abs(reference)))"
        )
        try:
            actual = decode(stdout)
        except (ValueError, KeyError) as error:
            actual = []
            routes[route]["decode_error"] = str(error)
        measured = {row["method_id"] for row in actual}
        if measured - cases.keys():
            raise ValueError(
                f"{route} reported methods outside the fixture: {measured - cases.keys()}"
            )
        rows.extend({"route": route, **row} for row in actual)
        rows.extend(
            {
                "method_id": method,
                "route": route,
                "status": "pending",
                "operation": None,
            }
            for method in sorted(cases.keys() - measured)
        )
        all_good &= (
            receipt["exit"] == 0
            and measured == cases.keys()
            and all(row["status"] == "pass" for row in actual)
        )

    for row in rows:
        row["reference_case_sha256"] = case_sha256(cases[row["method_id"]])

    report = {
        "schema_version": 1,
        "profile": "generic_role_binding_parity_v1",
        "host": platform.platform(),
        "source_revision": capture(["git", "rev-parse", "HEAD"]),
        "source_status": capture(["git", "status", "--short"]),
        "native": {
            **native_artifact,
            "revision": native_revision,
            "version": library.n4m_get_version_string().decode(),
            "abi": fixture["abi"],
        },
        "reference": {
            "fixture": artifact(args.out, fixture_path),
            "r_fixture": artifact(args.out, r_fixture),
        },
        "routes": routes,
        "cells": rows,
        "dedicated_catalog_routes": [
            {
                "method_id": method["method_id"],
                "c_surface": method.get("c_surface"),
                "binding_declarations": method["bindings"],
                "status": "requires_dedicated_evidence",
            }
            for method in load_methods()
            if method["method_id"] not in cases
        ],
        "status": "pass" if all_good else "failure",
    }
    path = args.out / "binding-role-evidence-v1.json"
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"{report['status']}: {path}")
    return 0 if all_good else 1


if __name__ == "__main__":
    raise SystemExit(main())
