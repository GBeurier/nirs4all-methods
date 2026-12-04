#!/usr/bin/env python3
"""Produce release-local raw receipts for the portable stack profiles."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

METHODS = Path(__file__).resolve().parents[1]
HOSTS = ("cpp", "python", "r", "octave", "rust_linked", "rust_dynamic")
TAGS = ("STACK_PORTABLE_NATIVE ", "STACK_PORTABLE_WASM ", "STACK_LINEAR_DEFAULT_BANK ")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(path: Path) -> dict:
    return {"path": str(path), "sha256": digest(path)}


def revision(root: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()


def tagged(path: Path, tag: str) -> list[dict]:
    return [
        json.loads(line[len(tag) :])
        for line in path.read_text().splitlines()
        if line.startswith(tag)
    ]


def stack_record(
    profile: str, host: str, method: str, observed: dict, reference: dict, path: Path
) -> dict:
    return {
        "method": method,
        "profile": profile,
        "host": host,
        "raw": file_record(path),
        "observed": observed,
        "reference": reference,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "dag",
        "cli",
        "dag-wasm",
        "methods-wasm",
        "native",
        "cpp-worker",
        "rust-linked",
        "rust-dynamic",
        "r-library",
        "octave-package",
        "out",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--methods-build-source",
        help="Exact Methods revision used to build the supplied runtimes",
    )
    parser.add_argument(
        "--dag-build-source",
        help="Exact DAG revision used to build the supplied runtimes",
    )
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    root = args.dag.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    artefacts = out / "artifacts"
    artefacts.mkdir()
    logs = out / "logs"
    logs.mkdir()
    scripts = root / "scripts"
    sys.path.insert(0, str(scripts))
    oracle = importlib.import_module("verify_nested_stack_oracle")

    def snapshot(source: Path, name: str) -> Path:
        target = artefacts / name
        shutil.copy2(source.resolve(strict=True), target)
        return target

    cli = snapshot(args.cli, "dag-ml-cli")
    native = snapshot(args.native, args.native.resolve().name)
    # Linked consumers resolve the captured ELF by its declared SONAME.
    soname = subprocess.check_output(["readelf", "-d", str(native)], text=True)
    sonames = [
        line.partition("[")[2].partition("]")[0]
        for line in soname.splitlines()
        if "(SONAME)" in line
    ]
    if len(sonames) != 1 or Path(sonames[0]).name != sonames[0]:
        raise ValueError("Expected one valid Methods ELF SONAME")
    if sonames[0] != native.name:
        (artefacts / sonames[0]).symlink_to(native.name)
    cpp_worker = snapshot(args.cpp_worker, "cpp-stack-fit")
    linked = snapshot(args.rust_linked, "rust-linked-stack-fit")
    dynamic = snapshot(args.rust_dynamic, "rust-dynamic-stack-fit")
    dag_wasm = artefacts / "dag-wasm"
    methods_wasm = artefacts / "methods-wasm"
    shutil.copytree(args.dag_wasm, dag_wasm)
    shutil.copytree(args.methods_wasm, methods_wasm)
    r_library = artefacts / "r-library"
    octave_package = artefacts / "octave"
    shutil.copytree(args.r_library, r_library)
    shutil.copytree(args.octave_package, octave_package)
    r_native = r_library / "n4m/libs/n4m.so"
    (octave_native,) = sorted(
        (octave_package / "+n4m").glob("n4m_role_pipeline_mex.mex*")
    )
    dag_python = snapshot(
        Path(importlib.import_module("dag_ml._dag_ml").__file__), "dag-python.abi3.so"
    )
    source = {"methods": revision(METHODS), "dag": revision(root)}
    runtime_source = {
        "methods": args.methods_build_source or source["methods"],
        "dag": args.dag_build_source or source["dag"],
    }
    paths = (
        cli,
        native,
        cpp_worker,
        linked,
        dynamic,
        r_native,
        octave_native,
        dag_python,
    )
    artifact_records = {path.name: file_record(path) for path in paths}
    for path in (
        *sorted(dag_wasm.glob("*.wasm")),
        *sorted(dag_wasm.glob("*.js")),
        *sorted(dag_wasm.glob("*.mjs")),
        *sorted(methods_wasm.glob("*.wasm")),
        *sorted(methods_wasm.glob("*.js")),
    ):
        artifact_records[str(path.relative_to(artefacts))] = file_record(path)
    env = {
        **os.environ,
        "N4M_LIB_PATH": str(native),
        "N4M_LIBRARY_PATH": str(native),
        "LD_LIBRARY_PATH": os.pathsep.join(
            filter(
                None,
                (
                    str(artefacts),
                    str(args.native.resolve().parent),
                    os.environ.get("LD_LIBRARY_PATH"),
                ),
            )
        ),
        "R_LIBS": str(r_library),
        "OCTAVE_PATH": str(octave_package),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "DAGML_STACK_PERSIST_HOST": "1",
    }
    env.pop("DAGML_STACK_BACKEND", None)
    commands = []

    def run(label: str, argv: list, host: str | None = None):
        argv = [str(arg) for arg in argv]
        active = dict(env)
        if host is not None:
            active["DAGML_STACK_BACKEND"] = host
        if host == "cpp":
            active["DAGML_STACK_CPP_FIT"] = str(cpp_worker)
        if host in ("rust_linked", "rust_dynamic"):
            active["DAGML_STACK_RUST_FIT"] = str(
                linked if host == "rust_linked" else dynamic
            )
        log = logs / f"{label}.log"
        with log.open("wb") as stream:
            result = subprocess.run(
                argv,
                cwd=root,
                env=active,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
        commands.append(
            {
                "name": label,
                "argv": argv,
                "host": host,
                "exit": result.returncode,
                "log": file_record(log),
            }
        )
        if result.returncode:
            raise RuntimeError(f"{label} returned {result.returncode}. See {log}")
        return log

    (artefacts / "source.json").write_text(
        json.dumps(
            {
                "source": source,
                "runtime_source": runtime_source,
                "artifacts": artifact_records,
            },
            indent=2,
        )
        + "\n"
    )
    profiles = []
    node = args.node
    python = sys.executable
    bank_method = "aom_pop.linear_ridge_stack"
    moment_method = "models.ensembles.moment_stack"
    try:
        identity = run(
            "methods-runtime-identity",
            [
                python,
                "-c",
                (
                    "import ctypes, json, os, n4m; "
                    "library = ctypes.CDLL(os.environ['N4M_LIB_PATH']); "
                    "library.n4m_get_git_revision.restype = ctypes.c_char_p; "
                    "print(json.dumps(dict(version=n4m.version(), revision=library.n4m_get_git_revision().decode(), build=n4m.build_info())))"
                ),
            ],
        )
        compiled = json.loads(identity.read_text().splitlines()[-1])
        if compiled["revision"] != runtime_source["methods"]:
            raise ValueError(
                f"Methods executable reports {compiled['revision']!r}, expected {runtime_source['methods']!r}"
            )
        run("dag-runtime-identity", [cli, "--version"])
        bank = run(
            "wasm-bank",
            [
                node,
                scripts / "test_wasm_nested_selection.mjs",
                dag_wasm,
                methods_wasm,
                "--full-default-bank",
            ],
        )
        (observed,) = tagged(bank, TAGS[2])
        reference = oracle.verify_full_default_bank(observed)
        seed = out / "wasm-bank-input.json"
        seed.write_text(
            json.dumps(
                {
                    "profiles": [
                        {"profile": "default_strict10_bank", "observed": observed}
                    ]
                }
            )
        )
        profiles.append(
            stack_record(
                "default_strict10", "wasm", bank_method, observed, reference, bank
            )
        )

        def run_host(host):
            rows = []
            log = run(
                f"{host}-bank",
                [python, scripts / "test_process_full_default_stack.py", cli, seed],
                host,
            )
            (observed,) = tagged(log, TAGS[2])
            rows.append(
                stack_record(
                    "default_strict10",
                    host,
                    bank_method,
                    observed,
                    oracle.verify_full_default_bank(observed),
                    log,
                )
            )
            for joint in (False, True):
                profile = "joint" if joint else "single"
                raw = out / f"{host}-moment-{profile}.json"
                argv = [
                    python,
                    scripts / "test_process_full_moment_stack.py",
                    cli,
                    "--out",
                    raw,
                ]
                if joint:
                    argv.append("--multi-response")
                run(f"{host}-moment-{profile}", argv, host)
                observed = json.loads(raw.read_text())
                rows.append(
                    stack_record(
                        profile,
                        host,
                        moment_method,
                        observed,
                        oracle.verify_full_moment(observed),
                        raw,
                    )
                )
            for wide in (False, True):
                profile = "explicit_wide" if wide else "explicit_tall"
                raw = out / f"{host}-{profile}.json"
                argv = [
                    python,
                    scripts / "test_process_nested_stack.py",
                    cli,
                    "--legacy-linear-alias",
                    "--out",
                    raw,
                ]
                if wide:
                    argv.append("--wide")
                if host == "python":
                    argv.append("--python-refit")
                run(f"{host}-{profile}", argv, host)
                (record,) = json.loads(raw.read_text())
                observed = record["observed"]
                reference = {}
                reference["max_abs_errors"] = oracle.verify(observed, reference)
                rows.append(
                    stack_record(profile, host, bank_method, observed, reference, raw)
                )
            return rows

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for rows in pool.map(run_host, HOSTS):
                profiles.extend(rows)
        for joint in (False, True):
            profile = "joint" if joint else "single"
            raw = out / f"wasm-moment-{profile}.json"
            run(
                f"wasm-moment-{profile}",
                [
                    node,
                    scripts / "test_wasm_full_moment_stack.mjs",
                    dag_wasm,
                    methods_wasm,
                    out / f"python-moment-{profile}.json",
                    raw,
                ],
            )
            observed = json.loads(raw.read_text())
            profiles.append(
                stack_record(
                    profile,
                    "wasm",
                    moment_method,
                    observed,
                    oracle.verify_full_moment(observed),
                    raw,
                )
            )
        for wide in (False, True):
            profile = "explicit_wide" if wide else "explicit_tall"
            argv = [
                node,
                scripts / "test_wasm_nested_selection.mjs",
                dag_wasm,
                methods_wasm,
                "--explicit-alias",
            ]
            if wide:
                argv.append("--wide")
            log = run(f"wasm-{profile}", argv)
            (observed,) = [
                item
                for item in tagged(log, TAGS[1])
                if item.get("model") == "linear_ridge_stack"
            ]
            reference = {}
            reference["max_abs_errors"] = oracle.verify(observed, reference)
            profiles.append(
                stack_record(profile, "wasm", bank_method, observed, reference, log)
            )
        if revision(METHODS) != source["methods"] or revision(root) != source["dag"]:
            raise RuntimeError("Source revisions changed during qualification")
        (out / "stack-receipts.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source": source,
                    "runtime_source": runtime_source,
                    "artifacts": artifact_records,
                    "profiles": profiles,
                },
                indent=2,
            )
            + "\n"
        )
    finally:
        (out / "commands.json").write_text(
            json.dumps(sorted(commands, key=lambda command: command["name"]), indent=2)
            + "\n"
        )


if __name__ == "__main__":
    main()
