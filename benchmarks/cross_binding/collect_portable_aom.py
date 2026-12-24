# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Collect and verify the original portable AOM campaigns using installed host runtimes."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from benchmarks.cross_binding.core_aom import host_fixtures
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_portable_aom import qualify, sha256

ARTIFACT = "named-portable-aom-v1.json"
WITNESS = Path(__file__).with_name("qualification_drivers") / "staged_aom_rust"
ROUTE_INPUTS = (
    "host-fixture.json",
    "fixture.json",
    "reference.json",
    "sdk-fixture.json",
    "c.json",
    "r.json",
    "octave.json",
    "wasm.json",
)


def git(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def artifact(path: Path) -> dict:
    path = path.resolve(strict=True)
    return {"path": str(path), "sha256": sha256(path)}


def command_output(command, environment=None) -> str:
    return subprocess.check_output(
        [str(part) for part in command], env=environment, text=True
    ).strip()


def run(command, environment, logfile, output=None):
    """Retain the complete operation transcript, including a failed host run."""
    command = [str(part) for part in command]
    with logfile.open("w", encoding="utf-8") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        if output is None:
            subprocess.run(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        else:
            with output.open("w", encoding="utf-8") as result:
                subprocess.run(
                    command, env=environment, stdout=result, stderr=log, check=True
                )


def wrapper(path, command):
    path.write_text(
        "#!/bin/sh\nexec " + shlex.join(map(str, command)) + ' "$@"\n', encoding="utf-8"
    )
    path.chmod(0o755)
    return path


def native_identity(library):
    native = ctypes.CDLL(str(library))
    identity = artifact(library)
    for symbol, key in (
        ("n4m_get_git_revision", "revision"),
        ("n4m_get_version_string", "version"),
    ):
        function = getattr(native, symbol)
        function.argtypes = []
        function.restype = ctypes.c_char_p
        identity[key] = function().decode("ascii")
    return identity


class DagVersion(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint32) for name in ("major", "minor", "patch")]


def measured_versions(libraries, dag_library):
    """Name the Methods and DAG-ML releases that the measured libraries report."""
    [methods] = {
        native_identity(library)["version"].split("+")[0] for library in libraries
    }
    function = ctypes.CDLL(str(dag_library.resolve(strict=True))).dagml_version
    function.argtypes = []
    function.restype = DagVersion
    dag = function()
    methods = f"Methods {methods}"
    return methods, f"{methods} / DAG-ML {dag.major}.{dag.minor}.{dag.patch}"


def observed_linkage(logfile, libraries):
    """Read actual loader initializations rather than infer them from link flags."""
    paths = {
        Path(value.strip()).resolve()
        for value in re.findall(
            r"^.*calling init: (/.+)$",
            logfile.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
    }
    for soname, expected in libraries.items():
        matches = {
            path
            for path in paths
            if path.name == soname or path.name.startswith(soname + ".")
        }
        if matches != {expected.resolve(strict=True)}:
            raise ValueError(
                f"{logfile}: expected one {soname} initialization from {expected}, got {matches}"
            )
    return [
        f"{soname} => {path.resolve()} (LD_DEBUG calling init)"
        for soname, path in libraries.items()
    ]


def build_rust(args, environment, root, library):
    source = root / "rust-witness"
    source.mkdir()
    template = (WITNESS / "Cargo.toml.in").read_text(encoding="utf-8")
    manifest = source / "Cargo.toml"
    manifest.write_text(
        template.replace(
            "@DAG_CORE@", json.dumps(str(args.dag_source / "crates/dag-ml-core"))
        ).replace(
            "@METHODS_RUST@", json.dumps(str(args.methods_source / "bindings/rust/n4m"))
        ),
        encoding="utf-8",
    )
    for name in ("main.rs", "Cargo.lock"):
        shutil.copyfile(WITNESS / name, source / name)
    shutil.copyfile(
        args.core_source
        / "bindings/rust/nirs4all/src/methods/contracts/aom_campaign_recipe.rs",
        source / "aom_campaign_recipe.rs",
    )
    target = Path(environment.get("CARGO_TARGET_DIR", source / "target")).resolve()
    build_environment = environment | {
        "CARGO_TARGET_DIR": str(target),
        "N4M_RUNTIME_RPATH": str(library.parent),
    }
    for kind in ("linked", "dynamic"):
        run(
            [
                args.cargo,
                "build",
                "--locked",
                "--manifest-path",
                manifest,
                "--no-default-features",
                "--features",
                kind,
            ],
            build_environment,
            root / f"rust-{kind}-build.log",
        )
        executable = root / f"rust-{kind}"
        shutil.copy2(target / "debug/qualify-staged-aom-rust", executable)


def collect_rust(args, environment, root, library, dag_revision):
    source = root / "rust-witness"
    fixture = root / "fixture.json"
    routes = {}
    for kind in ("linked", "dynamic"):
        executable = root / f"rust-{kind}"
        linkage = root / f"rust-{kind}-linkage.log"
        observed = root / f"rust-{kind}.json"
        run(
            [executable, fixture],
            environment | {"LD_DEBUG": "libs"},
            linkage,
            observed,
        )
        routes[kind] = {
            "executable": artifact(executable),
            "observations": artifact(observed),
            "linkage": artifact(linkage),
            "dependencies": observed_linkage(linkage, {"libn4m.so.2": library}),
        }
    write_json(
        root / "rust-runtime-provenance.json",
        {
            "dag_native_code_revision": dag_revision,
            "methods_shared": native_identity(library),
            "fixture": artifact(fixture),
            "witness": {
                name: artifact(source / name)
                for name in (
                    "main.rs",
                    "aom_campaign_recipe.rs",
                    "Cargo.toml",
                    "Cargo.lock",
                )
            },
            "cargo": command_output([args.cargo, "--version"], environment),
            "rust": routes,
        },
    )


def compile_hosts(args, environment, root, library):
    cpp = root / "qualify_staged_aom_c"
    examples = args.oracle_source / "examples"
    headers = args.methods_source / "cpp/include"
    dag_include = args.dag_source / "crates/dag-ml-capi/include"
    dag_lib = args.dag_c_library.parent
    run(
        [
            args.cxx,
            "-std=c++17",
            f"-I{dag_include}",
            f"-I{headers}",
            f"-I{args.methods_generated_include}",
            f"-I{args.methods_source / 'cpp/backends/rfr/include'}",
            examples / "qualify_staged_aom_c.cpp",
            f"-L{dag_lib}",
            f"-L{library.parent}",
            f"-Wl,-rpath,{dag_lib}",
            f"-Wl,-rpath,{library.parent}",
            "-ldag_ml_capi",
            "-ln4m",
            "-o",
            cpp,
        ],
        environment,
        root / "c-build.log",
    )
    mex = root / "dagml_staged_selection_mex.mex"
    run(
        [
            args.mkoctfile,
            "--mex",
            f"-I{dag_include}",
            f"-L{dag_lib}",
            f"-Wl,-rpath,{dag_lib}",
            "-ldag_ml_capi",
            "-o",
            mex,
            args.dag_source / "bindings/matlab/mex/dagml_staged_selection_mex.c",
        ],
        environment,
        root / "octave-dag-build.log",
    )
    return cpp, mex


def collect_hosts(args, environment, root, library, wasm_entry):
    fixture = root / "host-fixture.json"
    examples = args.oracle_source / "examples"
    cpp, mex = compile_hosts(args, environment, root, library)
    r = wrapper(
        root / "r-adapter",
        [args.rscript, "--vanilla", examples / "adapters/staged_aom_r.R"],
    )
    octave = root / "octave-adapter"
    octave_command = shlex.join(
        [
            str(args.octave),
            "--no-history",
            "--quiet",
            "--path",
            str(args.octave_methods),
            "--path",
            str(examples / "adapters"),
            "--path",
            str(root),
            "--eval",
            "staged_aom_octave(getenv('AOM_DAG_REQUEST'), getenv('AOM_DAG_OUTPUT'))",
        ]
    )
    octave.write_text(
        '#!/bin/sh\nset -eu\nexport AOM_DAG_REQUEST="$2" AOM_DAG_OUTPUT="$4"\nexec '
        + octave_command
        + "\n",
        encoding="utf-8",
    )
    octave.chmod(0o755)
    preload = {"LD_PRELOAD": str(library)}
    r_dll = Path(
        command_output(
            [
                args.rscript,
                "--vanilla",
                "-e",
                'library(n4m); cat(getLoadedDLLs()[["n4m"]][["path"]])',
            ],
            environment | preload,
        )
    )
    driver = [sys.executable, examples / "qualify_staged_aom_process.py"]
    libraries = {"libn4m.so.2": library}
    dag_libraries = {"libdag_ml_capi.so": args.dag_c_library}
    for route, command in (
        ("c", ["--native", cpp]),
        ("r", ["--cli", args.dag_cli, "--adapter", r]),
        ("octave", ["--native", octave]),
    ):
        run(
            [
                *driver,
                *command,
                "--fixture",
                fixture,
                "--output",
                root / f"{route}-cases",
            ],
            environment | {"LD_DEBUG": "libs"} | (preload if route != "c" else {}),
            root / f"{route}-linkage.log",
            root / f"{route}.json",
        )
    run(
        [
            args.node,
            examples / "qualify_staged_aom.mjs",
            args.dag_wasm,
            wasm_entry,
            fixture,
        ],
        environment,
        root / "wasm.log",
        root / "wasm.json",
    )
    paths = {
        "c": (cpp, "c", libraries | dag_libraries),
        "r": (r_dll, "r", libraries),
        "octave_methods_procedure": (
            args.octave_methods / "+n4m/n4m_procedure_mex.mex",
            "octave",
            libraries,
        ),
        "octave_methods_fixed_fit": (
            args.octave_methods / "+n4m/n4m_role_pipeline_mex.mex",
            "octave",
            libraries,
        ),
        "octave_dag": (mex, "octave", dag_libraries),
    }
    for path, route, _ in paths.values():
        trace = root / f"{route}-linkage.log"
        report = trace.read_text(encoding="utf-8")
        prefix = "initialize program:" if route == "c" else "calling init:"
        if not any(f"{prefix} {host}" in report for host in (path, path.resolve())):
            raise ValueError(f"{trace}: host artifact {path} was not initialized")
    return {
        name: {
            "host": artifact(path),
            "dependencies": observed_linkage(root / f"{route}-linkage.log", expected),
            "loader_trace": artifact(root / f"{route}-linkage.log"),
        }
        for name, (path, route, expected) in paths.items()
    }


def collect(args):
    if (
        args.dag_wasm.with_name(f"{args.dag_wasm.stem}_bg.wasm").resolve()
        != args.dag_wasm_binary
    ):
        raise ValueError(
            "DAG Node entry must use the supplied adjacent wasm-bindgen binary"
        )
    runner_source = Path(__file__).resolve().parents[2]
    runner_revision = git(runner_source)
    if command_output(["git", "-C", runner_source, "status", "--porcelain"]):
        raise ValueError(
            "Commit the qualification runner changes before collecting release evidence."
        )
    dag_revision = git(args.dag_source)
    methods_revision = git(args.methods_source)
    sdk_revision = git(args.sdk_source)
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    native = root / "methods-native"
    native.mkdir()
    library = native / "libn4m.so.2"
    shutil.copyfile(args.methods_library, library)
    (native / "libn4m.so").symlink_to(library.name)
    methods = native_identity(library)
    write_json(
        root / "collection-inputs.json",
        {
            "arguments": {
                name: str(value) if isinstance(value, Path) else value
                for name, value in vars(args).items()
            },
            "source_revisions": {
                "methods": methods_revision,
                "qualification_runner": runner_revision,
                "dag": dag_revision,
                "sdk": sdk_revision,
            },
        },
    )
    examples = args.oracle_source / "examples"
    environment = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "LD_DEBUG",
            "LD_PRELOAD",
            "N4M_LIBRARY_PATH",
            "N4M_LIB_PATH",
            "PYTHONPATH",
        }
    }
    environment.update(
        PYTHONPATH=os.pathsep.join(
            map(
                str,
                (
                    args.dag_python,
                    args.methods_source / "bindings/python/src",
                    runner_source,
                    args.sdk_source,
                ),
            )
        ),
        LD_LIBRARY_PATH=os.pathsep.join(
            filter(
                None,
                (
                    str(native),
                    str(args.dag_c_library.parent),
                    environment.get("LD_LIBRARY_PATH"),
                ),
            )
        ),
        R_LIBS=str(args.r_library),
        N4M_LIB_PATH=str(library),
        N4M_LIBRARY_PATH=str(library),
        N4M_LIB_DIR=str(native),
        N4M_INCLUDE_DIR=str(args.methods_source / "cpp/include"),
        N4M_GENERATED_INCLUDE_DIR=str(args.methods_generated_include),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
    shared_probe = """
        import { pathToFileURL } from "node:url";
        const sdk = await import(pathToFileURL(process.argv[1]));
        const module = await sdk.loadModule();
        const revision = module.ccall("n4m_get_git_revision", "number", [], []);
        console.log(JSON.stringify({version: sdk.version(), abi: sdk.abiVersion(),
            revision: module.UTF8ToString(revision), node: process.version}));
    """
    wasm_identity = json.loads(
        command_output(
            [args.node, "--input-type=module", "-e", shared_probe, args.methods_sdk],
            environment,
        )
    )
    if any(wasm_identity[key] != methods[key] for key in ("version", "revision")):
        raise ValueError(
            "The selected Methods shared library and WASM build have different identities."
        )
    write_json(root / "methods-wasm-runtime.json", wasm_identity)
    python_extension = Path(
        command_output(
            [sys.executable, "-c", "import dag_ml._dag_ml as m; print(m.__file__)"],
            environment,
        )
    )
    if not python_extension.resolve().is_relative_to(args.dag_python):
        raise ValueError(
            "The installed DAG Python extension differs from the selected runtime."
        )
    build_rust(args, environment, root, library)
    environment["N4M_AOM_HOST"] = str(root / "rust-dynamic")
    witness = [sys.executable, examples / "qualify_staged_aom.py", "--public-recipe"]
    run(
        [
            *witness,
            "--wasm-fixtures",
            root / "fixture.json",
            "--reference-fixtures",
            root / "reference.json",
        ],
        environment,
        root / "python.log",
        root / "python.json",
    )
    run(
        [*witness, "--sdk-storage", "--wasm-fixtures", root / "sdk-fixture.json"],
        environment,
        root / "sdk-fixture.log",
    )
    write_json(
        root / "host-fixture.json",
        host_fixtures(json.loads((root / "fixture.json").read_bytes()), environment),
    )
    host_linkage = collect_hosts(args, environment, root, library, args.methods_sdk)
    collect_rust(args, environment, root, library, dag_revision)
    sdk_arguments = [
        sys.executable,
        "-m",
        "benchmarks.cross_binding.run_staged_aom_sdk",
        "--dag-source",
        args.dag_source,
        "--dag-examples",
        examples,
        "--core-sdk",
        args.core_sdk,
        "--node",
        args.node,
    ]
    archives = root / "sdk-archives"
    run(
        [*sdk_arguments, "--fixtures", root / "sdk-fixture.json", "--out", archives],
        environment,
        root / "sdk-archive.log",
    )
    run(
        [*sdk_arguments, "--replay", *sorted(archives.glob("*/*/*.n4a"))],
        environment,
        root / "sdk-replay.log",
        root / "sdk-replay.json",
    )
    write_json(
        root / "runtime-provenance.json",
        {
            "dag_native_code_revision": dag_revision,
            "dag_qualification_source_revision": git(args.oracle_source),
            "core_source_revision": git(args.core_source),
            "methods_sdk_runner_revision": runner_revision,
            "sdk_source_revision": sdk_revision,
            "reference_source_revision": git(args.oracle_source),
            "reference_source_sha256": sha256(examples / "qualify_staged_aom.py"),
            "methods_shared": methods,
            "methods_wasm": {
                **artifact(args.methods_sdk.with_name("n4m.wasm")),
                **wasm_identity,
            },
            "dag": {
                "python_extension": artifact(python_extension),
                "wasm": artifact(args.dag_wasm_binary),
                "wasm_binding": artifact(args.dag_wasm),
                "cli": artifact(args.dag_cli),
                "c_library": artifact(args.dag_c_library),
            },
            "host_linkage": host_linkage,
            "observations": {name: artifact(root / name) for name in ROUTE_INPUTS},
        },
    )
    write_json(
        root / ARTIFACT,
        qualify(
            root,
            root,
            library,
            args.core_sdk,
            args.node,
            methods["revision"],
            dag_revision,
        ),
    )
    print(root / ARTIFACT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "out",
        "methods-source",
        "methods-library",
        "methods-generated-include",
        "methods-sdk",
        "dag-source",
        "oracle-source",
        "core-source",
        "dag-python",
        "dag-cli",
        "dag-c-library",
        "dag-wasm",
        "dag-wasm-binary",
        "sdk-source",
        "core-sdk",
        "r-library",
        "octave-methods",
    ):
        parser.add_argument(
            f"--{name}", type=lambda path: Path(path).resolve(), required=True
        )
    for name, executable in (
        ("node", "node"),
        ("rscript", "Rscript"),
        ("octave", "octave-cli"),
        ("mkoctfile", "mkoctfile"),
        ("cxx", "c++"),
        ("cargo", "cargo"),
    ):
        parser.add_argument(f"--{name}", default=executable)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
