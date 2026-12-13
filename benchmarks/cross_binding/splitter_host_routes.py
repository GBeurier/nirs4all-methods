# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Direct Methods binding routes of the matched splitter cohort.

``run_splitter_cohort`` plans and compares the SDK routes. This module adds the splitter entry
points of the Methods bindings themselves, run on the exact fit cohort and seeded parameters of
the same case:

* ``js-wasm-split-native`` and ``js-wasm-role``: the npm package over ``n4m.wasm``
  (the typed ``splitNative`` marshalling and the generated splitter role class);
* ``octave-procedure``: ``n4m.procedure`` of the Octave MEX package;
* ``rust-linked-procedure`` and ``rust-dynamic-procedure``: ``n4m::roles::run_procedure`` with each
  runtime linkage of the ``n4m`` crate.

No SDK, Core or DAG-ML code runs in these routes, so their results are never SDK pipeline
executions: every run is recorded with the execution mode ``out-n4a``. Doubles reach the hosts as
IEEE-754 bit patterns and X/Y/groups as little-endian binaries, because JSON decoders (Octave's
``jsondecode``) can misround long decimals. Each host process reports the libn4m it mapped; a host
that did not load exactly the candidate library is never credited.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
from functools import cache
from pathlib import Path
from time import perf_counter

import numpy as np
from n4m.roles import manifest

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_registry_splitters import REFUSAL_PARAMS
from benchmarks.cross_binding.run_splitter_qualification import (
    GROUPED_METHODS,
    X_ONLY_METHODS,
)

MODE = "out-n4a"
DRIVERS = Path(__file__).with_name("qualification_drivers")
SCHEMA = "n4m.splitter-host-request.v1"
FAMILIES = ("js-wasm", "octave", "rust-linked", "rust-dynamic")
# host family -> driver file (JS/WASM, R) or Octave function in qualification_drivers; the Rust families run
# the executable named by the settings. Another direct cohort passes its own drivers to ``run_family``.
SPLITTER_DRIVERS = {"js-wasm": "splitter_hosts.mjs", "octave": "splitter_hosts"}
# route id -> host family, recipe language, comparison label and operator
ROUTES = {
    "js-wasm-split-native": (
        "js-wasm",
        "JS/WASM",
        "Methods JS/WASM splitNative",
        "@nirs4all/methods.splitNative",
    ),
    "js-wasm-role": (
        "js-wasm",
        "JS/WASM",
        "Methods JS/WASM role class",
        "@nirs4all/methods.roles.<Splitter>.split",
    ),
    "octave-procedure": (
        "octave",
        "octave",
        "Methods Octave n4m.procedure",
        "n4m.procedure",
    ),
    "rust-linked-procedure": (
        "rust-linked",
        "rust",
        "Methods Rust crate, linked runtime",
        "n4m::roles::run_procedure",
    ),
    "rust-dynamic-procedure": (
        "rust-dynamic",
        "rust",
        "Methods Rust crate, dynamic runtime",
        "n4m::roles::run_procedure",
    ),
}
LANGUAGES = {f"n4m-{route}": spec[1] for route, spec in ROUTES.items()}


def plan_route(route: str, method: str, params: dict) -> dict:
    """The plan entry of one direct route: a binding route that never claims an SDK run."""
    family, _, _, operator = ROUTES[route]
    node = {
        "host": f"n4m-{route}",
        "method": method,
        "operator": operator,
        "workflow": "direct_binding",
        "params": params,
    }
    return {"id": route, "role": "binding", "mode": MODE, "family": family, "node": node}


def routes_of(families: list[str]) -> list[str]:
    return [route for route, spec in ROUTES.items() if spec[0] in families]


def double_bits(value: float) -> str:
    return struct.pack(">d", float(value)).hex()


@cache
def declared_params(method: str) -> dict[str, dict]:
    (entry,) = (
        m for m in manifest()["methods"] if m["method_id"] == f"splitters.{method}"
    )
    return {param["name"]: param for param in entry["params"]}


def typed_params(method: str, params: dict) -> list[dict]:
    """The case parameters typed by the native manifest. Nothing is defaulted or invented here."""
    declared = declared_params(method)
    if unknown := set(params) - set(declared):
        raise ValueError(f"splitters.{method}: unknown parameters {sorted(unknown)}")
    typed = []
    for name, value in params.items():
        kind = declared[name]["type"]
        if kind == "enum" and value not in declared[name]["choices"]:
            raise ValueError(f"splitters.{method}: {name}={value!r} is not a native choice")
        if kind not in {"int", "double", "bool", "enum"}:
            raise ValueError(f"splitters.{method}: unsupported parameter type {kind}")
        typed.append(
            {
                "name": name,
                "type": kind,
                "int": int(value) if kind == "int" else 0,
                "bits": double_bits(value) if kind == "double" else "",
                "bool": bool(value) if kind == "bool" else False,
                "text": str(value) if kind == "enum" else "",
            }
        )
    return typed


def perturb(typed: list[dict]) -> None:
    """Negative control: move one fold-defining parameter of the hosts' request only."""
    for item in typed:
        if item["name"] == "n_splits":
            item["int"] += 1
            return
    for item in typed:
        if item["name"] == "test_size":
            old = struct.unpack(">d", bytes.fromhex(item["bits"]))[0]
            item["bits"] = double_bits(old + 0.1)
            return
    raise ValueError("no fold-defining parameter to perturb")


def write_inputs(
    directory: Path, fit: dict, method: str, *, y: bool | None = None, groups=None
) -> dict:
    """Write the inputs a method uses as little-endian binaries and describe them.

    A cohort case passes what the method takes, like the SDK adapter: the generic procedure ABI
    refuses an input the method does not use. A probe passes inputs unmasked (``y``, ``groups``).
    """
    use_y = method not in X_ONLY_METHODS if y is None else y
    if groups is None and method in GROUPED_METHODS and "groups" not in fit:
        raise ValueError(f"splitters.{method}: the cohort supplies no groups")
    use_groups = method in GROUPED_METHODS if groups is None else groups
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {"x": np.ascontiguousarray(fit["x"], dtype="<f8")}
    if use_y:
        arrays["y"] = np.ascontiguousarray(fit["y"], dtype="<f8")
    if use_groups:
        arrays["groups"] = np.ascontiguousarray(fit["groups"], dtype="<i8")
    files, shas = {"x": "", "y": "", "groups": ""}, {}
    for name, array in arrays.items():
        path = directory / f"{name}.bin"
        path.write_bytes(array.tobytes())
        files[name] = str(path)
        shas[name] = hashlib.sha256(array.tobytes()).hexdigest()
    return {
        "rows": int(arrays["x"].shape[0]),
        "x_cols": int(arrays["x"].shape[1]),
        "y_cols": int(arrays["y"].shape[1]) if "y" in arrays else 0,
        "files": files,
        "input_sha256": shas,
    }


def host_argv(family: str, settings: dict, request: Path, out: Path, drivers: dict = SPLITTER_DRIVERS):
    """Command and environment of one host process; the inherited loader overrides are removed."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"LD_PRELOAD", "LD_LIBRARY_PATH"}
    }
    library = settings["library"]
    if family == "js-wasm":
        return [
            settings["node"],
            str(DRIVERS / drivers["js-wasm"]),
            str(settings["wasm_package"]),
            str(request),
            str(out),
        ], env
    if family == "octave":
        home = str(settings["octave_home"])
        env |= {
            "OCTAVE_HOME": home,
            "OCTAVE_EXEC_HOME": home,
            "PATH": f"{home}/bin:{env['PATH']}",
            "LD_LIBRARY_PATH": f"{library.parent}:{home}/lib",
        }
        code = (
            f"addpath('{DRIVERS}'); {drivers['octave']}('{settings['octave_package']}', "
            f"'{request}', '{out}');"
        )
        argv = [f"{home}/bin/octave-cli", "--no-gui", "--quiet", "--norc"]
        return [*argv, "--eval", code], env
    if family == "r":
        # The installed R binding resolves libn4m through its build RPATH; preloading the candidate
        # makes the loader satisfy that dependency with exactly these bytes (see r_environment).
        home = str(settings["octave_home"])
        env |= {
            "LD_PRELOAD": str(library),
            "LD_LIBRARY_PATH": f"{library.parent}:{home}/lib",
            "R_LIBS": str(settings["r_library"]),
            "PATH": f"{home}/bin:{env['PATH']}",
        }
        return [f"{home}/bin/Rscript", "--vanilla", str(DRIVERS / drivers["r"]), str(request), str(out)], env
    env |= {"N4M_LIBRARY_PATH": str(library), "N4M_LIB_PATH": str(library)}
    if family == "python":
        return [sys.executable, str(DRIVERS / drivers["python"]), str(request), str(out)], env
    return [str(settings[family.replace("-", "_")]), str(request), str(out)], env


def identity_errors(family: str, runtime: dict, settings: dict) -> list[str]:
    """A host is credited only with the libn4m (and WASM) of the candidate it ran on."""
    if family == "js-wasm":
        expected = settings.get("expect_wasm_sha256")
        if expected and runtime["wasm_sha256"] != expected:
            return [f"n4m.wasm sha256 {runtime['wasm_sha256']} is not the candidate's"]
        return []
    library = settings["library"]
    errors = []
    mapped = {Path(path).resolve() for path in runtime["mapped_libn4m"]}
    if mapped != {library}:
        errors.append(f"mapped libn4m {sorted(map(str, mapped))} differ from {library}")
    if family.startswith("rust"):
        if runtime["git_revision"] != settings["revision"]:
            errors.append(f"libn4m revision {runtime['git_revision']} differs")
        if family == "rust-dynamic" and Path(runtime["configured_library"]).resolve() != library:
            errors.append(f"configured library {runtime['configured_library']} differs")
    return errors


def run_family(family: str, settings: dict, work: Path, cases: list[dict], *, schema: str = SCHEMA,
               drivers: dict = SPLITTER_DRIVERS, extra: dict | None = None) -> dict:
    """One fresh host process over the request cases: its runtime, result rows and process receipt."""
    request, out = work / "request.json", work / f"result-{family}.json"
    write_json(request, {"schema": schema, "cases": cases, **(extra or {})})
    argv, env = host_argv(family, settings, request, out, drivers)
    started = perf_counter()
    done = subprocess.run(
        argv,
        env=env,
        capture_output=True,
        text=True,
        timeout=settings["timeout"],
        check=False,
    )
    (work / f"host-{family}.log").write_text(
        f"$ {' '.join(argv)}\n--- stdout ---\n{done.stdout}\n--- stderr ---\n{done.stderr}\n"
        f"--- exit {done.returncode} ---\n"
    )
    process = {
        "returncode": done.returncode,
        "wall_seconds": perf_counter() - started,
        "stderr_tail": done.stderr.strip().splitlines()[-5:],
    }
    if done.returncode or not out.exists():
        return {"runtime": None, "cases": [], "process": process}
    payload = json.loads(out.read_text())
    if errors := identity_errors(family, payload["runtime"], settings):
        raise ValueError(f"{family}: " + "; ".join(errors))
    return {**payload, "process": process}


def outcomes(result: dict, route: str, identifier: str) -> dict:
    """One route's outcome in a family result: its folds, or a refusal in the host's own words."""
    entry = next(
        (
            row
            for row in result["cases"]
            if row["id"] == identifier and row.get("route", route) == route
        ),
        None,
    )
    if entry is None:
        process = result["process"]
        return {
            "status": "refused",
            "kind": "HostProcess",
            "reason": f"host process produced no result (exit {process['returncode']})",
        }
    if entry["status"] != "ok":
        reason = " ".join(str(entry.get("reason", "")).split())
        return {"status": "refused", "kind": entry.get("error_kind", ""), "reason": reason}
    return {
        "status": "ok",
        "folds": entry["folds"],
        "elapsed_ms": entry["elapsed_ms"],
        "runtime": {**result["runtime"], "route": route},
    }


def run_case(
    settings: dict, work: Path, scenario: str, method: str, inputs: dict, params: dict,
    routes: list[str],
) -> dict[str, dict]:
    """Run the direct routes of one case, one fresh process per host family."""
    typed = typed_params(method, params)
    if settings.get("negative_control"):
        perturb(typed)
    written = write_inputs(work / "inputs", inputs["fit"], method)
    identifier = f"splitters.{method}/{scenario}"
    case = {
        "id": identifier,
        "method_id": f"splitters.{method}",
        **written,
        "params": typed,
        "probe": False,
    }
    result = {}
    for family in dict.fromkeys(ROUTES[route][0] for route in routes):
        host = run_family(family, settings, work, [case])
        for route in routes:
            if ROUTES[route][0] != family:
                continue
            outcome = outcomes(host, route, identifier)
            if outcome["status"] == "ok":
                outcome["runtime"] |= {
                    "native_library_sha256": settings["library_sha256"],
                    "input_sha256": written["input_sha256"],
                    "effective_params": typed,
                }
            result[route] = outcome
    return result


# Invalid-input probes: every host must refuse these, in its own words. Each names one native
# contract: the declared parameter refusals of the standalone qualification, then inputs a method
# does not take or needs.
CONTRACT_PROBES = (
    ("spxy-g-fold-without-groups", "spxy_g_fold", {"n_splits": 3}, True, False),
    ("kmeans-with-unused-y", "kmeans", {"test_size": 0.25, "seed": 1}, True, False),
    ("spxy-fold-single-split", "spxy_fold", {"n_splits": 1}, True, False),
    (
        "binned-group-fold-without-groups",
        "binned_strat_group_kfold",
        {"n_splits": 3},
        True,
        False,
    ),
)


def probe_specs() -> list[tuple[str, str, dict, bool, bool]]:
    declared = [
        (f"declared-refusal-{identifier.removeprefix('splitters.')}",
         identifier.removeprefix("splitters."), params, False, False)
        for identifier, params in REFUSAL_PARAMS.items()
    ]
    return [*declared, *CONTRACT_PROBES]


def probe(settings: dict, work: Path, families: list[str]) -> list[dict]:
    """One row per (probe, route): every route of every selected family must refuse."""
    rows_x = np.arange(12.0).reshape(-1, 1)
    fit = {
        "x": rows_x,
        "y": (rows_x % 4),
        "groups": np.arange(12) // 2,
    }
    cases = []
    for name, method, params, with_y, with_groups in probe_specs():
        written = write_inputs(
            work / "probes" / name, fit, method, y=with_y, groups=with_groups
        )
        cases.append(
            {
                "id": f"probe/{name}",
                "method_id": f"splitters.{method}",
                **written,
                "params": typed_params(method, params),
                "probe": True,
            }
        )
    rows = []
    for family in families:
        host = run_family(family, settings, work, cases)
        for route in routes_of([family]):
            for case in cases:
                outcome = outcomes(host, route, case["id"])
                # A host that produced no result at all has refused nothing.
                if outcome["status"] == "ok":
                    verdict = "ACCEPTED"
                elif outcome["kind"] == "HostProcess":
                    verdict = "NO-RESULT"
                else:
                    verdict = "refused"
                rows.append(
                    {
                        "probe": case["id"].removeprefix("probe/"),
                        "route": route,
                        "outcome": verdict,
                        "kind": outcome.get("kind", ""),
                        "reason": outcome.get("reason", ""),
                    }
                )
    return rows
