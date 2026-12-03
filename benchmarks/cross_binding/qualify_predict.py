"""Produce source- and operand-identified evidence for PLS/PCR holdout prediction."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import platform
import re
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, Scenario, generate
from benchmarks.parity_timing._comparator import reference_parity, rmse

REPO = Path(__file__).resolve().parents[2]
CATALOG_IDS = {"pls": "models.pls.pls_regression", "pcr": "models.pls.pcr"}
REFERENCE_TOLERANCE = 1e-8
BINDING_TOLERANCE = 1e-12
REFERENCE_VERSIONS = {"numpy": "1.26.4", "scipy": "1.11.4", "scikit-learn": "1.4.2"}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def encode_array(array: np.ndarray) -> bytes:
    stream = io.BytesIO()
    dtype = "<i8" if np.issubdtype(array.dtype, np.integer) else "<f8"
    np.save(stream, np.ascontiguousarray(array, dtype=dtype), allow_pickle=False)
    return stream.getvalue()


def store_array(out: Path, array: np.ndarray) -> dict:
    raw = encode_array(array)
    sha = digest(raw)
    path = out / "arrays" / f"{sha}.npy"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(raw)
    return {"sha256": sha, "path": f"arrays/{sha}.npy", "shape": list(array.shape)}


def timing(samples_ms: list[float], scope: str) -> dict:
    warmup, *sample = samples_ms
    value = statistics.median(sample)
    return {
        "scope": scope, "unit": "ms", "value": value,
        "statistic": "single" if len(sample) == 1 else "median",
        "sample_count": len(sample), "samples": sample,
        "warmup_count": 1, "warmup_ms": warmup,
        "mad_ms": statistics.median(abs(ms - value) for ms in sample) if len(sample) > 1 else None,
    }


def linked_native_library(binary: Path, env: dict[str, str] | None = None) -> Path | None:
    """Identify the libn4m resolved by the standalone ELF endpoint."""
    if platform.system() != "Linux":
        return None
    linked = subprocess.check_output(["ldd", binary], text=True, env=env, timeout=30)
    match = re.search(r"^\s*libn4m\.so[^ ]* => (.+?) \(0x[0-9a-f]+\)$", linked, re.MULTILINE)
    if not match:
        raise ValueError("native endpoint did not resolve libn4m")
    return Path(match[1])


def native_library_sha256(binary: Path, env: dict[str, str] | None = None) -> str | None:
    library = linked_native_library(binary, env)
    return digest(library.read_bytes()) if library else None


def native_request(scenario: Scenario, inputs: dict, repeats: int) -> str:
    padding = 3 if scenario.layout == "row-padded" else 0
    train, target, evaluate = (inputs[name] for name in ("x_train", "y_train", "x_eval"))
    header = (f"{scenario.method} {len(train)} {train.shape[1]} {target.shape[1]} "
              f"{len(evaluate)} {padding} {scenario.components} {repeats}\n")
    stream = io.StringIO()
    stream.write(header)
    for matrix in (train, target, evaluate):
        np.savetxt(stream, matrix, fmt="%.17g")
    return stream.getvalue()


def native_run(binary: Path, scenario: Scenario, inputs: dict, repeats: int,
               *, env: dict[str, str] | None = None):
    result = subprocess.run([binary], input=native_request(scenario, inputs, repeats),
                            text=True, capture_output=True,
                            timeout=180, check=False, env=env)
    if result.returncode:
        # Keep the location-independent ABI status and context diagnostic.
        return None, {"status": "error", "reason": result.stderr.strip()}
    pred, runtime = decode_native_response(result.stdout, inputs)
    return pred, {
        **runtime,
        "endpoint_sha256": digest(binary.read_bytes()),
        "native_library_sha256": native_library_sha256(binary, env),
    }


def decode_native_response(output: str, inputs: dict) -> tuple[np.ndarray, dict]:
    version, revision, build_info, compiler, threads, runs, *values = output.splitlines()
    pred = np.asarray(values, dtype=np.float64).reshape(
        len(inputs["x_eval"]), inputs["y_train"].shape[1])
    return pred, {
        "status": "measured", "library": "libn4m", "version": version,
        "library_revision": revision or None, "build_capabilities": build_info.strip(),
        "compiler_version": compiler,
        "effective_threads": int(threads),
        "predict_symbol": "n4m_model_predict",
        "timing": timing([float(run) for run in runs.split()], "native fit and predict"),
    }


def python_run(scenario: Scenario, inputs: dict, repeats: int):
    import pls4all
    from pls4all._ffi import lib

    def layout(matrix):
        if scenario.layout == "contiguous":
            return matrix
        padded = np.empty((matrix.shape[0], matrix.shape[1] + 3))
        padded[:, :matrix.shape[1]] = matrix
        return padded[:, :matrix.shape[1]]

    train, target, evaluate = (layout(inputs[name]) for name in ("x_train", "y_train", "x_eval"))
    with pls4all.Context() as ctx, pls4all.Config() as cfg:
        ctx.num_threads = 1
        cfg.n_components = scenario.components
        cfg.algorithm = pls4all.Algorithm.PLS_REGRESSION if scenario.method == "pls" else pls4all.Algorithm.PCR
        cfg.solver = pls4all.Solver.SIMPLS if scenario.method == "pls" else pls4all.Solver.SVD
        cfg.deflation = pls4all.Deflation.REGRESSION
        cfg.center_x = cfg.center_y = True
        cfg.scale_x = cfg.scale_y = False
        runs = []
        for _ in range(repeats + 1):
            started = time.perf_counter_ns()
            with pls4all.Model.fit(ctx, cfg, train, target) as model:
                pred = model.predict(ctx, evaluate)
                runs.append((time.perf_counter_ns() - started) / 1e6)
        effective_threads = ctx.num_threads
    return pred, {
        "status": "measured", "library": "pls4all", "version": pls4all.__version__,
        "native_version": pls4all.version(), "library_revision": lib.n4m_get_git_revision().decode() or None,
        "native_library_sha256": digest(Path(lib._name).read_bytes()),
        "predict_symbol": "pls4all.Model.predict", "effective_threads": effective_threads,
        "timing": timing(runs, "Python binding fit and predict"),
    }


def sklearn_run(scenario: Scenario, inputs: dict, repeats: int):
    import sklearn
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from threadpoolctl import threadpool_info, threadpool_limits

    train, target, evaluate = (inputs[name] for name in ("x_train", "y_train", "x_eval"))
    if scenario.method == "pls":
        estimator = PLSRegression(n_components=scenario.components, scale=False)
        symbol = "sklearn.cross_decomposition.PLSRegression(scale=False)"
    else:
        estimator = make_pipeline(PCA(n_components=scenario.components, svd_solver="full"),
                                  LinearRegression())
        symbol = "sklearn.decomposition.PCA(svd_solver=full) + sklearn.linear_model.LinearRegression"

    runs = []
    with threadpool_limits(limits=1):
        for _ in range(repeats + 1):
            started = time.perf_counter_ns()
            pred = estimator.fit(train, target).predict(evaluate)
            runs.append((time.perf_counter_ns() - started) / 1e6)
        threadpools = [{key: value for key, value in pool.items() if key != "filepath"}
                       for pool in threadpool_info()]
    return pred, {
        "status": "measured", "library": "scikit-learn", "version": sklearn.__version__,
        "predict_symbol": symbol, "effective_threads": 1, "threadpools": threadpools,
        "timing": timing(runs, "reference fit and predict"),
    }


def language_run(route: str, scenario: Scenario, inputs: dict, repeats: int, rust: dict,
                 *, request_extra: dict | None = None):
    """Drive the normal binding entry points with the same serialized doubles."""
    drivers = Path(__file__).with_name("qualification_drivers")
    commands = {
        "r": ["Rscript", "--vanilla", drivers / "predict.R"],
        "js_wasm": ["node", drivers / "predict.mjs"],
        "octave": ["octave-cli", "--no-gui", "--quiet", "--norc", drivers / "predict_octave.m"],
    }
    languages = {"r": "R", "js_wasm": "JS/WASM", "octave": "Octave",
                 "rust_linked": "Rust", "rust_dynamic": "Rust"}
    names = {"r": "n4m", "js_wasm": "@nirs4all/methods", "octave": "+n4m",
             "rust_linked": "n4m", "rust_dynamic": "n4m"}
    if route in rust and rust[route] is not None:
        commands[route] = [rust[route]]
    if route not in commands or not shutil.which(commands[route][0]):
        raise FileNotFoundError(f"{route} binding driver or runtime unavailable")
    request = {"method": scenario.method, "components": scenario.components, "repeats": repeats,
               **(request_extra or {})}
    for key in ("x_train", "y_train", "x_eval"):
        value = inputs[key]
        request[key] = {"data": value.ravel().tolist(), "rows": value.shape[0],
                        "cols": value.shape[1]}
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "scenario.json"
        path.write_text(json.dumps(request, separators=(",", ":"), allow_nan=False))
        result = subprocess.run([*commands[route], path], cwd=REPO, check=False,
                                capture_output=True, text=True, timeout=180)
    if result.returncode:
        # Keep host paths out of the public record. The original process
        # diagnostic is still available in the invoking CI step.
        print(f"{route} {scenario.id}: {result.stderr.strip()}")
        raise RuntimeError(f"{route} exited with status {result.returncode}")
    response = json.loads(result.stdout.strip().splitlines()[-1])
    output = np.asarray(response.pop("output"), dtype=np.float64).reshape(
        response.pop("rows"), response.pop("cols"))
    samples = response.pop("samples_ms", None)
    if route in rust and response.get("linkage") != route.removeprefix("rust_"):
        raise ValueError(f"{route} ran with unexpected linkage")
    metadata = {**response, "language": languages[route], "library": names[route],
                "input_layout": "binding-specific dense matrix",
                "status": "measured", "timing": timing(samples, f"{route} binding fit and predict")
                if samples is not None else None}
    return output, metadata


def comparison(left: str, right: str, outputs: dict, tolerance: float) -> dict:
    result = reference_parity(outputs[left], outputs[right], tolerance)
    return {
        "left": left, "right": right, "metric": "rmse_rel",
        "denominator": "RMS of the right-hand operand",
        "absolute_protection": {"reference_rms_at_most": 1e-9, "rmse_abs_at_most": 1e-9},
        "value": result.rmse_rel if math.isfinite(result.rmse_rel) else None,
        "rmse_abs": result.rmse_abs if math.isfinite(result.rmse_abs) else None,
        "tolerance": tolerance,
        "status": "pass" if result.ok else "invalid_output" if result.note else "divergence",
        "reason": result.note or None,
    }


def qualify(scenario: Scenario, binary: Path, out: Path, repeats: int,
            bindings: list[str], rust: dict) -> dict:
    inputs = generate(scenario)
    cell = {"method": scenario.method, "catalog_id": CATALOG_IDS[scenario.method],
            "operation": "fit_predict",
            "scenario": {**asdict(scenario), "generator_version": 1, "rng": "PCG64",
                         "inputs": {name: store_array(out, values)
                                    for name, values in inputs.items()}},
            "operands": {}, "comparisons": []}
    try:
        native, info = native_run(binary, scenario, inputs, repeats)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        native, info = None, {"status": "error", "reason": type(exc).__name__}
    cell["operands"]["native_c_abi"] = {"language": "C++", **info}
    if scenario.refusal is not None:
        # N4M_ERR_INVALID_ARGUMENT, from the component setter for n_components=0.
        cell["status"] = ("expected_refusal" if info.get("reason", "").split()[:3] == ["STATUS", "1", "components"]
                          else "unexpected_result")
        return cell
    if native is None:
        cell["status"] = "native_error"
        return cell
    outputs = {"native_c_abi": native}
    for key in ["sklearn", *bindings]:
        try:
            if key == "sklearn":
                outputs[key], metadata = sklearn_run(scenario, inputs, repeats)
            elif key == "python":
                prediction, metadata = python_run(scenario, inputs, repeats)
                if info["native_library_sha256"] != metadata["native_library_sha256"]:
                    raise ValueError("native endpoint and Python resolved different libn4m files")
                outputs[key] = prediction
            else:
                outputs[key], metadata = language_run(key, scenario, inputs, repeats, rust)
            cell["operands"][key] = {"language": "Python", **metadata}
        except Exception as exc:  # noqa: BLE001
            status = "required_runtime_missing" if isinstance(exc, (ImportError, FileNotFoundError)) else "error"
            reason = str(exc) if isinstance(exc, ValueError) and str(exc).startswith(
                "native endpoint and Python") else type(exc).__name__
            cell["operands"][key] = {"status": status, "reason": reason}
    for name, values in outputs.items():
        cell["operands"][name]["output"] = store_array(out, values)
        error = rmse(values, inputs["y_eval"]) if values.shape == inputs["y_eval"].shape else math.nan
        cell["operands"][name]["score"] = {
            "metric": "heldout_rmse", "unit": "synthetic target units",
            "sample_count": len(inputs["y_eval"]), "target_count": scenario.targets,
            "value": error if math.isfinite(error) else None,
        }
    edges = [("native_c_abi", "sklearn", REFERENCE_TOLERANCE)]
    for binding in bindings:
        edges.extend([
            (binding, "sklearn", REFERENCE_TOLERANCE),
            (binding, "native_c_abi", 1e-9 if binding == "js_wasm" else BINDING_TOLERANCE),
        ])
    for left, right, tol in edges:
        record = (comparison(left, right, outputs, tol) if {left, right} <= outputs.keys()
                  else {"left": left, "right": right, "status": "required_operand_missing"})
        cell["comparisons"].append(record)
    cell["status"] = "pass" if all(c["status"] == "pass" for c in cell["comparisons"]) else "fail"
    return cell


def main(argv: list[str] | None = None) -> int:
    import importlib.metadata as md

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True, help="n4m_qualify_predict executable")
    parser.add_argument("--out", type=Path, required=True, help="evidence directory")
    parser.add_argument("--profile", choices=["pr", "release"], default="pr")
    parser.add_argument("--scenario", choices=[scenario.id for scenario in SCENARIOS])
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--bindings", nargs="+", default=["python"],
                        choices=["python", "js_wasm", "r", "octave", "rust_linked", "rust_dynamic"])
    parser.add_argument("--rust-linked", type=Path)
    parser.add_argument("--rust-dynamic", type=Path)
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    installed = {name: md.version(name) for name in REFERENCE_VERSIONS}
    if installed != REFERENCE_VERSIONS:
        parser.error("install parity/environments/env-py-sklearn-1.4/requirements.lock")
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()

    rust = {"rust_linked": args.rust_linked, "rust_dynamic": args.rust_dynamic}
    bindings = list(dict.fromkeys(args.bindings))
    selected = [s for s in SCENARIOS if s.id == args.scenario or
                (args.scenario is None and args.profile in s.profiles)]
    evidence = {
        "schema_version": 1, "release_sha": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--porcelain")),
        "run_id": str(uuid.uuid4()), "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile if args.scenario is None else "single_scenario",
        "host": {**execution_host(), "python": platform.python_version()},
        "reference_environment": installed,
        "cells": [qualify(s, args.native.resolve(), args.out, args.samples, bindings, rust)
                  for s in selected],
    }
    artifact = args.out / "predict-evidence-v1.json"
    artifact.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    for cell in evidence["cells"]:
        print(f"{cell['scenario']['id']:31} {cell['status']}")
    return int(any(c["status"] not in {"pass", "expected_refusal"} for c in evidence["cells"]))


if __name__ == "__main__":
    raise SystemExit(main())
