"""Qualify Linux CPU builds on identical held-out inputs and record invoked kernels."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.cross_binding.qualify_predict import (
    CATALOG_IDS,
    REFERENCE_TOLERANCE,
    REFERENCE_VERSIONS,
    REPO,
    SCENARIOS,
    Scenario,
    comparison,
    digest,
    generate,
    native_request,
    native_run,
    rmse,
    sklearn_run,
    store_array,
)


@dataclass(frozen=True)
class Variant:
    name: str
    blas: int
    openmp: int
    threads: int


VARIANTS = {
    "native_c_abi": Variant("Portable libn4m", 0, 0, 1),
    "native_blas": Variant("BLAS libn4m", 1, 0, 1),
    "native_openmp": Variant("OpenMP libn4m", 0, 1, 2),
    "native_blas_openmp": Variant("BLAS + OpenMP libn4m", 1, 1, 2),
}
BASELINE = "native_c_abi"
ARTIFACT = "compute-variants-evidence-v1.json"
KERNEL = "LAPACKE_dsyevd"
AOM = Scenario("aom-ridge-normal-tall-v1", "aom_ridge", 64, 24, 1, 3, "normal", 81)
VARIANT_SCENARIOS = tuple(
    case for case in SCENARIOS if case.id in {"pls-normal-tall-v1", "pcr-heavy-tall-v1"}
) + (AOM,)
TOLERANCE = 1e-8


def environment(variant: Variant) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("LD_AUDIT", "LD_BIND_NOW", "LD_DEBUG", "LD_DEBUG_OUTPUT", "LD_PRELOAD"):
        env.pop(key, None)
    env.update(
        N4M_QUALIFICATION_THREADS=str(variant.threads),
        OMP_NUM_THREADS=str(variant.threads),
        OMP_DYNAMIC="FALSE",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        LC_ALL="C",
    )
    return env


def linked_libraries(binary: Path, env: dict[str, str]) -> tuple[Path, list[dict]]:
    output = subprocess.check_output(["ldd", binary], text=True, env=env, timeout=30)
    paths = dict(re.findall(r"^\s*(\S+) => (\S+) \(0x[0-9a-f]+\)$", output, re.MULTILINE))
    native = next(Path(path) for name, path in paths.items() if name.startswith("libn4m.so"))
    relevant = ("libn4m", "libblas", "libopenblas", "libgomp", "libomp", "liblapack", "libmkl")
    libraries = [
        {"soname": name, "sha256": digest(Path(path).read_bytes())}
        for name, path in sorted(paths.items())
        if name.startswith(relevant)
    ]
    return native, libraries


def observe_lapacke(binary: Path, library: Path, inputs: dict, env: dict) -> dict:
    """Observe a successful backend call in a separate, untimed AOM Ridge fit."""
    symbols = subprocess.check_output(["nm", "-D", "--undefined-only", library], text=True,
                                      env=env, timeout=30)
    if not re.search(rf"\bU {KERNEL}(?:@\S+)?$", symbols, re.MULTILINE):
        return {"symbol": KERNEL, "status": "unavailable", "reason": "libn4m has no LAPACKE import"}
    witness = binary.with_name("libn4m_lapacke_witness.so")
    if not witness.is_file():
        raise ValueError("the AOM Ridge LAPACKE call witness was not built")
    probe = subprocess.run([binary], input=native_request(AOM, inputs, 1), capture_output=True,
                           text=True, timeout=120, env={**env, "LD_PRELOAD": str(witness.resolve())},
                           check=True)
    match = re.search(r"^N4M_LAPACKE_CALL (.+)$", probe.stderr, re.MULTILINE)
    return {
        "symbol": KERNEL, "status": "observed" if match else "unwitnessed",
        "evidence": "separate AOM Ridge run with a successful forwarded LAPACKE call",
        "provider": Path(match[1]).name if match else None,
        "provider_sha256": digest(Path(match[1]).read_bytes()) if match else None,
        "witness_sha256": digest(witness.read_bytes()),
    }


def qualify(scenario: Scenario, binaries: dict[str, Path], out: Path, samples: int,
            revision: str) -> dict:
    inputs = generate(scenario)
    receipt = {**asdict(scenario), "generator_version": 1, "rng": "PCG64",
               "inputs": {name: store_array(out, values) for name, values in inputs.items()}}
    if scenario == AOM:
        receipt.update(head="ridge", alphas=[0.01, 0.1, 1.0], cv=3, max_depth=1)
    results, operands = {}, {}
    for key, variant in VARIANTS.items():
        binary = binaries[key]
        env = environment(variant)
        info = {"library": variant.name, "language": "C++"}
        try:
            library, linkage = linked_libraries(binary, env)
            prediction, runtime = native_run(binary, scenario, inputs, samples, env=env)
            if prediction is None:
                raise ValueError(runtime["reason"])
            info.update(runtime, library=variant.name, linked_libraries=linkage,
                        omp_num_threads=variant.threads, omp_dynamic=False, blas_num_threads=1)
            flags = f";blas={variant.blas};openmp={variant.openmp};cuda=0"
            if not (info["library_revision"] == revision and info["build_capabilities"].endswith(flags)
                    and info["effective_threads"] == variant.threads):
                raise ValueError("runtime revision, capabilities or context thread count mismatch")
            if scenario == AOM:
                info["predict_symbol"] = "n4m_estimator_predict"
                witness = observe_lapacke(binary, library, inputs, env)
                info["kernel_witness"] = witness
                expected = "observed" if variant.blas else "unavailable"
                if witness["status"] != expected:
                    raise ValueError(f"LAPACKE evidence: expected {expected}, got {witness['status']}")
                if variant.blas and witness["provider_sha256"] not in {
                    item["sha256"] for item in linkage
                }:
                    raise ValueError("the observed LAPACKE provider was not linked by the timed endpoint")
            score = rmse(prediction, inputs["y_eval"])
            info["output"] = store_array(out, prediction)
            info["score"] = {"metric": "heldout_rmse", "unit": "synthetic target units", "value": score}
            results[key] = prediction
        except (OSError, ValueError, StopIteration, subprocess.SubprocessError) as error:
            info.update(status="error", reason=str(error))
        operands[key] = info
    edges = [(key, BASELINE, TOLERANCE) for key in VARIANTS if key != BASELINE]
    if scenario != AOM:
        output, reference = sklearn_run(scenario, inputs, samples)
        results["sklearn"] = output
        operands["sklearn"] = {
            "language": "Python", **reference, "output": store_array(out, output),
            "score": {"metric": "heldout_rmse", "unit": "synthetic target units",
                      "value": rmse(output, inputs["y_eval"])},
        }
        edges.extend((key, "sklearn", REFERENCE_TOLERANCE) for key in VARIANTS)
    comparisons = [
        comparison(left, right, results, tolerance)
        if left in results and right in results
        else {"left": left, "right": right, "status": "required_operand_missing"}
        for left, right, tolerance in edges
    ]
    return {
        "method": scenario.method, "catalog_id": CATALOG_IDS.get(scenario.method, "aom_pop.calibration"),
        "operation": "fit_predict", "scenario": receipt, "operands": operands,
        "comparisons": comparisons,
        "status": "pass" if all(edge["status"] == "pass" for edge in comparisons) else "fail",
    }


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", type=Path, required=True)
    parser.add_argument("--blas", type=Path, required=True)
    parser.add_argument("--openmp", type=Path, required=True)
    parser.add_argument("--blas-openmp", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    if platform.system() != "Linux":
        parser.error("this qualification uses the Linux ELF loader")
    installed = {name: importlib.metadata.version(name) for name in REFERENCE_VERSIONS}
    if installed != REFERENCE_VERSIONS:
        parser.error("install parity/environments/env-py-sklearn-1.4/requirements.lock")
    revision = git("rev-parse", "HEAD")
    args.out.mkdir(parents=True, exist_ok=True)
    binaries = dict(zip(VARIANTS, (args.portable, args.blas, args.openmp, args.blas_openmp),
                        strict=True))
    evidence = {
        "schema_version": 1, "profile": "linux-cpu-compute-variants",
        "release_sha": revision, "source_dirty": bool(git("status", "--porcelain")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_environment": installed,
        "host": {"os": platform.platform(), "architecture": platform.machine(),
                 "cpu": platform.processor() or None, "device": "CPU"},
        "cells": [qualify(case, binaries, args.out, args.samples, revision)
                  for case in VARIANT_SCENARIOS],
    }
    (args.out / ARTIFACT).write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    for cell in evidence["cells"]:
        print(f"{cell['scenario']['id']}: {cell['status']}")
        for key, operand in cell["operands"].items():
            if operand["status"] == "error":
                print(f"  {key}: {operand['reason']}")
    return int(any(cell["status"] != "pass" for cell in evidence["cells"]))


if __name__ == "__main__":
    raise SystemExit(main())
