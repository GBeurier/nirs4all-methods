"""Qualify Linux CPU builds on identical held-out inputs and record invoked kernels.

``--cuda`` writes a separate receipt for a CUDA build instead. It runs the same
three scenarios through the same native endpoint, compares the build with the
portable one and with scikit-learn, and records a successful cuBLAS call from
libn4m seen by a forwarding witness. It carries no timing at all.

``--build-revision`` names the revision the libraries were built from when the
harness runs from another checkout. Every endpoint must report it and every
library file must embed it. The receipt keeps ``release_sha`` for that build
revision, adds ``harness_revision`` for the checkout that ran the tool, and
takes ``source_dirty`` from that checkout's own git status.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.cross_binding.execution_host import execution_host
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
from benchmarks.cross_binding.replay_evidence import read_output, replay


@dataclass(frozen=True)
class Variant:
    name: str
    blas: int
    openmp: int
    threads: int
    cuda: int = 0


VARIANTS = {
    "native_c_abi": Variant("Portable libn4m", 0, 0, 1),
    "native_blas": Variant("BLAS libn4m", 1, 0, 1),
    "native_openmp": Variant("OpenMP libn4m", 0, 1, 2),
    "native_blas_openmp": Variant("BLAS + OpenMP libn4m", 1, 1, 2),
}
BASELINE = "native_c_abi"
CUDA = "native_cuda"
CUDA_VARIANT = Variant("CUDA libn4m", 0, 0, 1, cuda=1)
ARTIFACT = "compute-variants-evidence-v1.json"
CUDA_ARTIFACT = "compute-variants-cuda-evidence-v1.json"
KERNEL = "LAPACKE_dsyevd"
CUDA_KERNELS = ("cublasDgemm_v2", "cublasDgemv_v2")
AOM = Scenario("aom-ridge-normal-tall-v1", "aom_ridge", 64, 24, 1, 3, "normal", 81)
VARIANT_SCENARIOS = tuple(
    case for case in SCENARIOS if case.id in {"pls-normal-tall-v1", "pcr-heavy-tall-v1"}
) + (AOM,)
TOLERANCE = 1e-8


def require_build_revision(revision: str, reported: str | None, library: Path) -> None:
    """Accept a build only when its endpoint reports ``revision`` and its library file embeds it."""
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("the build revision must be a full commit hash")
    if reported != revision:
        raise ValueError(f"the endpoint reports revision {reported}, not {revision}")
    if revision.encode() not in library.read_bytes():
        raise ValueError(f"{library.name} does not embed revision {revision}")


def environment(variant: Variant, device: str | None = None) -> dict[str, str]:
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
    if variant.cuda:
        env["CUDA_VISIBLE_DEVICES"] = device
    return env


def linked_libraries(binary: Path, env: dict[str, str]) -> tuple[Path, list[dict]]:
    output = subprocess.check_output(["ldd", binary], text=True, env=env, timeout=30)
    paths = dict(re.findall(r"^\s*(\S+) => (\S+) \(0x[0-9a-f]+\)$", output, re.MULTILINE))
    native = next(Path(path) for name, path in paths.items() if name.startswith("libn4m.so"))
    relevant = ("libn4m", "libblas", "libopenblas", "libgomp", "libomp", "liblapack", "libmkl",
                "libcublas", "libcusolver")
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


def observe_cublas(binary: Path, library: Path, request: str, env: dict, witness: Path) -> dict:
    """Observe a successful cuBLAS call from libn4m in a separate, untimed run of the endpoint.

    The witness is ``sdk_backend_audit.c`` built with ``N4M_TRACE_CUDA``. It forwards every call
    to the cuBLAS library libn4m links and reports the first one that returns success.
    """
    linked = subprocess.check_output(["ldd", library], text=True, env=env, timeout=30)
    provider = re.search(r"^\s*libcublas\.so\S* => (\S+) \(0x[0-9a-f]+\)$", linked, re.MULTILINE)
    if not provider:
        return {"symbol": CUDA_KERNELS[0], "status": "unavailable", "reason": "libn4m links no cuBLAS"}
    probe = subprocess.run([binary], input=request, capture_output=True, text=True, timeout=300,
                           env={**env, "LD_PRELOAD": str(witness.resolve()),
                                "N4M_WITNESS_CUDA": provider[1]}, check=True)
    match = re.search(r"^N4M_SDK_BACKEND cublas (\S+) (.+)$", probe.stderr, re.MULTILINE)
    return {
        "symbol": match[1] if match else CUDA_KERNELS[0], "status": "observed" if match else "unwitnessed",
        "evidence": "separate run with a successful forwarded cuBLAS call from libn4m",
        "provider": Path(match[2]).name if match else None,
        "provider_sha256": digest(Path(match[2]).read_bytes()) if match else None,
        "witness_sha256": digest(witness.read_bytes()),
    }


def qualify(scenario: Scenario, binaries: dict[str, Path], out: Path, samples: int,
            revision: str, variants: dict[str, Variant] = VARIANTS, cuda: dict | None = None) -> dict:
    """Run ``variants`` on one scenario; ``cuda`` holds the witness and device of a CUDA profile."""
    inputs = generate(scenario)
    receipt = {**asdict(scenario), "generator_version": 1, "rng": "PCG64",
               "inputs": {name: store_array(out, values) for name, values in inputs.items()}}
    if scenario == AOM:
        receipt.update(head="ridge", alphas=[0.01, 0.1, 1.0], cv=3, max_depth=1)
    results, operands = {}, {}
    for key, variant in variants.items():
        binary = binaries[key]
        env = environment(variant, cuda and cuda["device"])
        info = {"library": variant.name, "language": "C++"}
        try:
            library, linkage = linked_libraries(binary, env)
            prediction, runtime = native_run(binary, scenario, inputs, 1 if cuda else samples, env=env)
            if prediction is None:
                raise ValueError(runtime["reason"])
            info.update(runtime, library=variant.name, linked_libraries=linkage,
                        omp_num_threads=variant.threads, omp_dynamic=False, blas_num_threads=1)
            flags = f";blas={variant.blas};openmp={variant.openmp};cuda={variant.cuda}"
            require_build_revision(revision, info["library_revision"], library)
            if not (info["library_revision"] == revision and info["build_capabilities"].endswith(flags)
                    and info["effective_threads"] == variant.threads):
                raise ValueError("runtime revision, capabilities or context thread count mismatch")
            if scenario == AOM:
                info["predict_symbol"] = "n4m_estimator_predict"
            if variant.cuda:
                info["cuda_visible_devices"] = cuda["device"]
                witness = info["kernel_witness"] = observe_cublas(
                    binary, library, native_request(scenario, inputs, 1), env, cuda["witness"])
                if witness["status"] != "observed" or witness["provider_sha256"] not in {
                    item["sha256"] for item in linkage
                }:
                    raise ValueError("no cuBLAS call from the linked provider was observed")
            elif scenario == AOM:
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
    edges = [(key, BASELINE, TOLERANCE) for key in variants if key != BASELINE]
    if scenario != AOM:
        output, reference = sklearn_run(scenario, inputs, samples)
        results["sklearn"] = output
        operands["sklearn"] = {
            "language": "Python", **reference, "output": store_array(out, output),
            "score": {"metric": "heldout_rmse", "unit": "synthetic target units",
                      "value": rmse(output, inputs["y_eval"])},
        }
        edges.extend((key, "sklearn", REFERENCE_TOLERANCE) for key in variants)
    if cuda:  # a CUDA receipt establishes identity and agreement, never speed
        operands = {name: {key: value for key, value in operand.items() if key != "timing"}
                    for name, operand in operands.items()}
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


def cuda_device(selector: str) -> dict:
    """Name the GPU a CUDA receipt ran on, as the driver reports it."""
    fields = ("uuid", "name", "compute_cap", "driver_version")
    rows = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu=index,{','.join(fields)}", "--format=csv,noheader"], text=True, timeout=30)
    for row in rows.splitlines():
        index, *values = [part.strip() for part in row.split(",")]
        if selector in {index, values[0]}:
            return {"index": int(index), **dict(zip(fields, values, strict=True))}
    raise ValueError(f"no GPU matches {selector}")


def cuda_issues(row: dict, revision: str) -> list[str]:
    """Return what keeps a CUDA receipt cell from identifying its build, empty when it does.

    The cell must hold the portable and the CUDA operand, each measured at ``revision`` through
    the endpoint's own build report, with no timing; the CUDA operand must carry the cuBLAS call
    witness of a provider it links, and the passing comparisons must be exactly those expected.
    """
    errors = []
    operands = row.get("operands", {})
    ordinary = row["scenario"]["id"] != AOM.id
    expected = {(CUDA, BASELINE)} | ({(CUDA, "sklearn"), (BASELINE, "sklearn")} if ordinary else set())
    if Counter((edge["left"], edge["right"]) for edge in row["comparisons"]
               if edge["status"] == "pass") != Counter(expected):
        errors.append("failed, missing or duplicate comparisons")
    for key, variant in ((BASELINE, VARIANTS[BASELINE]), (CUDA, CUDA_VARIANT)):
        operand = operands.get(key, {})
        flags = f";blas={variant.blas};openmp={variant.openmp};cuda={variant.cuda}"
        if (operand.get("status") != "measured" or operand.get("library_revision") != revision
                or not operand.get("build_capabilities", "").endswith(flags)
                or operand.get("effective_threads") != variant.threads
                or not operand.get("linked_libraries") or not operand.get("output")
                or not all(re.fullmatch(r"[a-f0-9]{64}", str(operand.get(name)))
                           for name in ("native_library_sha256", "endpoint_sha256"))):
            errors.append(f"{key} has incomplete runtime or build evidence")
    if any("timing" in operand for operand in operands.values()):
        errors.append("a CUDA receipt must not carry timing")
    cuda = operands.get(CUDA, {})
    witness = cuda.get("kernel_witness", {})
    if (cuda.get("native_library_sha256") == operands.get(BASELINE, {}).get("native_library_sha256")
            or witness.get("status") != "observed" or witness.get("symbol") not in CUDA_KERNELS
            or witness.get("provider_sha256") not in {
                item["sha256"] for item in cuda.get("linked_libraries", ())
                if item["soname"].startswith("libcublas")}):
        errors.append("no cuBLAS call from the linked provider was observed in a distinct build")
    return [f"{row['scenario']['id']}: {error}" for error in errors]


def verify_cuda_receipt(path: Path, receipt: dict, portable_sha: str | None = None) -> None:
    """Recheck the device, builds and measured deltas from the staged native CUDA receipt."""
    device = receipt.get("cuda_device", {})
    if (receipt.get("schema_version") != 1 or receipt.get("profile") != "linux-cuda-compute-variants"
            or receipt.get("source_dirty") is not False or not receipt.get("cells")
            or not all(device.get(key) for key in ("name", "compute_cap", "driver_version"))):
        raise ValueError(f"{path.name}: incomplete CUDA build or device evidence")
    for cell in receipt["cells"]:
        if issues := cuda_issues(cell, receipt["release_sha"]):
            raise ValueError(f"{path.name}: {'; '.join(issues)}")
        if cell.get("status") != "pass" or any(edge["status"] != "pass" for edge in cell["comparisons"]):
            raise ValueError(f"{path.name}: its CUDA comparisons must all pass")
        if portable_sha is not None and cell["operands"][BASELINE]["native_library_sha256"] != portable_sha:
            raise ValueError(f"{path.name}: the portable baseline uses another library build")
        for descriptor in cell["scenario"]["inputs"].values():
            read_output(path.parent, descriptor)
        for edge in cell["comparisons"]:
            measured = replay(path.parent, cell, edge)
            if (measured["status"] != edge["status"]
                    or not all(isinstance(value, (int, float)) for value in (measured.get("value"), edge.get("value")))
                    or not math.isclose(measured["value"], edge["value"], rel_tol=1e-12)):
                raise ValueError(f"{path.name}: {edge['left']}/{edge['right']} differs from its stored outputs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portable", type=Path, required=True)
    parser.add_argument("--blas", type=Path)
    parser.add_argument("--openmp", type=Path)
    parser.add_argument("--blas-openmp", type=Path)
    parser.add_argument("--cuda", type=Path, help="CUDA endpoint; writes the separate CUDA receipt")
    parser.add_argument("--cuda-witness", type=Path, help="sdk_backend_audit.c built with N4M_TRACE_CUDA")
    parser.add_argument("--cuda-device", help="GPU index or UUID, exported as CUDA_VISIBLE_DEVICES")
    parser.add_argument("--build-revision", help="commit the libraries were built from (default: this checkout)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    cpu = (args.blas, args.openmp, args.blas_openmp)
    if args.cuda:
        if any(cpu) or not (args.cuda_witness and args.cuda_device):
            parser.error("--cuda takes --portable, --cuda-witness and --cuda-device alone")
    elif not all(cpu) or args.cuda_witness or args.cuda_device:
        parser.error("give --blas, --openmp and --blas-openmp, or --cuda with its witness and device")
    if platform.system() != "Linux":
        parser.error("this qualification uses the Linux ELF loader")
    installed = {name: importlib.metadata.version(name) for name in REFERENCE_VERSIONS}
    if installed != REFERENCE_VERSIONS:
        parser.error("install parity/environments/env-py-sklearn-1.4/requirements.lock")
    harness = git("rev-parse", "HEAD")
    revision = args.build_revision or harness
    args.out.mkdir(parents=True, exist_ok=True)
    options = {}
    if args.cuda:
        profile, artifact, variants = "linux-cuda-compute-variants", CUDA_ARTIFACT, {
            BASELINE: VARIANTS[BASELINE], CUDA: CUDA_VARIANT}
        binaries = {BASELINE: args.portable, CUDA: args.cuda}
        options = {"variants": variants, "cuda": {"witness": args.cuda_witness, "device": args.cuda_device}}
    else:
        profile, artifact, variants = "linux-cpu-compute-variants", ARTIFACT, VARIANTS
        binaries = dict(zip(VARIANTS, (args.portable, *cpu), strict=True))
    evidence = {
        "schema_version": 1, "profile": profile,
        "release_sha": revision, "source_dirty": bool(git("status", "--porcelain")),
        **({"harness_revision": harness} if args.cuda or args.build_revision else {}),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_environment": installed,
        "host": execution_host(),
        **({"cuda_device": cuda_device(args.cuda_device)} if args.cuda else {}),
        "cells": [qualify(case, binaries, args.out, args.samples, revision, **options)
                  for case in VARIANT_SCENARIOS],
    }
    (args.out / artifact).write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    for cell in evidence["cells"]:
        print(f"{cell['scenario']['id']}: {cell['status']}")
        for key, operand in cell["operands"].items():
            if operand["status"] == "error":
                print(f"  {key}: {operand['reason']}")
        if args.cuda:
            for issue in cuda_issues(cell, revision):
                print(f"  {issue}")
    return int(any(cell["status"] != "pass" or (args.cuda and cuda_issues(cell, revision))
                   for cell in evidence["cells"]))


if __name__ == "__main__":
    raise SystemExit(main())
