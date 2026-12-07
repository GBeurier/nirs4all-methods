"""Measure standalone C++ spectral transform parity across Linux CPU builds."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.qualify_compute_variants import (
    BASELINE,
    CUDA,
    CUDA_VARIANT,
    VARIANTS,
    cuda_device, environment,
    git,
    linked_libraries,
)
from benchmarks.cross_binding.qualify_predict import REPO, digest, store_array, timing
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.cross_binding.spectral_estimator_probe import (
    ENCODER_METHOD,
    EPO_METHOD,
    SOURCE,
    SYMBOL,
    TIMING_SCOPE,
    find_probe,
    probe_transform,
    transform_symbol,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    canonical_scores,
    gram_matrix,
)

ARTIFACT = "spectral-cpu-variants-evidence-v1.json"
PRESETS = ("dev-release", "blas-on", "omp-on", "blas-omp")
RTOL = 1e-10
ATOL = 1e-12


def identify_build(build: Path, key: str, preset: str, revision: str, *, device=None) -> dict:
    variant = CUDA_VARIANT if key == CUDA else VARIANTS[key]
    gpu = cuda_device(device) if variant.cuda else None
    library = (build / preset / "cpp/src/libn4m.so").resolve(strict=True)
    probe = find_probe(library)
    env = environment(variant, gpu["uuid"] if gpu else None)
    linked, linkage = linked_libraries(probe, env)
    identity = subprocess.check_output(
        [str(probe), "--identity"], env=env, encoding="utf-8", timeout=30
    )
    loaded, observed_revision, version, capabilities = identity.split("\n", 3)
    capabilities = capabilities.strip()
    flags = f";blas={variant.blas};openmp={variant.openmp};cuda={variant.cuda}"
    if (
        linked.resolve() != library
        or Path(loaded).resolve() != library
        or observed_revision != revision
        or not capabilities.endswith(flags)
        or not version
    ):
        raise ValueError(
            f"{preset}: wrong loaded libn4m, revision or backend capabilities"
        )
    return {
        "probe": probe,
        "library_path": library,
        "env": env,
        "metadata": {
            "language": "C++",
            "library": variant.name,
            "library_revision": observed_revision,
            "library_version": version,
            "library_sha256": digest(library.read_bytes()),
            "native_probe_sha256": digest(probe.read_bytes()),
            "build_capabilities": capabilities,
            "build_preset": preset,
            "linked_libraries": linkage,
            "effective_threads": variant.threads,
            "omp_num_threads": variant.threads,
            "blas_num_threads": 1,
            "symbol": SYMBOL,
            **({"cuda_device": gpu} if gpu else {}),
        },
    }


def qualify(case: dict, source: Path, out: Path, builds: dict, samples: int) -> dict:
    scenario = case["scenario"]
    inputs = {
        name: read_output(source, descriptor)
        for name, descriptor in scenario["inputs"].items()
    }
    method = case["method"]
    row = {
        "method": method,
        "operation": case["operation"],
        "source_kind": "native_cpu_variants",
        "scenario": {
            **scenario,
            "inputs": {
                name: store_array(out, values) for name, values in inputs.items()
            },
        },
        "operands": {},
        "comparisons": [],
    }
    output_axis = "axis" in case["operands"][BASELINE]
    evaluation_target = inputs.get("y_eval")
    for key, build in builds.items():
        metadata = build["metadata"].copy()
        metadata["symbol"] = transform_symbol(method, inputs)
        threads = metadata["effective_threads"]
        if method == EPO_METHOD and evaluation_target is not None:
            # The dedicated EPO lifecycle has no context-level thread control.
            del metadata["effective_threads"]
            threads = None
        try:
            elapsed = []
            for _ in range(samples + 1):
                values, milliseconds = probe_transform(
                    build["probe"],
                    build["library_path"],
                    metadata["library_revision"],
                    metadata["library_version"],
                    method,
                    scenario["parameters"],
                    inputs["X"],
                    inputs.get("X_eval", inputs["X"]),
                    inputs.get("y"),
                    inputs.get("axis"),
                    output_axis,
                    evaluation_target,
                    target_domain=inputs.get("X_target"),
                    env=build["env"],
                    threads=threads,
                )
                elapsed.append(milliseconds)
            if output_axis:
                values, axis = values
            if method.endswith(("_pca", "_svd")):
                values = canonical_scores(values)
            if method == ENCODER_METHOD and scenario["parameters"]["kind"] == 0:
                values = gram_matrix(values)
            operand = {
                **metadata,
                "status": "measured",
                "output": store_array(out, values),
                "timing": timing(elapsed, TIMING_SCOPE),
            }
            if output_axis:
                operand["axis"] = store_array(out, axis)
        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as error:
            detail = (
                error.stderr
                if isinstance(error, subprocess.CalledProcessError)
                else str(error)
            )
            operand = {**metadata, "status": "execution_error", "reason": detail}
        row["operands"][key] = operand

    for key in builds:
        if key == BASELINE:
            continue
        for product in ("output", "axis") if output_axis else ("output",):
            edge = {
                "left": key,
                "right": BASELINE,
                "output": product,
                "metric": "elementwise_allclose",
                "status": "unmeasured",
                "rtol": RTOL if product == "output" else 0,
                "atol": ATOL if product == "output" else 0,
            }
            try:
                edge.update(replay(out, row, edge))
            except ValueError as error:
                edge.update(status="invalid_output", reason=str(error))
            edge.pop("recorded_status", None)
            row["comparisons"].append(edge)
    row["status"] = (
        "pass"
        if all(edge["status"] == "pass" for edge in row["comparisons"])
        else "fail"
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenarios",
        type=Path,
        required=True,
        help="Live spectral receipt and adjacent arrays",
    )
    parser.add_argument("--build-root", type=Path, default=REPO / "build")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--method", action="append", help="Measure only these catalog IDs"
    )
    parser.add_argument(
        "--samples", type=int, default=3, help="Timed executions after one warm-up"
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    revision = git("rev-parse", "HEAD")
    source = args.scenarios.read_bytes()
    receipt = json.loads(source)
    if receipt.get("schema_version") != 1 or receipt.get("source_dirty") is not False:
        parser.error("Expected a clean live spectral scenario receipt")
    cases = [
        case
        for case in receipt["cells"]
        if args.method is None or case["method"] in args.method
    ]
    if not cases or len({case["scenario"]["id"] for case in cases}) != len(cases):
        parser.error("Expected a nonempty set of unique spectral cases")
    applicable = [
        case
        for case in cases
        if case["operands"].get(BASELINE, {}).get("status") == "measured"
    ]
    if not applicable:
        parser.error("No selected case has a measured standalone transform endpoint")
    builds = {
        key: identify_build(args.build_root, key, preset, revision)
        for key, preset in zip(VARIANTS, PRESETS, strict=True)
    }
    if len({build["metadata"]["library_sha256"] for build in builds.values()}) != len(
        VARIANTS
    ):
        parser.error("Expected distinct binaries for all CPU variants")

    args.out.mkdir(parents=True, exist_ok=True)
    cells = [
        qualify(case, args.scenarios.parent, args.out, builds, args.samples)
        for case in applicable
    ]
    evidence = {
        "schema_version": 1,
        "profile": "linux-spectral-cpu-compute-variants",
        "release_sha": revision,
        "source_dirty": bool(git("status", "--porcelain")),
        "source_sha256": digest(Path(__file__).read_bytes()),
        "native_probe_source_sha256": digest(SOURCE.read_bytes()),
        "scenario_receipt": {
            "sha256": digest(source),
            "release_sha": receipt["release_sha"],
        },
        "generated_at": datetime.now(UTC).isoformat(),
        "host": execution_host(),
        "cells": cells,
        "unmeasured": [
            {
                "method": case["method"],
                "scenario": case["scenario"]["id"],
                "status": case["operands"].get(BASELINE, {}).get("status", "missing"),
                "reason": case["operands"].get(BASELINE, {}).get("reason"),
            }
            for case in cases
            if case not in applicable
        ],
    }
    (args.out / ARTIFACT).write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n"
    )
    print(
        Counter(row["status"] for row in cells),
        f"{len(evidence['unmeasured'])} unmeasured scenarios",
    )
    return int(
        any(cell["status"] != "pass" for cell in cells)
        or any(item["status"] != "unsupported" for item in evidence["unmeasured"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
