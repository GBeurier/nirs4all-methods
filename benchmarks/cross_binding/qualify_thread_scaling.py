"""Measure same-host fit/predict speed ratios on one Linux OpenMP build."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.qualify_compute_variants import (
    AOM,
    Variant,
    environment,
    git,
    linked_libraries,
)
from benchmarks.cross_binding.qualify_predict import (
    CATALOG_IDS,
    SCENARIOS,
    Scenario,
    comparison,
    decode_native_response,
    digest,
    generate,
    native_request,
    store_array,
)

REPORT = "thread-scaling-evidence-v1.json"
SCALING_SCENARIOS = (
    *(
        case
        for case in SCENARIOS
        if case.id
        in {
            "pls-normal-tall-v1",
            "pls-reflectance-wide-v1",
            "pcr-heavy-tall-v1",
        }
    ),
    AOM,
    Scenario(
        "pls-thread-scaling-normal-tall-v1", "pls", 4096, 384, 1, 12, "normal", 612
    ),
    Scenario(
        "pcr-thread-scaling-reflectance-wide-v1",
        "pcr",
        256,
        512,
        2,
        6,
        "latent_reflectance",
        2953,
    ),
)
TOLERANCE = 1e-10
BLOCK_ORDER = ("one_cpu", "four_cpus", "four_cpus", "one_cpu")
CPU_ROOT = Path("/sys/devices/system/cpu")
AFFINITY_PATTERN = re.compile(
    r"^n4m-thread (?P<thread>\d+) affinity (?P<cpu>[\d,-]+)$", re.MULTILINE
)


def host_cpu_groups(available: set[int], cpu_root: Path = CPU_ROOT) -> list[dict]:
    """Group available logical CPUs into Linux-reported cores."""
    grouped = defaultdict(list)
    for cpu in sorted(available):
        path = cpu_root / f"cpu{cpu}"
        core = int((path / "topology/core_id").read_text())
        package = int((path / "topology/physical_package_id").read_text())
        node = next((int(item.name[4:]) for item in path.glob("node[0-9]*")), None)
        grouped[(package, node, core)].append(cpu)
    return [
        {"package": package, "numa_node": node, "core": core, "cpu_ids": cpus}
        for (package, node, core), cpus in grouped.items()
    ]


def select_cpus(groups: list[dict], requested: list[int] | None = None) -> list[int]:
    partitions = defaultdict(list)
    for group in groups:
        cpus = group["cpu_ids"]
        selected = (
            cpus[:1] if requested is None else [cpu for cpu in cpus if cpu in requested]
        )
        if len(selected) == 1:
            partitions[(group["package"], group["numa_node"])].extend(selected)
    for cpus in partitions.values():
        if requested is None and len(cpus) >= 4:
            return cpus[:4]
        if (
            requested is not None
            and len(requested) == 4
            and set(cpus) == set(requested)
        ):
            return requested
    raise ValueError(
        "four available CPUs on distinct reported cores in one package and NUMA node are required"
    )


def timing_env(cpus: list[int]) -> dict[str, str]:
    env = environment(Variant("BLAS + OpenMP libn4m", 1, 1, len(cpus)))
    for key in (
        *[name for name in env if name.startswith(("OMP_", "GOMP_", "KMP_"))],
        "OPENBLAS_MAIN_FREE",
        "OPENBLAS_DEFAULT_NUM_THREADS",
    ):
        env.pop(key, None)
    env.update(
        OMP_NUM_THREADS=str(len(cpus)),
        OMP_THREAD_LIMIT=str(len(cpus)),
        OMP_DYNAMIC="FALSE",
        OMP_MAX_ACTIVE_LEVELS="1",
        OMP_PROC_BIND="TRUE",
        OMP_PLACES=",".join(f"{{{cpu}}}" for cpu in cpus),
        OMP_WAIT_POLICY="PASSIVE",
        GOTO_NUM_THREADS="1",
    )
    return env


def openblas_runtime(soname: str, env: dict[str, str]) -> dict:
    probe = (
        "import ctypes, json, sys\n"
        "lib = ctypes.CDLL(sys.argv[1])\n"
        "lib.openblas_get_config.restype = ctypes.c_char_p\n"
        "print(json.dumps(dict(config=lib.openblas_get_config().decode(), "
        "threads=lib.openblas_get_num_threads())))\n"
    )
    result = subprocess.check_output(
        [sys.executable, "-c", probe, soname], env=env, text=True, timeout=30
    )
    return json.loads(result)


def run_block(
    binary: Path,
    request: str,
    inputs: dict,
    revision: str,
    cpus: list[int],
    observe_affinity: bool = False,
    *,
    expect_blas: int = 1,
) -> tuple[np.ndarray, dict, list[dict]]:
    env = timing_env(cpus)
    if observe_affinity:
        env.update(
            OMP_DISPLAY_AFFINITY="TRUE", OMP_AFFINITY_FORMAT="n4m-thread %n affinity %A"
        )
    result = subprocess.run(
        ["taskset", "--cpu-list", ",".join(map(str, cpus)), binary],
        env=env,
        input=request,
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )
    prediction, runtime = decode_native_response(result.stdout, inputs)
    if (
        runtime["library_revision"] != revision
        or runtime["effective_threads"] != len(cpus)
        or not runtime["build_capabilities"].endswith(
            f";blas={expect_blas};openmp=1;cuda=0"
        )
    ):
        raise ValueError(
            f"expected the requested revision, OpenMP, BLAS={expect_blas}, and the requested context threads"
        )
    affinity = [
        {"thread": int(match["thread"]), "cpu_list": match["cpu"]}
        for match in AFFINITY_PATTERN.finditer(result.stderr)
    ]
    if any(entry["cpu_list"] not in {str(cpu) for cpu in cpus} for entry in affinity):
        raise ValueError("OpenMP reported a worker outside the requested CPU set")
    return prediction, runtime, affinity


def measure(
    case: Scenario,
    binary: Path,
    cpus: dict[str, list[int]],
    revision: str,
    samples: int,
    out: Path,
    *,
    expect_blas: int = 1,
) -> tuple[dict, dict]:
    inputs = generate(case)
    cell = {
        "catalog_id": CATALOG_IDS.get(case.method, "aom_pop.calibration"),
        "method": case.method,
        "operation": "fit_predict",
        "scenario": {
            **asdict(case),
            "generator_version": 1,
            "rng": "PCG64",
            "inputs": {
                name: store_array(out, values) for name, values in inputs.items()
            },
        },
        "timings": {},
        "speedup_t1_over_t4": None,
    }
    powers, runtimes = {}, {}
    request = native_request(case, inputs, 1)
    for key, group in cpus.items():
        prediction, runtime, affinity = run_block(
            binary, request, inputs, revision, group, True, expect_blas=expect_blas
        )
        powers[key], runtimes[key] = prediction, runtime
        cell["timings"][key] = {
            "cpu_ids": group,
            "context_threads": runtime["effective_threads"],
            "openmp_worker_affinity_probe": affinity,
            "raw_seconds": [],
            "warmup_seconds": [],
            "median_seconds": None,
            "prediction": store_array(out, prediction),
        }
    edge = comparison("four_cpus", "one_cpu", powers, TOLERANCE)
    cell["output_comparison"] = edge
    if edge["status"] != "pass":
        return {**cell, "status": "divergence"}, runtimes["one_cpu"]

    request = native_request(case, inputs, samples)
    for key in BLOCK_ORDER:
        prediction, runtime, _ = run_block(
            binary, request, inputs, revision, cpus[key], expect_blas=expect_blas
        )
        replay = comparison(
            "probe", "sampled", {"probe": powers[key], "sampled": prediction}, TOLERANCE
        )
        if replay["status"] != "pass":
            return {
                **cell,
                "status": "unstable_prediction",
                "instability": replay,
            }, runtimes["one_cpu"]
        timing = cell["timings"][key]
        raw = [value / 1000 for value in runtime["timing"]["samples"]]
        if len(raw) != samples or not all(
            math.isfinite(value) and value > 0 for value in raw
        ):
            raise ValueError("native endpoint produced invalid elapsed samples")
        timing["raw_seconds"].append(raw)
        timing["warmup_seconds"].append(runtime["timing"]["warmup_ms"] / 1000)
    for timing in cell["timings"].values():
        timing["median_seconds"] = statistics.median(
            value for block in timing["raw_seconds"] for value in block
        )
    cell["speedup_t1_over_t4"] = (
        cell["timings"]["one_cpu"]["median_seconds"]
        / cell["timings"]["four_cpus"]["median_seconds"]
    )
    return {**cell, "status": "pass"}, runtimes["one_cpu"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument(
        "--revision",
        required=True,
        help="exact source revision embedded in --native's libn4m",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--expect-blas", type=int, choices=(0, 1), default=1)
    parser.add_argument("--cpus", type=lambda value: list(map(int, value.split(","))))
    args = parser.parse_args()
    if platform.system() != "Linux" or args.samples < 3:
        parser.error("Linux and at least three samples per block are required")
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        parser.error("Run this measurement on a controlled local host outside CI")
    available = os.sched_getaffinity(0)
    groups = host_cpu_groups(available)
    try:
        four = select_cpus(groups, args.cpus)
    except ValueError as error:
        parser.error(str(error))
    cpus = {"one_cpu": four[:1], "four_cpus": four}
    args.native = args.native.resolve()
    envs = {key: timing_env(group) for key, group in cpus.items()}
    native, linkage = linked_libraries(args.native, envs["one_cpu"])
    if (native, linkage) != linked_libraries(args.native, envs["four_cpus"]):
        parser.error("CPU settings resolved different ELF libraries")
    openblas = next(
        (entry for entry in linkage if entry["soname"].startswith("libopenblas")), None
    )
    blas = None
    if openblas:
        blas = {}
        for key, env in envs.items():
            loader = subprocess.check_output(
                ["ldd", args.native], env=env, text=True, timeout=30
            )
            soname = re.escape(openblas["soname"])
            match = re.search(rf"^\s*{soname}\s+=>\s+(\S+)\s+\(", loader, re.MULTILINE)
            if not match or digest(Path(match[1]).read_bytes()) != openblas["sha256"]:
                raise ValueError(
                    "The inspected OpenBLAS path differs from the timed provider"
                )
            blas[key] = openblas_runtime(match[1], env)
    if blas and any(record["threads"] != 1 for record in blas.values()):
        parser.error(
            "The linked OpenBLAS runtime did not retain the single-thread setting"
        )
    cpu_info = Path("/proc/cpuinfo").read_text()
    cpu_name = re.search(r"^model name\s*:\s*(.+)$", cpu_info, re.MULTILINE)
    cells, runtime = [], {}
    args.out.mkdir(parents=True, exist_ok=True)
    for case in SCALING_SCENARIOS:
        try:
            cell, runtime = measure(
                case,
                args.native,
                cpus,
                args.revision,
                args.samples,
                args.out,
                expect_blas=args.expect_blas,
            )
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            cell = {
                "method": case.method,
                "scenario": asdict(case),
                "status": "error",
                "reason": getattr(error, "stderr", None) or str(error),
            }
        cells.append(cell)
        print(
            f"{case.id}: {cell['status']} {cell.get('speedup_t1_over_t4', cell.get('reason'))}",
            flush=True,
        )
    receipt = {
        "schema_version": 1,
        "profile": "linux-local-cpu-thread-scaling",
        "status": "pass" if all(cell["status"] == "pass" for cell in cells) else "fail",
        "release_sha": args.revision,
        "producer_sha": git("rev-parse", "HEAD"),
        "source_dirty": bool(git("status", "--porcelain")),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "host": {
            "os": platform.platform(),
            "cpu_model": cpu_name[1] if cpu_name else None,
            "topology_source": "Linux sysfs; VM CPU IDs do not identify physical host P/E cores",
            "affinity_available": sorted(available),
            "cpu_groups": groups,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "measurement_source": "local",
        },
        "build": {
            "binary_sha256": digest(args.native.read_bytes()),
            "library_sha256": digest(native.read_bytes()),
            "libraries": linkage,
            "library_revision": runtime.get("library_revision"),
            "version": runtime.get("version"),
            "compiler": runtime.get("compiler_version"),
            "capabilities": runtime.get("build_capabilities"),
            "openblas_runtime_probe": blas,
        },
        "protocol": {
            "unit": "seconds",
            "scope": "native fit and predict wall time",
            "timing_lanes": 1,
            "blocks": list(BLOCK_ORDER),
            "samples_per_block": args.samples,
            "warmups_per_block": 1,
            "blas_threads_configured": 1,
            "thread_environment": {
                key: {
                    name: value
                    for name, value in env.items()
                    if name.startswith(
                        ("OMP_", "OPENBLAS_", "MKL_", "BLIS_", "N4M_QUALIFICATION_")
                    )
                }
                for key, env in envs.items()
            },
            "statistic": "median across all warm fit/predict repetitions in each setting",
        },
        "cells": cells,
    }
    (args.out / REPORT).write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    return int(receipt["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
