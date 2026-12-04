"""Measure archived R and Core WASM SDK operations without changing the archives."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import subprocess
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.pipeline_qualification import read_archive, write_json
from benchmarks.cross_binding.run_core_wasm_sdk import profiles, reference_run
from benchmarks.cross_binding.run_r_prediction_qualification import (
    run_r,
    sha256,
    source_sha256,
)

DRIVER = Path(__file__).with_name("replay_pipeline_archive.mjs")


def r_operations(args, archive, reference):
    pair = [archive, reference]
    original = [row["run"]["runtime"] for row in pair]
    if any(
        row["native_sha256"] != args.r_native_sha
        or row["sdk_source_sha256"] != args.r_sdk_hash
        for row in original
    ):
        raise ValueError("R library or SDK source differs from the archives")
    env = os.environ | {
        "LD_PRELOAD": str(args.r_native_library),
        "N4M_QUALIFICATION_R_SDK_SOURCE": str(args.r_sdk_source),
        "N4M_QUALIFICATION_R_SDK_REVISION": original[0]["sdk_revision"],
        "N4M_QUALIFICATION_R_SDK_HASH": args.r_sdk_hash,
        "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(args.r_native_library),
        "N4M_QUALIFICATION_R_TIMING_REPEATS": str(args.repeats),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    plan = [
        {
            "id": record["run"]["role"],
            "role": record["run"]["role"],
            "recipe": record["recipe"],
        }
        for record in pair
    ]
    runs = run_r(
        args.rscript,
        env,
        archive["dataset"],
        plan,
        archive["run"]["method"],
        archive["run"]["scenario"],
    )
    scope = "R SDK fit and held-out prediction, including preprocessing"
    for fresh, recorded, original_runtime in zip(runs, pair, original, strict=True):
        if fresh["outputs"] != recorded["result"]["outputs"]:
            raise ValueError(f"{recorded['run']['scenario']}: exact R replay failed")
        runtime = fresh["runtime"]
        if any(runtime.get(key) != value for key, value in original_runtime.items()):
            raise ValueError("The timed R runtime provenance differs from the archive")
        samples = runtime.pop("timing_samples_ms")
        runtime["methods_revision"] = args.r_native_revision
        yield samples, scope, runtime


def wasm_operations(args, descriptor, paths, archive, reference):
    operation = "transform" if descriptor["kind"] == "spectra" else "predict"
    replay = json.loads(
        subprocess.check_output(
            [
                args.node,
                str(DRIVER),
                "--core-sdk",
                str(args.core_sdk),
                "--methods-sdk",
                str(args.methods_sdk),
                "--archive",
                str(paths[0]),
                "--reference",
                str(paths[1]),
                "--operation",
                operation,
                "--tolerance",
                str(descriptor["tolerance"]),
                "--timing-repeats",
                str(args.repeats),
            ],
            text=True,
        )
    )
    runtime = replay["runtime"]
    recorded = archive["run"]["runtime"]
    if (
        replay["sourceArchiveSha256"] != archive["sha256"]
        or replay["comparisons"][0]["maxAbsoluteDifference"] != 0
        or any(
            runtime.get(key) != value
            for key, value in recorded.items()
            if key not in {"sdk", "entrypoint"}
        )
    ):
        raise ValueError("Recorded WASM result or runtime did not replay exactly")
    runtime.update(sdk=recorded["sdk"], entrypoint=recorded["entrypoint"])
    native_scope = (
        "Core WASM pipeline fit and held-out prefix transform, including terminal Ridge fit"
        if operation == "transform"
        else "Core WASM pipeline fit and held-out prediction"
    )
    yield replay["timingSamplesMs"], native_scope, runtime

    label = reference["recipe"]["pipeline"][0]["profile"]
    profile = next(
        p
        for p in profiles()
        if (p.method, p.label) == (reference["run"]["method"], label)
    )
    dataset = reference["dataset"]
    control = reference_run(profile, dataset)
    if (
        control["outputs"] != reference["result"]["outputs"]
        or control["runtime"] != reference["run"]["runtime"]
    ):
        raise ValueError(
            "Independent control did not reproduce exact archived outputs and runtime"
        )
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    inputs = tuple(np.asarray(values) for values in (fit["x"], fit["y"], evaluate["x"]))
    observed = np.asarray(reference["result"]["outputs"][0]["values"])
    scope = (
        "Independent held-out transform, with calibration fit where required"
        if operation == "transform"
        else "Independent model fit and held-out prediction"
    )
    samples = []
    for _ in range(args.repeats):
        start = perf_counter_ns()
        fresh = profile.control(*inputs)
        samples.append((perf_counter_ns() - start) / 1e6)
        np.testing.assert_array_equal(fresh, observed)
    yield samples, scope, control["runtime"]


def collect(args):
    catalog = json.loads((args.preview / "index.json").read_bytes())
    # Match the shared binary and archived SDK source used by the original R routes.
    args.r_sdk_hash = source_sha256(args.r_sdk_source)
    args.r_native_sha = sha256(args.r_native_library)
    library = ctypes.CDLL(str(args.r_native_library))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    args.r_native_revision = library.n4m_get_git_revision().decode()
    rows = []
    with threadpool_limits(limits=1):
        for entry in catalog.values():
            by_id = {scenario["id"]: scenario for scenario in entry["scenarios"]}
            for case in entry["cases"]:
                if case["language"] not in {"R", "JavaScript"}:
                    continue
                scenario = by_id[case["id"]]
                if all(
                    scenario[role].get("milliseconds") is not None
                    for role in ("native", "reference")
                ):
                    continue
                paths = [args.preview / case[role] for role in ("native", "reference")]
                pair = [read_archive(path, args.core_sdk, args.node) for path in paths]
                if pair[0]["datasetSha256"] != pair[1]["datasetSha256"]:
                    raise ValueError("The timed pair must use identical archived data")
                measured = (
                    r_operations(args, *pair)
                    if case["language"] == "R"
                    else wasm_operations(args, case, paths, *pair)
                )
                for path, archive, (samples, scope, runtime) in zip(
                    paths, pair, measured, strict=True
                ):
                    rows.append(
                        {
                            "archive": path.relative_to(args.preview).as_posix(),
                            "archiveSha256": archive["sha256"],
                            "datasetSha256": archive["datasetSha256"],
                            **{
                                key: archive["run"][key]
                                for key in ("method", "scenario", "role")
                            },
                            "runtime": runtime,
                            "scope": scope,
                            "samplesMs": samples,
                            "maxSavedDifference": 0.0,
                        }
                    )
    if not rows:
        raise ValueError("No matching R or JavaScript archive required timing")
    write_json(
        args.out,
        {
            "schema_version": 1,
            "machine": args.machine,
            "platform": platform.platform(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "threads": 1,
            "warmup_runs": 1,
            "records": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "preview",
        "core-sdk",
        "methods-sdk",
        "r-sdk-source",
        "r-native-library",
        "out",
    ):
        parser.add_argument(
            f"--{argument}", type=lambda path: Path(path).resolve(), required=True
        )
    parser.add_argument("--rscript", required=True)
    parser.add_argument("--node", required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--repeats", type=int, default=25)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("--repeats must be positive")
    collect(options)
