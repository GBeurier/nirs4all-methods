# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Align observed stack outputs on the recorded sample and response identities."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.collect_portable_aom import (
    measured_versions,
    observed_linkage,
)
from benchmarks.cross_binding.run_archived_stack_dag import compare_stack_outputs

base, source, release, dag_library, target = map(Path, sys.argv[1:6])
strict = "--strict" in sys.argv[6:]
probe = base / "nested-stack-sdk-probe"
rows = json.loads(source.read_bytes())
stack_methods = {"aom_pop.linear_ridge_stack", "models.ensembles.moment_stack"}
builds = ["dev-release", "blas-on", "omp-on", "blas-omp", "cuda-on"]
languages = {
    "r": "R",
    "octave": "GNU Octave",
    "rust-linked": "Rust",
    "rust-dynamic": "Rust",
    "wasm": "JavaScript",
    "cpp": "C++",
}
identities = {
    build: (release / f"build/{build}/cpp/src/libn4m.so.2").resolve(strict=True)
    for build in builds
}
methods_version, host_version = measured_versions(identities.values(), dag_library)
counts = Counter()


def load(path):
    if not path.is_file() or path.stat().st_size == 0:
        if strict:
            raise ValueError(f"Unmeasured run: {path.name}")
        return None
    return json.loads(path.read_bytes())


def publish(row, workload, result):
    if "error" in result:
        raise ValueError(result["error"])
    observations = result["observations"]
    if isinstance(observations, dict):
        observations = [observations]
    campaigns = workload["campaigns"]
    if len(campaigns) != len(observations):
        raise ValueError("The workflow did not execute every declared fold recipe")
    dataset = workload["dataset"]
    names = dataset.get("response_names", ["y"])
    final = observations[-1]
    assert final["sample_ids"] == dataset["evaluate"]["sample_ids"]
    assert all(
        r["sample_ids"] == p["prediction_sample_ids"]
        for r, p in zip(observations, campaigns, strict=True)
    )
    final_prediction = np.asarray(final["values"]).reshape(
        len(final["sample_ids"]), len(names)
    )
    calibration = np.asarray(final["calibration"])
    if calibration.ndim == 1:
        calibration = calibration.reshape(-1, 1)
    matrices = {
        "prediction": final_prediction,
        "heldout_prediction": final_prediction,
        "heldout_response_values": final_prediction,
        "oof_base_predictions": calibration,
    }
    if len(observations) > 1:
        aligned = {}
        for observed in observations[:-1]:
            ids = observed["sample_ids"]
            values = np.asarray(observed["values"]).reshape(len(ids), len(names))
            for idx, sid in enumerate(ids):
                if sid in aligned:
                    raise ValueError(f"Multiple out-of-fold predictions for {sid}")
                aligned[sid] = values[idx]
        assert aligned.keys() == set(dataset["fit"]["sample_ids"])
        matrices["oof_prediction"] = [
            aligned[sid] for sid in dataset["fit"]["sample_ids"]
        ]
    record = {"dataset": dataset, "result": {"outputs": workload["outputs"]}}
    checks, delta = compare_stack_outputs(record, matrices, row["tolerance"])
    return checks, delta, observations


for row in rows:
    method, scenario = row["method"], row["scenario"]
    if method not in stack_methods:
        continue
    key = f"{method}-{scenario}"
    fixture = probe / f"{key}.json"
    workload = json.loads(fixture.read_bytes())
    assert workload["fixture_sha256"] == row["fixture_sha256"]
    native_cli = row["runs"]["cli"][0]
    for build in builds[1:]:
        identifier = f"cli-cpp-composed-{build}"
        if any(run["id"] == identifier for run in row["runs"]["cli"]):
            continue
        path = base / f"native-composed-current-cli-v1-{build}" / f"{key}.json"
        data = load(path)
        if data is not None:
            assert (
                data["status"] == "pass"
                and data["fixture_sha256"] == row["fixture_sha256"]
            )
            row["runs"]["cli"].append(
                {
                    **native_cli,
                    "id": identifier,
                    "role": "variant",
                    "build": build,
                    "elapsed_ms": data["elapsed_ms"],
                    "output": data["outputs"],
                }
            )
    for host in ("cpp", "r", "octave", "rust-linked", "rust-dynamic", "wasm"):
        for mode in ("cli", "sdk"):
            if host == "cpp" and mode == "cli":
                continue
            for build in builds[:1] if host == "wasm" else builds:
                filename = (
                    f"{fixture.name}.wasm-{mode}.json"
                    if host == "wasm"
                    else f"{fixture.name}.{host}-{mode}-{build}{'.headless' if host == 'octave' else ''}.json"
                )
                observed = load(probe / filename)
                if observed is None:
                    continue
                if host in {"cpp", "octave", "rust-linked", "rust-dynamic"}:
                    linkage = (probe / filename).with_suffix(
                        ".loader.log" if host in {"cpp", "octave"} else ".log"
                    )
                    observed_linkage(linkage, {"libn4m.so.2": identities[build]})
                output, delta, observations = publish(row, workload, observed)
                counts[host, mode] += 1
                native = host == "cpp"
                run = {
                    "id": f"{mode}-{host}-nested-{build}",
                    "mode": mode,
                    "role": (
                        ("native" if build == builds[0] else "variant")
                        if native
                        else "binding"
                    ),
                    "language": languages[host],
                    "build": build,
                    "implementation": "C++ Methods roles with DAG-ML scheduling"
                    if native
                    else f"n4m · {host}",
                    "version": host_version,
                    "output": output,
                    "elapsed_ms": sum(r["elapsed_ms"] for r in observations),
                    "timing_scope": "Selection, refit and prediction across the declared nested stack partitions",
                }
                if not native:
                    run["binding_route"] = {"wasm": "js_wasm"}.get(
                        host, host.replace("-", "_")
                    )
                if mode == "sdk":
                    run["sdk_execution"] = {
                        "entry_point": observed["entry_point"],
                        "recipe_format": "json",
                        "recipe_sha256": observations[-1]["recipe_sha256"],
                        "calibration_recipe_sha256s": [
                            r["recipe_sha256"] for r in observations[:-1]
                        ],
                    }
                row["runs"].setdefault(mode, []).append(run)
    for build in builds[1:]:
        raw = load(base / f"anchored-sdk-composition-{build}-{method}" / f"{key}.json")
        if raw is None:
            continue
        for mode in ("cli", "sdk"):
            observed = raw[f"{mode}-methods"]
            run = {
                "id": f"{mode}-python-nested-{build}",
                "mode": mode,
                "role": "binding",
                "language": "Python",
                "binding_route": "python",
                "implementation": "n4m · Python",
                "build": build,
                "version": methods_version,
                "elapsed_ms": observed["elapsed_ms"],
                "output": observed["outputs"],
                "timing_scope": "Declared calibration folds, full refit and prediction",
            }
            if mode == "sdk":
                run["sdk_execution"] = observed["sdk_execution"]
            row["runs"].setdefault(mode, []).append(run)
target.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
for (host, mode), count in sorted(counts.items()):
    print(host, mode, count)
