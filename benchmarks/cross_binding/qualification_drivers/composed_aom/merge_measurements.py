# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Combine timed, fixture-matched workflow observations from the public hosts."""

import json
import sys
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from benchmarks.cross_binding.collect_portable_aom import (
    measured_versions,
    observed_linkage,
)

base, source, release, dag_library, target = map(Path, sys.argv[1:])
probe = base / "staged-aom-sdk-probe"
rows = json.loads(source.read_bytes())
py_methods = {"aom_pop.aom_chain_screen_refit", "aom_pop.aom_staged_chain_campaign"}
sections = {"validation-0", "validation-1", "validation-2", "heldout"}
builds = ["dev-release", "blas-on", "omp-on", "blas-omp", "cuda-on"]
languages = {
    "r": "R",
    "octave": "GNU Octave",
    "rust-linked": "Rust",
    "rust-dynamic": "Rust",
    "wasm": "JavaScript",
    "native": "C++",
}
identities = {
    build: (release / f"build/{build}/cpp/src/libn4m.so.2").resolve(strict=True)
    for build in builds
}
methods_version, host_version = measured_versions(identities.values(), dag_library)
for linkage in ("linked", "dynamic"):
    for mode in ("cli", "sdk"):
        for build, library in identities.items():
            observed_linkage(
                probe / f"rust-{linkage}-{mode}-{build}-full.log",
                {"libn4m.so.2": library},
            )

by_host = defaultdict(dict)
for host in ("r", "octave", "rust-linked", "rust-dynamic", "wasm", "native"):
    for mode in ("cli", "sdk"):
        # Only the Rust binding of Core runs a staged selection.
        if mode == "sdk" and host in {"r", "octave", "wasm"} or host == "native" and mode == "cli":
            continue
        for build in builds[:1] if host == "wasm" else builds:
            path = probe / (
                f"wasm-{mode}-full.json"
                if host == "wasm"
                else f"{host}-{mode}-{build}-full.json"
            )
            if host == "octave":
                path = base / "staged-aom-sdk-probe-headless" / path.name
            grouped = defaultdict(dict)
            for record in json.loads(path.read_bytes()):
                profile = record.get("native_library_sha256")
                if profile is not None:
                    assert profile == sha256(identities[build].read_bytes()).hexdigest()
                grouped[record["scenario_key"]][record["partition"]] = record
            assert len(grouped) == 8
            for key, parts in grouped.items():
                assert set(parts) == sections
                final = parts["heldout"]
                digests = {
                    name: part["recipe_sha256"]
                    for name, part in parts.items()
                    if "recipe_sha256" in part
                }
                measurement = {
                    "id": f"{mode}-{host}-staged-{build}",
                    "mode": mode,
                    "role": ("native" if build == builds[0] else "variant")
                    if host == "native"
                    else "binding",
                    "language": languages[host],
                    "build": build,
                    "implementation": "C++ Methods roles with DAG-ML scheduling"
                    if host == "native"
                    else f"n4m · {host}",
                    "version": host_version,
                    "elapsed_ms": sum(part["elapsed_ms"] for part in parts.values()),
                    "timing_scope": "Selection, exact refit and prediction across the declared partitions",
                }
                if host != "native":
                    measurement["binding_route"] = {"wasm": "js_wasm"}.get(
                        host, host.replace("-", "_")
                    )
                if mode == "sdk":
                    assert digests.keys() == sections
                    measurement["sdk_execution"] = {
                        "entry_point": final["entry_point"],
                        "recipe_format": "json",
                        "recipe_sha256": digests["heldout"],
                        "calibration_recipe_sha256s": [
                            digests[f"validation-{index}"] for index in range(3)
                        ],
                    }
                by_host[key][host, mode, build] = (measurement, final["predictions"])

for row in rows:
    method, scenario = row["method"], row["scenario"]
    if method not in py_methods:
        continue
    key = f"{method}-{scenario}"
    [portable] = [r for r in row["runs"]["cli"] if r["role"] == "native"]
    [reference] = portable["output"]
    for (_, mode, _), (measurement, predictions) in by_host[key].items():
        measurement["output"] = [
            {**reference, "values": [[float(raw)] for raw in predictions]}
        ]
        row["runs"].setdefault(mode, []).append(measurement)
    for build in builds[1:]:
        raw = json.loads(
            (
                base / f"anchored-sdk-composition-{build}-{method}" / f"{key}.json"
            ).read_bytes()
        )
        for mode in ("cli", "sdk"):
            observed = raw[f"{mode}-methods"]
            run = {
                "id": f"{mode}-python-staged-{build}",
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
            row["runs"][mode].append(run)
target.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
