# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay a diagnostic SDK recipe through the standalone C++ probe."""

import copy
import hashlib
import os
from functools import cache
from pathlib import Path

from benchmarks.cross_binding.diagnostics_live_evidence import profile
from benchmarks.cross_binding.pipeline_qualification import CPP_DIAGNOSTIC_OPERATOR, CPP_METHOD_BASIS
from benchmarks.cross_binding.qualify_compute_variants import linked_libraries
from benchmarks.cross_binding.run_diagnostic_qualification import BINDING, runtime, sdk_run
from n4m._ffi import library_path

HOST_IDENTITY = ("python", "sdk", "sdk_version", "sdk_revision", "sdk_source_dirty")


@cache
def probe_identity(build_root: Path, preset: str, revision: str) -> dict:
    directory = build_root / preset
    expected_library = (directory / "cpp/src/libn4m.so").resolve(strict=True)
    executable = (directory / "bench/cpp/n4m_diagnostics_live_native").resolve(strict=True)
    linked, _ = linked_libraries(executable, dict(os.environ))
    if linked.resolve() != expected_library or Path(library_path()).resolve() != expected_library:
        raise ValueError(f"{preset}: diagnostic probe and SDK must load the same libn4m")
    environment = runtime()
    if environment["methods_revision"] != revision:
        raise ValueError(f"{preset}: libn4m revision differs from {revision}")
    expected_optional = preset == "analysis-all"
    if any(flag != expected_optional for flag in environment["methods_optional_backends"].values()):
        raise ValueError(f"{preset}: diagnostic backends differ from the build profile")
    return {
        **environment,
        "library_revision": revision,
        "library_version": environment["methods_version"],
        "build_profile": preset,
        "native_probe_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "probe": {"executable": str(executable), "revision": revision},
    }


def execute(record, recipe, identity):
    [original] = record["result"]["outputs"]
    config = {**identity["probe"], "shapes": {key: value["shape"] for key, value in original["fields"].items()}}
    return sdk_run(record["dataset"], recipe, native=config)


def measure(method, case, primary, build_root, revision):
    recipe = copy.deepcopy(primary["recipe"])
    [step] = recipe["pipeline"]
    preset = profile(step["entry"])
    identity = probe_identity(build_root, preset, revision)
    source = primary["run"]["runtime"]
    keys = (*HOST_IDENTITY, "methods_revision", "methods_version", "methods_library_sha256", "methods_build_info")
    if step["implementation"] != BINDING or any(identity[key] != source[key] for key in keys):
        raise ValueError(f"{case['id']}: different SDK or libn4m than the archived diagnostic binding")
    step.update(operator=CPP_DIAGNOSTIC_OPERATOR, implementation="Methods C++", method=method)
    output, route, _ = execute(primary, recipe, identity)
    if route != source["route"]:
        raise ValueError(f"{case['id']}: SDK used a different diagnostic execution route")
    measured = {key: value for key, value in identity.items() if key != "probe"}
    return {
        "id": "n4m-cpp-diagnostic",
        "role": "methods",
        "mode": "in-n4a",
        "recipe": recipe,
        "runtime": {**measured, "route": route, "evidence_basis": CPP_METHOD_BASIS,
                    "implementation_language": "C++", "source_archive_sha256": primary["sha256"],
                    "dataset_sha256": primary["datasetSha256"]},
        "outputs": [output],
    }


def verify_replay(record, build_root, revision):
    recipe, run = record["recipe"], record["run"]
    identity = probe_identity(build_root, profile(recipe["pipeline"][0]["entry"]), revision)
    if any(identity[key] != run["runtime"].get(key) for key in
           (*HOST_IDENTITY, "native_probe_sha256", "methods_library_sha256", "build_profile")):
        raise ValueError(f"{run['method']}/{run['scenario']}: the diagnostic runtime differs from the sealed run")
    observed, route, _ = execute(record, recipe, identity)
    if [observed] != record["result"]["outputs"] or route != run["runtime"]["route"]:
        raise ValueError(f"{run['method']}/{run['scenario']}: the C++ diagnostic archive failed exact replay")
