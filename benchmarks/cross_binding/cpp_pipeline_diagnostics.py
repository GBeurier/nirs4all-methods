# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay a diagnostic SDK recipe through the standalone C++ probe or the standalone C++ role runner.

The diagnostics and spectral probes and the role runner execute their own public C ABI profiles.
Each archived run identifies the executable and library that actually produced its fields.
"""

import copy
import hashlib
import os
from functools import cache
from pathlib import Path

from n4m._ffi import library_path

from benchmarks.cross_binding.diagnostics_live_evidence import declaration, profile
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_DIAGNOSTIC_OPERATOR,
    CPP_METHOD_BASIS,
)
from benchmarks.cross_binding.qualify_compute_variants import linked_libraries
from benchmarks.cross_binding.run_diagnostic_qualification import (
    BINDING,
    RAW_PROCEDURE_DIAGNOSTICS,
    SPECTRAL_DIAGNOSTICS,
    runtime,
    sdk_run,
    supports_native_diagnostic,
    supports_runner_diagnostic,
)
from benchmarks.cross_binding.spectral_estimator_probe import DIAGNOSTIC_SYMBOLS

HOST_IDENTITY = ("python", "sdk", "sdk_version", "sdk_revision", "sdk_source_dirty")
RUNNER_SYMBOLS = {
    "aom_pop.aom_chain_scores": "n4m_procedure_run (aom_chain_scores)",
    "diagnostics.hdbscan": "n4m_cluster_hdbscan",
    "model_selection.normalize_loss": "n4m_component_normalize_loss_v1",
    "utilities.signal_type_detector": "n4m_procedure_run (signal_type_detector)",
    "models.heads.pls_cox": "n4m_estimator_create + n4m_estimator_fit + n4m_estimator_predict",
}


def _checked_environment(preset: str, revision: str) -> dict:
    environment = runtime()
    if environment["methods_revision"] != revision:
        raise ValueError(f"{preset}: libn4m revision differs from {revision}")
    expected_optional = preset == "analysis-all"
    if any(flag != expected_optional for flag in environment["methods_optional_backends"].values()):
        raise ValueError(f"{preset}: diagnostic backends differ from the build profile")
    return environment


def _identity(environment: dict, preset: str, revision: str, executable: Path, probe: dict) -> dict:
    return {
        **environment,
        "library_revision": revision,
        "library_version": environment["methods_version"],
        "build_profile": preset,
        "native_probe_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "probe": probe,
    }


@cache
def probe_identity(build_root: Path, preset: str, revision: str, *, spectral: bool = False) -> dict:
    directory = build_root / preset
    expected_library = (directory / "cpp/src/libn4m.so").resolve(strict=True)
    name = "n4m_spectral_estimator_probe" if spectral else "n4m_diagnostics_live_native"
    executable = (directory / "bench/cpp" / name).resolve(strict=True)
    linked, _ = linked_libraries(executable, dict(os.environ))
    if linked.resolve() != expected_library or Path(library_path()).resolve() != expected_library:
        raise ValueError(f"{preset}: diagnostic probe and SDK must load the same libn4m")
    environment = _checked_environment(preset, revision)
    return _identity(environment, preset, revision, executable,
                     {"executable": str(executable), "revision": revision, "library": str(expected_library),
                      "version": environment["methods_version"], "route": "spectral_probe" if spectral else "probe"})


@cache
def runner_identity(build_root: Path, preset: str, revision: str, role_runner: Path) -> dict:
    """Identify a role runner that is linked to exactly the build the SDK loads."""
    expected_library = (build_root / preset / "cpp/src/libn4m.so").resolve(strict=True)
    executable = role_runner.resolve(strict=True)
    linked, _ = linked_libraries(executable, dict(os.environ))
    if linked.resolve() != expected_library or Path(library_path()).resolve() != expected_library:
        raise ValueError(f"{preset}: the role runner and the SDK must load the same libn4m")
    environment = _checked_environment(preset, revision)
    return _identity(environment, preset, revision, executable, {
        "route": "role_runner", "executable": str(executable), "library": str(expected_library),
        "revision": revision, "version": environment["methods_version"],
    })


def implemented(entry: str, params: dict, role_runner: Path | None) -> bool:
    """Whether one of the C ABI probes implements this diagnostic profile."""
    return (entry in SPECTRAL_DIAGNOSTICS or supports_native_diagnostic(entry, params)
            or (role_runner is not None and supports_runner_diagnostic(entry)))


def identify(build_root: Path, revision: str, entry: str, role_runner: Path | None) -> dict:
    """The identity of the standalone native route this diagnostic runs through."""
    preset = profile(entry)
    if not supports_runner_diagnostic(entry):
        return probe_identity(build_root, preset, revision, spectral=entry in SPECTRAL_DIAGNOSTICS)
    if role_runner is None:
        raise ValueError(f"{entry}: the C++ diagnostic runs through the standalone role runner; supply it")
    return runner_identity(build_root, preset, revision, role_runner)


def execute(record, recipe, identity):
    [original] = record["result"]["outputs"]
    config = {**identity["probe"], "shapes": {key: value["shape"] for key, value in original["fields"].items()}}
    return sdk_run(record["dataset"], recipe, native=config)


def measure(method, case, primary, build_root, revision, role_runner=None):
    recipe = copy.deepcopy(primary["recipe"])
    [step] = recipe["pipeline"]
    identity = identify(build_root, revision, step["entry"], role_runner)
    source = primary["run"]["runtime"]
    keys = (*HOST_IDENTITY, "methods_revision", "methods_version", "methods_library_sha256", "methods_build_info")
    if step["implementation"] != BINDING or any(identity[key] != source[key] for key in keys):
        raise ValueError(f"{case['id']}: different SDK or libn4m than the archived diagnostic binding")
    step.update(operator=CPP_DIAGNOSTIC_OPERATOR, implementation="Methods C++", method=method)
    output, route, _ = execute(primary, recipe, identity)
    if route != source["route"]:
        raise ValueError(f"{case['id']}: SDK used a different diagnostic execution route")
    measured = {key: value for key, value in identity.items() if key != "probe"}
    if step["entry"] in RAW_PROCEDURE_DIAGNOSTICS:
        measured["symbol"] = f"n4m_procedure_run ({step['entry']})"
    elif supports_runner_diagnostic(step["entry"]):
        measured["symbol"] = RUNNER_SYMBOLS[step["entry"]]
    elif step["entry"] in SPECTRAL_DIAGNOSTICS:
        measured["symbol"] = DIAGNOSTIC_SYMBOLS[step["entry"]]
    elif step["entry"] in {"fanova", "mixed"}:
        measured["symbol"] = " + ".join(declaration(step["entry"])[4])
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


def verify_replay(record, build_root, revision, role_runner=None):
    recipe, run = record["recipe"], record["run"]
    identity = identify(build_root, revision, recipe["pipeline"][0]["entry"], role_runner)
    if any(identity[key] != run["runtime"].get(key) for key in
           (*HOST_IDENTITY, "native_probe_sha256", "methods_library_sha256", "build_profile")):
        raise ValueError(f"{run['method']}/{run['scenario']}: the diagnostic runtime differs from the sealed run")
    observed, route, _ = execute(record, recipe, identity)
    if [observed] != record["result"]["outputs"] or route != run["runtime"]["route"]:
        raise ValueError(f"{run['method']}/{run['scenario']}: the C++ diagnostic archive failed exact replay")
