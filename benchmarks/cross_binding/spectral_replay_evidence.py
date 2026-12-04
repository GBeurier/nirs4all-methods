# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Shared spectral replay inputs and evidence checks, independent of host SDK installation."""

import hashlib

import numpy as np

WASM_TERMINAL = {
    "class": "n4m:models.regularized.ridge",
    "params": {"alpha": 0.125, "center_x": True, "center_y": True, "scale_x": False},
}
RUST_TRANSFORM_API = "nirs4all::N4mRolePipeline::fit_recipe/pipeline().transform"
OCTAVE_ENGINE = "dag-ml-octave-role-pipeline"
OCTAVE_ROUTE = "octave-dag-typed-transform-dev-release"
OCTAVE_SOURCE_BUILD = "dev-release"
OCTAVE_TABLE = "tabular_numeric"
OCTAVE_REPLAY_LIFECYCLE = {"hydrate": 1, "PREDICT": 1, "data_output": 1, "data_release": 1, "release": 1, "dispose": 1}
OCTAVE_TRANSFORM_API = "dag_ml.execute_phase_in_process/replay_initial_full_refit_in_process + typed data output"
OCTAVE_DAG_ENTRYPOINTS = (
    "dag_ml.execute_phase_in_process",
    "dag_ml.replay_initial_full_refit_in_process",
)


def digest(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


def archived_inputs(data: dict, paired: bool) -> dict[str, np.ndarray]:
    """The binary64 inputs of the archived run, as the Core WASM archived route fits them."""
    fit = np.asarray(data["fit"]["x"], dtype="<f8")
    targets = data["fit"].get("y", range(len(fit)))
    # The Python SDK holds the archived targets in binary32; without targets it
    # fits its row-ordinal bookkeeping target.
    inputs = {
        "x_train": fit,
        "y_train": np.asarray(
            [value if isinstance(value, list) else [value] for value in targets], dtype="<f4"
        ).astype("<f8"),
        "x_eval": np.asarray(data["evaluate"]["x"], dtype="<f8"),
    }
    if paired:
        domain = data["target_domain"]
        rows = dict(zip(domain["source_sample_ids"], domain["x"], strict=True))
        inputs["x_target"] = np.asarray(
            [rows[identifier] for identifier in data["fit"]["sample_ids"]], dtype="<f8"
        )
    return inputs


def verify_octave_typed_transform(method: str, native: dict, archived: dict, run: dict, comparison: dict) -> None:
    """Check an Octave typed-transform receipt against its Core-verified archives.

    ``native`` is the Core record of the portable Python SDK archive and
    ``archived`` the Core record of the sealed Octave archive. A refusal
    identifies each check that differs from the verified source.
    """
    baseline, runtime, recipe = native["run"]["runtime"], archived["run"]["runtime"], archived["recipe"]
    first = native["recipe"]["pipeline"][0]
    paired = first.get("controller") == "qualification_paired_calibration"
    terminal = {"methodId": WASM_TERMINAL["class"].removeprefix("n4m:"), "params": WASM_TERMINAL["params"]}
    capture, replay = runtime.get("capture", {}), runtime.get("replay", {})
    typed, attested = runtime.get("typed_output", {}), runtime.get("attested_input_sha256", {})
    inputs = archived_inputs(native["dataset"], paired)
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    ids = native["dataset"]["evaluate"]["sample_ids"]
    rows = dict(zip(ids, inputs["x_eval"], strict=True))
    sealed_rows = dict(zip(sealed["sample_ids"], sealed["values"], strict=True))
    typed_replay = typed.get("replay", {})
    output_ids = typed_replay.get("dag_sample_ids", [])
    target = "archived_binary32" if "y" in native["dataset"]["fit"] else "row_ordinal"
    effective_ids = runtime.get("effective_replay_sample_ids", [])
    node = recipe["pipeline"][0] if recipe["pipeline"] else {}
    checks = {
        "an unpaired single-transform source": not paired,
        "the exact binary32 comparison": (
            comparison["comparison_kind"] == "pipeline_binding_vs_portable"
            and comparison["primary_run"] == comparison["left"]
            and comparison["metric"] == "elementwise_allclose"
            and (comparison["atol"], comparison["rtol"]) == (0.0, 0.0)
            and comparison["right_rounded_to_binary32"] is True
            and stored.get("dtype") == "float32"),
        "the Octave binding run": run["role"] == "binding" and run["id"] == OCTAVE_ROUTE and recipe["language"] == "Octave",
        "the role recipe": (
            [step["id"] for step in recipe["pipeline"]] == ["transform"]
            and node.get("operator") == "n4m.RolePipeline"
            and node.get("steps") == [{"methodId": method, "params": first.get("params") or {}}, terminal]
            and node.get("data_output", {}).get("port") == typed.get("port")),
        "the pinned Methods library": (
            runtime.get("engine") == OCTAVE_ENGINE and runtime.get("build_profile") == OCTAVE_SOURCE_BUILD
            and runtime.get("library_revision") == baseline.get("library_revision")
            and runtime.get("native_library_sha256") == baseline.get("native_library_sha256")
            and runtime.get("source_archive_sha256") == native["sha256"]
            and runtime.get("source_dataset_sha256") == native["datasetSha256"]),
        "the DAG entry points and call sequences": (
            runtime.get("entrypoints") == list(OCTAVE_DAG_ENTRYPOINTS)
            and runtime.get("refit_calls") == ["REFIT", "export"]
            and runtime.get("replay_calls") == ["hydrate", "PREDICT", "release"]),
        "a cold replay worker": (
            runtime.get("replay_targets_supplied") is False and runtime.get("replay_calibration_rows_supplied") is False
            and capture.get("worker_pid") != replay.get("worker_pid")
            and capture.get("mex_sha256") == replay.get("mex_sha256")
            and capture.get("loaded_methods_library") == replay.get("loaded_methods_library")
            and capture.get("methods_version") == runtime.get("methods_version")
            and runtime.get("replay_lifecycle") == OCTAVE_REPLAY_LIFECYCLE),
        "the archived binary64 inputs": (
            runtime.get("input_transport") == "binary64 little-endian"
            and runtime.get("effective_input_raw_f64le_sha256") == {key: digest(value) for key, value in inputs.items()}
            and attested.get("x_train") == digest(inputs["x_train"])
            and attested.get("y_train") == digest(inputs["y_train"])
            and sorted(effective_ids) == sorted(ids)
            and attested.get("x_eval") == digest(np.asarray([rows[sample] for sample in effective_ids]))
            and runtime.get("calibration_target") == target),
        "the typed data output": (
            typed.get("representation") == OCTAVE_TABLE
            and typed.get("refit", {}).get("phase") == "REFIT" and typed_replay.get("phase") == "PREDICT"
            and typed_replay.get("shape") == sealed["shape"] == stored["shape"]
            and sorted(output_ids) == sorted(sealed_rows) == sorted(stored["sample_ids"])
            and typed_replay.get("sha256") == digest(np.asarray([sealed_rows[sample] for sample in output_ids]))),
        "the owner DAG and adapter identity": all(
            runtime.get(key) for key in (
                "dag_wheel_sha256", "dag_extension_sha256", "dag_octave_adapter_sha256", "dag_octave_driver_sha256")),
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"{method}: the Octave typed-transform receipt differs from its verified source: {failed}")
