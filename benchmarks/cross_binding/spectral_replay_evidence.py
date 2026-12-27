# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Shared spectral replay inputs and evidence checks, independent of host SDK installation."""

import hashlib

import numpy as np

WASM_TERMINAL = {
    "class": "n4m:models.regularized.ridge",
    "params": {"alpha": 0.125, "center_x": True, "center_y": True, "scale_x": False},
}
# Methods that declare the `axis` fit input, replayed on archived spectra with their declared axis and
# unit. The host states the output axis and unit from its fitted Methods state.
NAMED_AXIS_PROFILE = "archived-python-sdk-named-axis-spectra-v1"
# Methods that declare the paired `target_domain` fit input: the archived target-domain spectra of the
# calibration rows (joined by source sample ID) are fitted beside them as `X_target`.
PAIRED_PROFILE = "archived-python-sdk-paired-spectra-v1"
# Archived outputs that state no physical axis: the held-out rows of a width-changing transform, wavelet
# coefficients, filter-bank features or component scores, numbered from one in the owner's output order. A host
# reproduces them from the Methods role pipeline's own transform and states only that order; nothing is labelled
# from the evaluation axis. The units are the Python SDK's (run_transform_qualification.POSITIONAL_OUTPUT_UNITS).
POSITIONAL_PROFILE = "archived-python-sdk-positional-v1"
POSITIONAL_PROVENANCE = "One-based output order"
POSITIONAL_OUTPUT_UNITS = {
    "component_scores": "component index",
    "wavelet_coefficients": "coefficient index",
    "wavelet_features": "feature index",
    "filter_bank_features": "feature index",
    "positional_features": "feature index",
    "ordinal_bin_indices": "feature index",
}
# The Python SDK publishes its output axis rounded to 12 significant digits beside the exact `raw_fitted_axis`.
PUBLISHED_AXIS_DIGITS = 12
AXIS_STEP_BASES = {"column_aligned", "owner_fit_result"}
# Each host reports the basis of every preprocessing step's output axis in its own SDK's terms:
# (accepted bases, key of the owner's fit-axis verification). Core WASM `transformSpectra` and Core
# Rust `transform_spectra` say "owner_fit_result"; the R SDK's `nirs4all_spectral_axis()` says
# "owner_axis" for the same n4m fit-result entry. All say "column_aligned" for the n4m step trait.
AXIS_STEP_VOCABULARY = {
    "JavaScript": (AXIS_STEP_BASES, "fitAxisVerified"),
    "R": ({"column_aligned", "owner_axis"}, "fit_axis_verified"),
    "Rust": (AXIS_STEP_BASES, "fit_axis_verified"),
}
RUST_TRANSFORM_API = "nirs4all::N4mRolePipeline::fit_recipe/pipeline().transform"
# Core Rust named-axis receipts: the typed spectra API and the declared `axis` fit input.
RUST_NAMED_AXIS_API = "nirs4all::N4mRolePipeline::fit_spectra/transform_spectra"
RUST_NAMED_AXIS_FIT_INPUT = "dataset fit.axis, declared in fit.axis_unit"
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
    identifies each check that differs from the verified source. A named-axis
    run's inputs include its archived axis; ``verify_octave_named_axis`` checks the rest.
    """
    baseline, runtime, recipe = native["run"]["runtime"], archived["run"]["runtime"], archived["recipe"]
    first = native["recipe"]["pipeline"][0]
    paired = first.get("controller") == "qualification_paired_calibration"
    profile = recipe.get("inputProfile")
    terminal = {"methodId": WASM_TERMINAL["class"].removeprefix("n4m:"), "params": WASM_TERMINAL["params"]}
    capture, replay = runtime.get("capture", {}), runtime.get("replay", {})
    typed, attested = runtime.get("typed_output", {}), runtime.get("attested_input_sha256", {})
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    if profile == NAMED_AXIS_PROFILE:
        inputs = named_axis_inputs(native["dataset"], stored)
    else:
        inputs = archived_inputs(native["dataset"], paired)
    ids = native["dataset"]["evaluate"]["sample_ids"]
    rows = dict(zip(ids, inputs["x_eval"], strict=True))
    sealed_rows = dict(zip(sealed["sample_ids"], sealed["values"], strict=True))
    typed_replay = typed.get("replay", {})
    output_ids = typed_replay.get("dag_sample_ids", [])
    target = "archived_binary32" if "y" in native["dataset"]["fit"] else "row_ordinal"
    effective_ids = runtime.get("effective_replay_sample_ids", [])
    node = recipe["pipeline"][0] if recipe["pipeline"] else {}
    checks = {
        "a single-transform source of the declared input profile": (
            profile == PAIRED_PROFILE if paired else profile != PAIRED_PROFILE),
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
            and (not paired or attested.get("X_target") == digest(inputs["x_target"]))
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


def verify_octave_positional(method: str, native: dict, archived: dict, comparison: dict) -> None:
    """Check the positional-profile evidence of a sealed Octave archive against its Core-verified source.

    Complements ``verify_octave_typed_transform``: the DAG typed output must carry the archived kind, rows and
    one-based positions at the width the owner states, the run claims no axis, and the archived binary64 inputs
    are those of ``positional_inputs``.
    """
    runtime, recipe = archived["run"]["runtime"], archived["recipe"]
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    inputs = positional_inputs(native["dataset"], stored)
    checks = {
        "the positional recipe": recipe.get("inputProfile") == POSITIONAL_PROFILE and recipe.get("outputKind") == stored["name"],
        "the archived binary64 inputs": runtime.get("effective_input_raw_f64le_sha256") == {
            key: digest(value) for key, value in inputs.items()},
        "the owner-stated output width": runtime.get("owner_output_width") == stored["shape"][1]
        == runtime.get("typed_output", {}).get("replay", {}).get("shape", [None, None])[1],
        "the archived output kind, rows and one-based positions": all(
            sealed.get(key) == stored.get(key) for key in ("name", "sample_ids", "axis", "axis_unit", "axis_provenance", "shape")),
        "no axis claim": "axis_basis" not in comparison and "named_axis" not in runtime and "raw_fitted_axis" not in sealed,
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"{method}: the Octave positional receipt differs from its verified source: {failed}")


def published_axis(raw: list[float]) -> list[float]:
    """The archived Python SDK's published form of an exact fitted axis."""
    return [float(f"{value:.{PUBLISHED_AXIS_DIGITS}g}") for value in raw]


def named_axis_inputs(data: dict, output: dict | None = None) -> dict[str, np.ndarray]:
    """The binary64 inputs of a strict archived named-axis case, with its axis.

    One declared axis and unit shared by the fit and held-out rows, binary32 spectra, unique
    disjoint sample IDs and no other partition. With the archived ``output``, also one spectra
    output on the held-out IDs whose published axis is its ``raw_fitted_axis`` at 12 significant digits.
    """
    fit, evaluate = data["fit"], data["evaluate"]
    inputs = archived_inputs(data, False)
    axis = np.asarray(fit["axis"], dtype="<f8")
    ids = [*fit["sample_ids"], *evaluate["sample_ids"]]
    checks = {
        "only fit and evaluate partitions": set(data) == {"fit", "evaluate"},
        "one finite axis value per column, shared by the fit and held-out rows": (
            axis.ndim == 1 and axis.size > 0 and bool(np.isfinite(axis).all()) and fit["axis"] == evaluate["axis"]
            and inputs["x_train"].shape[1] == inputs["x_eval"].shape[1] == axis.size),
        "one declared axis unit shared by the fit and held-out rows": (
            isinstance(fit.get("axis_unit"), str) and bool(fit["axis_unit"])
            and fit["axis_unit"] == evaluate.get("axis_unit")),
        "binary32 spectra": all(
            part.get("x_dtype", "float32") == "float32"
            and np.array_equal(values.astype("<f4").astype("<f8"), values)
            for part, values in ((fit, inputs["x_train"]), (evaluate, inputs["x_eval"]))),
        "unique, disjoint sample IDs": len(set(ids)) == len(ids),
    }
    if output is not None:
        raw = output.get("raw_fitted_axis")
        checks["one spectra output on the held-out IDs and its axis"] = (
            output["name"] == "spectra" and output["sample_ids"] == evaluate["sample_ids"]
            and bool(output.get("axis_unit")) and len(output["axis"]) == output["shape"][1])
        checks["a published axis equal to the raw fitted axis at 12 significant digits"] = (
            raw is None or published_axis(raw) == output["axis"])
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"not a strict archived named-axis case: {failed}")
    return {**inputs, "axis": axis}


def _named_axis_recipe(recipe: dict) -> tuple[str | None, list[dict]]:
    """The profile and ``{class, params}`` steps of a host's named-axis recipe.

    Core Rust records its profile as ``input_profile`` and names its steps ``{id, operator, params}``
    (the step IDs are checked with its other runtime evidence); the other hosts use the shared form.
    """
    if recipe.get("language") == "Rust":
        return recipe.get("input_profile"), [
            {"class": step.get("operator"), "params": step.get("params")} for step in recipe["pipeline"]]
    return recipe.get("inputProfile"), recipe["pipeline"]


def owner_states_axis(recipe: dict, runtime: dict) -> bool:
    """Whether the output axis is the owner's own: ``transform`` of the JavaScript SDK returns it with the rows,
    and the other hosts record a verified basis for each step."""
    if recipe.get("language") == "JavaScript" and runtime.get("entrypoint") == "run":
        return True
    bases, verified = {"Octave": (AXIS_STEP_BASES, "fit_axis_verified"), **AXIS_STEP_VOCABULARY}.get(
        recipe.get("language"), (set(), None))
    steps = runtime.get("axis_steps")
    return bool(steps) and all(step.get("basis") in bases and step.get(verified) is True for step in steps)


def verify_named_axis_run(method: str, native: dict, archived: dict, comparison: dict, terminal: dict) -> None:
    """Check a host run of the named-axis profile against its Core-verified source.

    ``native`` is the Core record of the portable Python SDK archive and ``archived`` that of the
    host's sealed run. The host must have fitted the same step and parameters on the archived
    inputs and axis, and its output axis and unit are its own: the exact ``raw_fitted_axis`` when
    the source attests one, else the archived axis.
    """
    runtime, recipe = archived["run"]["runtime"], archived["recipe"]
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    inputs = named_axis_inputs(native["dataset"], stored)
    raw = stored.get("raw_fitted_axis")
    profile, pipeline = _named_axis_recipe(recipe)
    checks = {
        "the named-axis recipe": profile == NAMED_AXIS_PROFILE and pipeline == [
            {"class": f"n4m:{method}", "params": native["recipe"]["pipeline"][0].get("params") or {}}, terminal],
        "the archived binary64 inputs and axis": runtime.get("effective_input_raw_f64le_sha256") == {
            key: digest(value) for key, value in inputs.items()},
        "the owner-stated output axis and unit": (
            sealed["axis"] == (stored["axis"] if raw is None else raw) and sealed["axis_unit"] == stored["axis_unit"]),
        "the recorded axis basis": comparison.get("axis_basis") == ("archived_axis" if raw is None else "raw_fitted_axis"),
        "owner-verified axis steps": owner_states_axis(recipe, runtime),
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"{method}: the named-axis host run differs from its verified source: {failed}")


def verify_octave_named_axis(method: str, native: dict, archived: dict, comparison: dict) -> None:
    """Check the named-axis evidence of a sealed Octave archive against its Core-verified source.

    Complements ``verify_octave_typed_transform``. The Octave workers must have received the archived
    axis and declared unit, the output axis must be the one Methods states, bit for bit equal to the
    source's exact axis on the recorded basis, and a separate cold replay that declared the same axis
    in another unit must have been refused by the owner.
    """
    runtime, recipe = archived["run"]["runtime"], archived["recipe"]
    named, attested = runtime.get("named_axis", {}), runtime.get("attested_input_sha256", {})
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    data = native["dataset"]
    axis = digest(named_axis_inputs(data, stored)["axis"])
    raw = stored.get("raw_fitted_axis")
    exact = np.asarray(stored["axis"] if raw is None else raw, dtype="<f8").tobytes()
    steps, controls = runtime.get("axis_steps"), named.get("negative_controls", [])
    checks = {
        "the named-axis recipe": recipe.get("inputProfile") == NAMED_AXIS_PROFILE,
        "the archived axis and declared unit sent to Octave": (
            runtime.get("effective_input_raw_f64le_sha256", {}).get("axis") == axis == attested.get("axis")
            and named.get("replay_axis_raw_f64le_sha256") == digest(np.asarray(data["evaluate"]["axis"]))
            and named.get("fit_axis_unit") == named.get("replay_axis_unit") == data["fit"]["axis_unit"]),
        "the owner-stated output axis and unit, bit for bit": (
            "axis" in sealed and "raw_fitted_axis" not in sealed
            and np.asarray(sealed["axis"], dtype="<f8").tobytes() == exact
            and named.get("output_axis_raw_f64le_sha256") == digest(np.asarray(sealed["axis"]))
            == named.get("refit_output_axis_raw_f64le_sha256")
            and named.get("output_axis_unit") == sealed["axis_unit"] == stored["axis_unit"]),
        "the recorded axis basis": comparison.get("axis_basis") == ("archived_axis" if raw is None else "raw_fitted_axis"),
        "owner-verified axis steps": bool(steps) and all(
            step.get("basis") in AXIS_STEP_BASES and step.get("fit_axis_verified") is True for step in steps),
        "the distinct cold wrong-unit refusal": (
            len(controls) == 1 and controls[0].get("replay") == "cold" and controls[0].get("status") == "refused"
            and controls[0].get("declared_axis_unit") not in {None, "", named.get("fit_axis_unit")}
            and bool(controls[0].get("message"))),
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"{method}: the Octave named-axis receipt differs from its verified source: {failed}")


def positional_kind(output: dict) -> str | None:
    """The kind of an archived positional output, or None when the output states anything else.

    The output must be one of the Python SDK's positional kinds with its unit, the one-based output order
    provenance and the axis ``1..width`` of its own shape.
    """
    name, unit = output.get("name"), POSITIONAL_OUTPUT_UNITS.get(output.get("name"))
    shape = output.get("shape")
    if (unit is None or output.get("axis_unit") != unit or output.get("axis_provenance") != POSITIONAL_PROVENANCE
            or not (isinstance(shape, list) and len(shape) == 2 and isinstance(shape[1], int) and shape[1] > 0)):
        return None
    axis = output.get("axis")
    if not isinstance(axis, list) or len(axis) != shape[1]:
        return None
    return name if all(coordinate == position for position, coordinate in enumerate(axis, 1)) else None


def positional_output(kind: str, sample_ids: list[str], values) -> dict:
    """The record of a host's positional output, laid out as the Python SDK records its own."""
    values = np.asarray(values)
    if kind not in POSITIONAL_OUTPUT_UNITS or values.ndim != 2 or values.shape[0] != len(sample_ids) or not np.isfinite(values).all():
        raise ValueError("A positional output has one finite row per held-out sample and one of the SDK's kinds")
    return {
        "name": kind, "sample_ids": sample_ids, "axis": list(range(1, values.shape[1] + 1)),
        "axis_unit": POSITIONAL_OUTPUT_UNITS[kind], "axis_provenance": POSITIONAL_PROVENANCE,
        "dtype": str(values.dtype), "shape": list(values.shape), "values": values.tolist(),
    }


def positional_inputs(data: dict, output: dict | None = None) -> dict[str, np.ndarray]:
    """The binary64 inputs of a strict archived positional case.

    Fit and held-out partitions only, binary32 spectra and unique, disjoint sample IDs. With the archived
    ``output``, also one positional output on the held-out IDs.
    """
    fit, evaluate = data["fit"], data["evaluate"]
    inputs = archived_inputs(data, False)
    ids = [*fit["sample_ids"], *evaluate["sample_ids"]]
    checks = {
        "only fit and evaluate partitions": set(data) == {"fit", "evaluate"},
        "one feature width shared by the fit and held-out rows": inputs["x_train"].shape[1] == inputs["x_eval"].shape[1],
        "binary32 spectra": all(
            part.get("x_dtype", "float32") == "float32" and np.array_equal(values.astype("<f4").astype("<f8"), values)
            for part, values in ((fit, inputs["x_train"]), (evaluate, inputs["x_eval"]))),
        "unique, disjoint sample IDs": len(set(ids)) == len(ids),
    }
    if output is not None:
        checks["one positional output on the held-out IDs"] = (
            positional_kind(output) is not None and output["sample_ids"] == evaluate["sample_ids"]
            and output["shape"][0] == len(evaluate["sample_ids"]))
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"not a strict archived positional case: {failed}")
    return inputs


def verify_positional_run(method: str, native: dict, archived: dict, comparison: dict, terminal: dict) -> None:
    """Check a host run of the positional profile against its Core-verified source.

    ``native`` is the Core record of the portable Python SDK archive and ``archived`` that of the host's sealed
    run. The host must have fitted the same step and parameters on the archived inputs, its owner must have stated
    the archived output width, and its output must carry the archived kind, rows and one-based positions.
    """
    runtime, recipe = archived["run"]["runtime"], archived["recipe"]
    (stored,), (sealed,) = native["result"]["outputs"], archived["result"]["outputs"]
    inputs = positional_inputs(native["dataset"], stored)
    if recipe.get("language") == "Rust":
        profile, kind, pipeline = recipe.get("input_profile"), recipe.get("output_kind"), _named_axis_recipe(recipe)[1]
    else:
        profile, kind, pipeline = recipe.get("inputProfile"), recipe.get("outputKind"), recipe["pipeline"]
    checks = {
        "the positional recipe": profile == POSITIONAL_PROFILE and kind == stored["name"] and pipeline == [
            {"class": f"n4m:{method}", "params": native["recipe"]["pipeline"][0].get("params") or {}}, terminal],
        "the archived binary64 inputs": runtime.get("effective_input_raw_f64le_sha256") == {
            key: digest(value) for key, value in inputs.items()},
        "the owner-stated output width": runtime.get("owner_output_width") == stored["shape"][1],
        "the archived output kind, rows and one-based positions": all(
            sealed.get(key) == stored.get(key) for key in ("name", "sample_ids", "axis", "axis_unit", "axis_provenance", "shape")),
        "no axis claim": "axis_basis" not in comparison and "raw_fitted_axis" not in sealed,
    }
    if failed := [name for name, passed in checks.items() if not passed]:
        raise ValueError(f"{method}: the positional host run differs from its verified source: {failed}")
