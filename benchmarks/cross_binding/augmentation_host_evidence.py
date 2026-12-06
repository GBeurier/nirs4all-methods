# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify sealed host-SDK sample-augmentation runs against the Python SDK archive of the same scope.

Each host SDK seals its own sample-augmentation qualification archives under its owner's wire (the R SDK
under ``nirs4all-r``, Core JS/WASM under ``nirs4all``, Core Rust under ``nirs4all-core``, the Octave DAG-ML
controller under ``dag-ml``). Core opens them like any container, and
``read_archives`` reads them under their wire only when the receipt names it. This module then holds the
structural contract of such a run before the shared host comparison (``sdk_generated_rows_vs_portable``)
is displayed. The contract is one; a host profile supplies only what the owners seal differently (wire,
runtime identity, recipe shape, the observations the SDK records, the displayed row):

* the run is the host SDK's own sample-augmentation step of the same method, parameters, explicit seed and
  control step as the Python SDK recipe, linked to that recipe by the digest of its archived member;
* the archive holds the exact dataset of the Python archive, the Methods revision of the Python archive,
  and an SDK source recorded as exact (a clean commit, or a git archive of one);
* the generated rows are one row per calibration row, in calibration order, appended under SDK-local IDs
  that are none of the dataset IDs, each with its origin row, inherited target and the dataset axis. The
  rows are matched to the Python SDK's by origin, never by generated ID;
* the host SDK's own observations (untouched base and held-out rows, its terminal fit, the fold scope when
  it ran one) hold and bind to the sealed outputs by digest;
* a host whose build must be proven beyond its source commit (the SDK version it records and a hash of each
  executable that ran) is refused unless the run records them: a capability that is not proven is not staged.
  The version is a recorded version number, not a claim about a registry: an exact local build is identified
  by its version, its exact clean commit and its executable digests, and need not be published anywhere.

A supervised two-parent mixture (Mixup, LocalMixup) is the same contract with a second profile per host (``MIXTURE_HOSTS``):
the host's own sample-augmentation step calls the owner once with the calibration rows and targets, and each generated
row is named by both calibration parents (a row may be its own second parent where the owner draws a full permutation),
the two convex weights and the mixed target, in calibration order. The mixture comparison matches rows by those parents,
weights and targets (``MIXTURE_LINEAGE``); the host's final regressor measures the split's fit integrity only and is
never compared. A fold or cross-validation request is an owner refusal: a host that records one records that no draw and
no fit happened, and a run that seals a fold result is not this profile.

It computes nothing new: the rows are the host's and the comparison is the shared elementwise one. This is a
host SDK route, not native DAG-ML parity: the generated rows live inside the SDK. A host that also proves
fold isolation through its own DAG-ML cross-validation route (R, Octave) states what that route showed; the
numerical comparison is always the same-input one.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import (
    GENERATED_ROWS_KIND,
    _both_weights,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CORE_MIXTURE_WIRE,
    METHODS_WIRE,
    MIXED_CALIBRATION,
    OCTAVE_AUGMENTATION_WIRE,
    OCTAVE_MIXTURE_WIRE,
    R_AUGMENTATION_WIRE,
    R_MIXTURE_WIRE,
    RUST_AUGMENTATION_WIRE,
    WASM_AUGMENTATION_WIRE,
    validate_mixed_calibration,
)

GENERATED_PARTITION = "generated_calibration"
CONTROL = {"count": 1, "selection": "all", "variation_scope": "batch"}
DATASET_AXIS = "dataset.fit.axis"
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
SEMVER = re.compile(r"\d+\.\d+\.\d+")

# R SDK
R_SDK = "nirs4all-r"
R_AUGMENTATION_FUNCTION = "nirs4all_sample_augmentation"
R_LEARNER = {"id": "learner", "function": "nirs4all_controller", "name": "qualification_capture_augmented_rows"}
R_AUGMENTER_KEYS = {"id", "function", "method", "params", "variation_scope", "count", "selection", "axis"}
R_OBSERVATIONS = ("learner_row_ids_are_base_then_generated", "base_rows_unchanged", "base_targets_unchanged",
                  "generated_ids_are_lineage_ids", "generated_targets_are_origin_targets",
                  "feature_names_unchanged", "predict_rows_are_heldout_rows")

# Core JS/WASM SDK
WASM_SDK = "nirs4all (Core JS/WASM)"
WASM_ENTRYPOINT = "loadPipelineDefinition + N4mRolePipeline.fitSpectra + N4mRolePipeline.predict"
WASM_SOURCE = "git archive of sdk_git_commit (no uncommitted byte)"
WASM_NATIVE_SOURCE = "published nirs4all@{version} native/ (bindings/wasm-native identical at v{version} and sdk_git_commit)"
WASM_TERMINAL = {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}
WASM_AUGMENTER_KEYS = {"class", "params", "variation_scope", "count", "selection"}
WASM_OBSERVATIONS = ("training_ids_are_base_then_generated", "base_rows_unchanged", "base_targets_unchanged",
                     "generated_targets_are_origin_targets", "origins_are_training_rows_in_order",
                     "caller_rows_not_mutated", "axis_forwarded_per_manifest", "sdk_generated_equals_direct_methods_call",
                     "heldout_prediction_equals_owner_fit_on_sdk_training_view", "v8_envelope_refused")


# Core Rust SDK (one sealed run per Methods linkage mode)
RUST_SDK = "nirs4all-core-rust"
RUST_ENTRYPOINT = "nirs4all::N4mRolePipeline::fit_spectra + predict"
RUST_TERMINAL = {"class": "n4m:models.regularized.ridge",
                 "params": {"alpha": 0.125, "center_x": True, "center_y": True, "scale_x": False}}
RUST_OBSERVATIONS = ("generated_ids_unique_and_new", "origins_are_calibration_rows_in_order",
                     "generated_targets_are_origin_targets", "terminal_fit_equals_plain_fit_on_calibration_then_generated",
                     "prediction_rows_are_heldout_rows")

# GNU Octave through the DAG-ML Octave Methods controller. Route A (REFIT, then a cold held-out replay) runs on the
# calibration rows in dataset order: it is the numerical comparison. Route B (``dagml.cvRefitPredict``, explicit
# three-fold FoldSet) proves fold isolation. dag-ml-cli hands its REFIT the rows in sorted ID order, so its rows are
# never compared with route A's.
OCTAVE_HOST = "DAG-ML Octave Methods controller (controller:methods.octave.regression 1.0.0)"
OCTAVE_LEARNER = {"methodId": "models.pls.pls_regression", "params": {"n_components": 2}}
OCTAVE_AUGMENTER_KEYS = {"methodId", "params", "variation_scope", "count", "selection", "axis"}
OCTAVE_REFIT_HOLDOUT = {
    "entrypoints": ["dag_ml.execute_phase_in_process(REFIT)", "dag_ml.replay_initial_full_refit_in_process(PREDICT)"],
    "replay_row_order": "held-out rows reversed", "replay_targets": None}
OCTAVE_DAG_CV = {
    "entrypoint": "Octave dagml.cvRefitPredict -> dag-ml-cli run-process-dsl-cv-refit-replay",
    "folds": 3, "fold_rule": "dataset row index mod 3", "root_seed": 11}
OCTAVE_DAG_CALLS = {"capture": ["REFIT", "export", "REFIT", "export"], "replay": ["hydrate", "PREDICT", "release"]}
OCTAVE_BUILD_HASHES = ("dag_ml_extension_sha256", "dag_octave_adapter_sha256", "dag_octave_driver_sha256",
                       "dag_octave_binding_cv_sha256", "lane_driver_sha256", "lane_octave_cv_sha256",
                       "native_library_sha256", "procedure_mex_sha256", "role_pipeline_mex_sha256", "dag_cli_sha256",
                       "core_cli_sha256")
OCTAVE_OBSERVATIONS = ("augment_origins_are_calibration_rows", "generated_ids_are_origin_lineage",
                       "declaration_recorded_equals_recipe", "package_plan_operator_equals_recipe",
                       "learner_row_ids_are_base_then_generated", "learner_rows_are_base_then_generated",
                       "learner_targets_are_base_then_origin_targets", "contrast_learner_rows_are_base_only",
                       "predict_rows_are_heldout_rows", "predict_never_augments", "replay_released_hydrated_state",
                       "refit_predictions_cover_calibration_only")
OCTAVE_DAG_OBSERVATIONS = ("oof_ids_cover_calibration", "refit_augment_origins_are_calibration_rows",
                           "replay_rows_are_calibration_rows_only", "replay_never_augments")
OCTAVE_FOLD_OBSERVATIONS = ("disjoint", "augment_origins_are_fold_train_rows", "augment_input_is_fold_train_rows",
                            "learner_rows_are_fold_train_then_generated", "validation_rows_unaugmented")


def _f64_digest(values) -> str:
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


class Context:
    """The records one host run is checked against, with the refusal every check raises."""

    def __init__(self, host: Host, method: str, native: dict, archived: dict):
        self.host, self.method, self.native, self.archived = host, method, native, archived
        self.scenario = native["run"]["scenario"]
        self.run, self.recipe, self.result = archived["run"], archived["recipe"], archived["result"]
        self.runtime, self.base = self.run["runtime"], native["run"]["runtime"]
        self.dataset = native["dataset"]
        self.fit, self.held = self.dataset["fit"], self.dataset["evaluate"]
        self.observed = self.result.get("observations", {})
        self.generated, self.self_rows = None, []  # a mixture run: its generated block and the rows that are their own second parent

    def need(self, condition, message):
        if not condition:
            raise ValueError(f"{self.method}/{self.scenario}: incompatible {self.host.label} augmentation run ({message})")


@dataclass(frozen=True)
class Host:
    """What one host SDK seals differently: the common contract is ``verify_augmentation_host_run``."""

    route: str  # the displayed row's bindingRoute
    label: str
    wire: str
    identity: Callable[[Context], bool]  # whether the archived runtime and recipe name this host's SDK
    run_id: str  # the sealed run and its archive stem
    commit_key: str  # runtime key of the SDK's exact source commit
    # (Methods revision, libn4m sha256) a run records; None = not recorded. A run must record at least one of them.
    library: Callable[[dict], tuple[str | None, str | None]]
    expected_keys: tuple[str, ...]  # runtime keys a collector must be told the exact value of
    source_clean: Callable[[dict], bool]
    runtime: Callable[[Context], None]
    step: Callable[[Context], dict]
    observations: Callable[[Context], dict]
    outputs: int  # sealed outputs besides the generated rows
    row: Callable[[dict, dict, dict, dict], dict]
    build_proof: Callable[[Context], None] = lambda c: None  # checked last: the SDK version and executable digests the run records
    augment_input_flags: tuple[str, ...] = ()  # boolean facts the host records beside the digest of the augmenter input
    mixture: bool = False  # the supervised two-parent profile of the host, not its single-parent one
    augment_input: Callable[[Context], tuple | None] | None = None  # mixture: (X shape, X digest, y digest) the owner received


def _named_sdk(sdk: str, language: str) -> Callable[[Context], bool]:
    """The runtime and the recipe both name ``sdk``, and the recipe is in ``language``."""
    return lambda c: c.runtime.get("sdk") == sdk and c.recipe.get("sdk") == sdk and c.recipe.get("language") == language


def _r_runtime(c: Context) -> None:
    runtime = c.runtime
    c.need(bool(HEX40.fullmatch(str(runtime.get("sdk_git_commit")))) and runtime.get("sdk_source_dirty") == "0",
           "the R SDK commit is not recorded clean")
    c.need(runtime.get("library_revision") == c.base.get("library_revision")
           and runtime.get("native_library_sha256") == c.base.get("native_library_sha256")
           and bool(HEX64.fullmatch(str(runtime.get("native_library_sha256")))), "Methods build differs")
    c.need(bool(HEX64.fullmatch(str(runtime.get("n4m_r_so_sha256"))))
           and bool(HEX40.fullmatch(str(runtime.get("n4m_r_source_commit")))), "n4m R binding is not identified")


def _r_step(c: Context) -> dict:
    steps = c.recipe["pipeline"]
    c.need(len(steps) == 2 and steps[1] == R_LEARNER, "pipeline shape")
    step = steps[0]
    c.need(set(step) == R_AUGMENTER_KEYS and step["id"] == "augmenter" and step["function"] == R_AUGMENTATION_FUNCTION
           and step["method"] == c.method, "augmenter step")
    c.need(step["axis"] in (None, DATASET_AXIS), "axis forwarding")
    return {"params": step["params"], "variation_scope": step["variation_scope"], "count": step["count"],
            "selection": step["selection"], "axis_forwarded": step["axis"] is not None}


def _r_observations(c: Context) -> dict:
    observed, recipe, seed = c.observed, c.recipe, c.runtime["seed"]
    c.need(all(observed.get(key) is True for key in R_OBSERVATIONS), "R SDK observations")
    dag, expected = observed.get("dag_cv"), recipe.get("dag_cv")
    c.need(isinstance(dag, dict) and isinstance(expected, dict), "DAG fold scope")
    wire = dag["augmentation_wire"]
    c.need(len(wire) == 1 and set(wire[0]) == {"sample_augmentation"}
           and {key: wire[0]["sample_augmentation"].get(key) for key in
                ("method", "variation_scope", "count", "selection", "seed")}
           == {"method": c.method, "variation_scope": "batch", "count": 1, "selection": "all", "seed": seed},
           "DAG augmentation wire")
    folds = dag["folds"]
    c.need(len(folds) == dag["fit_cv_result_count"] == expected["folds"] and dag["refit_result_count"] == 1
           and dag["oof_ids_cover_calibration"] is True
           and all(fold["disjoint"] is True and fold["oof_equals_fold_local"] is True for fold in folds)
           and min(fold["max_abs_oof_minus_no_augmentation"] for fold in folds) > 0, "DAG fold scope")
    return {"folds": len(folds)}


def _r_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
    runtime = archived["run"]["runtime"]
    return {
        "name": "R SDK", "symbol": R_AUGMENTATION_FUNCTION, "version": runtime["n4m_r_version"],
        "note": (f"nirs4all {runtime['sdk_version']} ({runtime['sdk_git_commit'][:8]}) · R {runtime['R']} · "
                 f"n4m R {runtime['n4m_r_version']} ({runtime['n4m_r_source_commit'][:8]}) · "
                 f"Methods library sha256 {runtime['native_library_sha256'][:12]} · explicit seed {facts['seed']}, "
                 "batch scope, one generated row per calibration row. Rows are matched to the Python SDK by origin row, "
                 "inherited target, axis and unit: generated IDs are SDK-local and differ by design. R SDK host route, "
                 "not native DAG-ML parity: the generated rows live inside the R SDK. The R SDK recorded that its DAG-ML "
                 f"CV out-of-fold predictions ({facts['folds']} folds) equal a fold-local R SDK refit."),
        "language": "R", "implementationType": "binding", "bindingRoute": "r", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }


def _wasm_runtime(c: Context) -> None:
    runtime = c.runtime
    c.need(isinstance(runtime.get("sdk_version"), str) and bool(SEMVER.fullmatch(runtime["sdk_version"])),
           "no Core SDK version is recorded")
    c.need(bool(HEX40.fullmatch(str(runtime.get("sdk_git_commit")))) and runtime.get("sdk_source") == WASM_SOURCE,
           "the Core source is not recorded as an exact commit archive")
    c.need(runtime.get("core_native_source") == WASM_NATIVE_SOURCE.format(version=runtime["sdk_version"]),
           "the Core native is not recorded as the published package's")
    c.need(runtime.get("library_revision") == c.base.get("library_revision")
           and runtime.get("methods_version") == c.base.get("methods_version"), "Methods build differs")
    c.need(all(bool(HEX64.fullmatch(str(runtime.get(key)))) for key in (
        "core_native_wasm_sha256", "methods_wasm_sha256", "methods_js_sha256", "methods_dist_index_sha256")),
        "the WebAssembly or JavaScript runtime is not identified")
    c.need(isinstance(runtime.get("node"), str) and isinstance(runtime.get("platform"), str), "Node runtime")
    c.need(c.recipe.get("entrypoint") == WASM_ENTRYPOINT, "entrypoint")


def _wasm_step(c: Context) -> dict:
    definition = c.recipe.get("definition")
    c.need(isinstance(definition, dict) and set(definition) == {"name", "sample_augmentation", "pipeline"}
           and definition["name"] == f"{c.method}:{c.scenario}", "recipe definition")
    steps = definition["sample_augmentation"]
    c.need(isinstance(steps, list) and len(steps) == 1 and set(steps[0]) == WASM_AUGMENTER_KEYS
           and steps[0]["class"] == f"n4m:{c.method}", "augmenter step")
    c.need(definition["pipeline"] == [WASM_TERMINAL], "terminal step")
    forwarded = c.observed.get("axis_forwarded")
    c.need(type(forwarded) is bool, "axis forwarding")
    step = steps[0]
    return {"params": step["params"], "variation_scope": step["variation_scope"], "count": step["count"],
            "selection": step["selection"], "axis_forwarded": forwarded}


def _wasm_observations(c: Context) -> dict:
    observed, held = c.observed, c.held
    c.need(all(observed.get(key) is True for key in WASM_OBSERVATIONS) and observed.get("variation_scope") == "batch",
           "Core WASM observations")
    c.need(isinstance(observed.get("max_abs_heldout_prediction_minus_no_augmentation"), float)
           and observed["max_abs_heldout_prediction_minus_no_augmentation"] > 0,
           "the augmentation did not change the held-out prediction")
    others = [output for output in c.result["outputs"] if output.get("partition") != GENERATED_PARTITION]
    c.need(len(others) == 1, "held-out predictions")
    (heldout,) = others
    values = np.asarray(heldout.get("values", ()), dtype=float)
    c.need(heldout.get("name") == "heldout_predictions" and heldout.get("partition") == "evaluate"
           and heldout.get("sample_ids") == held["sample_ids"] and heldout.get("dtype") == "float64"
           and heldout.get("shape") == [len(held["sample_ids"]), 1] and values.shape == (len(held["sample_ids"]),)
           and np.isfinite(values).all(), "held-out predictions")
    return {"heldout_rows": len(held["sample_ids"])}


def _wasm_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
    runtime = archived["run"]["runtime"]
    return {
        "name": "Core WASM SDK", "symbol": "N4mRolePipeline.fitSpectra (sample_augmentation)",
        "version": runtime["methods_version"],
        "note": (f"Core {runtime['sdk_version']} native, SDK source {runtime['sdk_git_commit'][:8]} (a local commit that "
                 f"the published package does not contain) · Node {runtime['node']} · Methods WASM sha256 "
                 f"{runtime['methods_wasm_sha256'][:12]} · Core WASM sha256 {runtime['core_native_wasm_sha256'][:12]} · "
                 f"explicit seed {facts['seed']}, batch scope, one generated row per calibration row. Rows are matched "
                 "to the Python SDK by origin row, inherited target, axis and unit: generated IDs are SDK-local and "
                 "differ by design, and the stored binary64 rows equal the binary32 ones at their storage precision. "
                 "Core JS host route, not native DAG-ML parity: the generated rows live inside N4mRolePipeline.fitSpectra. "
                 f"The {facts['heldout_rows']} held-out predictions equal the owner fit on the SDK training view and "
                 "differ from the unaugmented fit."),
        "language": "JavaScript", "implementationType": "binding", "bindingRoute": "js_wasm", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }


def _rust_runtime(mode: str) -> Callable[[Context], None]:
    """The linkage of one Methods library mode, attested by the run itself, and the source of the Core commit."""

    def check(c: Context) -> None:
        runtime, recipe = c.runtime, c.recipe
        need = c.need
        need(bool(HEX40.fullmatch(str(runtime.get("core_git_commit")))) and runtime.get("core_source_dirty") == "0",
             "the Core commit is not recorded clean")
        need(bool(HEX64.fullmatch(str(runtime.get("harness_source_sha256")))), "the host source is not identified")
        need(runtime.get("methods_runtime_linkage") == recipe.get("methods_runtime_linkage") == mode, "linkage mode")
        need(recipe.get("entrypoint") == RUST_ENTRYPOINT, "entrypoint")
        attestation = runtime.get("attestation")
        need(isinstance(attestation, dict) and attestation.get("linkage") == mode, "library attestation")
        library = attestation["library_sha256"]
        need(bool(HEX64.fullmatch(str(library))) and library == runtime.get("requested_library_sha256")
             and library == c.base.get("native_library_sha256") and attestation.get("git_revision") == c.base.get("library_revision")
             and attestation.get("version") == c.base.get("methods_version"), "Methods build differs")
        before, after = runtime.get("mapped_libn4m_before_first_call"), runtime.get("mapped_libn4m_after")
        if mode == "linked":  # the loader mapped the requested file before main
            need(before == after == [attestation["source_library_path"]] and attestation["library_path"] == before[0],
                 "linked library mapping")
        else:  # nothing mapped until the host loaded one private snapshot of the attested file
            need(before == [] and after == [attestation["library_path"]]
                 and attestation["library_path"] != attestation["source_library_path"], "dynamic library mapping")

    return check


def _rust_step(c: Context) -> dict:
    core = c.recipe.get("core_recipe")
    need = c.need
    need(isinstance(core, dict) and set(core) == {"sample_augmentation", "pipeline"}, "recipe definition")
    steps = core["sample_augmentation"]
    need(isinstance(steps, list) and len(steps) == 1 and set(steps[0]) == WASM_AUGMENTER_KEYS
         and steps[0]["class"] == f"n4m:{c.method}", "augmenter step")
    need(core["pipeline"] == [RUST_TERMINAL], "terminal step")
    forwarded = c.observed.get("axis_input")
    need(type(forwarded) is bool, "axis forwarding")
    step = steps[0]
    return {"params": step["params"], "variation_scope": step["variation_scope"], "count": step["count"],
            "selection": step["selection"], "axis_forwarded": forwarded}


def _rust_observations(c: Context) -> dict:
    observed, held = c.observed, c.held
    c.need(all(observed.get(key) is True for key in RUST_OBSERVATIONS) and observed.get("variation_scope") == "batch"
           and observed.get("method_id") == c.method, "Core Rust observations")
    c.need(isinstance(observed.get("max_abs_prediction_vs_no_augmentation"), float)
           and observed["max_abs_prediction_vs_no_augmentation"] > 0, "the augmentation did not change the held-out prediction")
    others = [output for output in c.result["outputs"] if output.get("partition") != GENERATED_PARTITION]
    c.need(len(others) == 1, "held-out predictions")
    (heldout,) = others
    values = np.asarray(heldout.get("values", ()), dtype=float)
    c.need(heldout.get("name") == "predictions" and heldout.get("partition") == "held_out"
           and heldout.get("sample_ids") == held["sample_ids"] and heldout.get("dtype") == "float64"
           and values.shape == (len(held["sample_ids"]),) and np.isfinite(values).all(), "held-out predictions")
    c.need(observed.get("heldout_raw_f64le_sha256") == _f64_digest(held["x"]), "held-out rows")  # the SDK digests the rows it predicted
    return {"heldout_rows": len(held["sample_ids"])}


def _rust_build_proof(c: Context) -> None:
    """What a Rust run must still prove beyond its commit: the Core SDK version it was built as and the executable that ran.

    The version is a recorded version number; the build need not be published on a registry. An exact local build is
    identified by that version, its clean commit (checked with the runtime) and the sha256 of its executable.
    """
    runtime = c.runtime
    c.need(isinstance(runtime.get("sdk_version"), str) and bool(SEMVER.fullmatch(runtime["sdk_version"])),
           "no Core SDK version is recorded")
    c.need(bool(HEX64.fullmatch(str(runtime.get("harness_executable_sha256")))),
           "the executable that ran is not identified by a sha256")


def _rust_row(mode: str) -> Callable[[dict, dict, dict, dict], dict]:
    def row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
        runtime = archived["run"]["runtime"]
        attestation = runtime["attestation"]
        return {
            "name": f"Core Rust SDK ({mode})", "symbol": "N4mRolePipeline::fit_spectra (sample_augmentation)",
            "version": attestation["version"],
            "note": (f"Core {runtime['sdk_version']}, source {runtime['core_git_commit'][:8]}, executable sha256 "
                     f"{runtime['harness_executable_sha256'][:12]} · Methods library sha256 {attestation['library_sha256'][:12]} "
                     f"{mode}ly bound · explicit seed {facts['seed']}, batch scope, one generated row per calibration row. "
                     "Rows are matched to the Python SDK by origin row, inherited target, axis and unit: generated IDs "
                     "are SDK-local and differ by design, and the stored binary64 rows equal the binary32 ones at their "
                     "storage precision. Core Rust host route, not native DAG-ML parity: the generated rows live inside "
                     f"N4mRolePipeline::fit_spectra. The {facts['heldout_rows']} held-out predictions come from the "
                     "terminal fit on the augmented rows."),
            "language": "Rust", "implementationType": "binding", "bindingRoute": f"rust_{mode}", "status": "measured",
            "nativeCheck": comparison["status"], "nativeDelta": delta,
        }

    return row


def _octave_identity(c: Context) -> bool:
    """The Octave host records no ``sdk`` key: it is the DAG-ML Octave Methods controller running an N4mRolePipeline."""
    operator = c.recipe.get("operator")
    return (c.recipe.get("language") == "Octave" and c.recipe.get("host") == OCTAVE_HOST
            and isinstance(operator, dict) and operator.get("type") == "N4mRolePipeline"
            and "sdk" not in c.runtime and "sdk" not in c.recipe)


def _octave_runtime(c: Context, driver_record: str = "dag_cv") -> None:
    runtime, need = c.runtime, c.need
    need(bool(HEX40.fullmatch(str(runtime.get("dag_source_commit")))) and runtime.get("dag_source_dirty") is False,
         "the DAG-ML Octave source is not recorded as a clean exact commit")
    # The Octave run records the exact libn4m file by sha256, not the Methods git revision: the Python archive records both
    # for the same sha256, so the file's identity fixes the revision. A run that records neither is refused by the collector.
    need(bool(HEX64.fullmatch(str(runtime.get("native_library_sha256"))))
         and runtime.get("native_library_sha256") == c.base.get("native_library_sha256"), "Methods build differs")
    capture, replay = runtime.get("capture"), runtime.get("replay")
    need(isinstance(capture, dict) and isinstance(replay, dict), "worker attestations")
    need(capture.get("methods_version") == replay.get("methods_version") == c.base.get("methods_version")
         and capture.get("native_library") == replay.get("native_library") == runtime.get("native_library")
         and capture.get("role_pipeline_mex_sha256") == replay.get("role_pipeline_mex_sha256")
         == runtime.get("role_pipeline_mex_sha256"), "Methods build or MEX differs between the workers and the run")
    need(capture.get("procedure_mex_mapped") is True and replay.get("procedure_mex_mapped") is False
         and type(capture.get("worker_pid")) is int and type(replay.get("worker_pid")) is int
         and capture["worker_pid"] != replay["worker_pid"],
         "the held-out replay did not run in a fresh worker that never augments")
    need(isinstance(capture.get("octave"), str) and capture.get("octave") == replay.get("octave"), "Octave version")
    driver = runtime.get(driver_record)
    need(isinstance(driver, dict) and driver.get("octave_driver") == "dagml.cvRefitPredict", "DAG-ML CV driver")


def _octave_build_proof(c: Context) -> None:
    """The DAG-ML version and the digest of every library, extension, MEX, CLI and source file the run records."""
    runtime = c.runtime
    c.need(isinstance(runtime.get("dag_ml_version"), str) and bool(SEMVER.fullmatch(runtime["dag_ml_version"])),
           "no DAG-ML version is recorded")
    missing = [key for key in OCTAVE_BUILD_HASHES if not HEX64.fullmatch(str(runtime.get(key)))]
    c.need(not missing, f"not identified by a sha256: {', '.join(missing)}")
    executable = str(runtime.get("octave_executable"))
    version = runtime["capture"]["octave"]
    c.need(executable.endswith((f"/octave-cli-{version}", f"/octave-{version}")),
           "the Octave executable is not the recorded Octave version")


def _octave_step(c: Context) -> dict:
    recipe, need = c.recipe, c.need
    operator = recipe.get("operator")
    need(isinstance(operator, dict) and set(operator) == {"type", "steps", "sample_augmentations"}
         and operator["steps"] == [OCTAVE_LEARNER], "recipe operator")
    need(recipe.get("contrast_operator") == {"type": "N4mRolePipeline", "steps": [OCTAVE_LEARNER]}, "contrast operator")
    need(recipe.get("refit_holdout") == OCTAVE_REFIT_HOLDOUT and recipe.get("dag_cv") == OCTAVE_DAG_CV, "route declarations")
    steps = operator["sample_augmentations"]
    need(isinstance(steps, list) and len(steps) == 1 and set(steps[0]) == OCTAVE_AUGMENTER_KEYS
         and steps[0]["methodId"] == c.method and type(steps[0]["axis"]) is bool, "augmenter step")
    step = steps[0]
    return {"params": step["params"], "variation_scope": step["variation_scope"], "count": step["count"],
            "selection": step["selection"], "axis_forwarded": step["axis"]}


def _octave_observations(c: Context) -> dict:
    observed, held, fit, need = c.observed, c.held, c.fit, c.need
    need(all(observed.get(key) is True for key in OCTAVE_OBSERVATIONS), "Octave DAG observations")
    need(observed.get("dag_calls") == OCTAVE_DAG_CALLS, "DAG calls")
    need(isinstance(observed.get("max_abs_refit_minus_no_augmentation"), float)
         and observed["max_abs_refit_minus_no_augmentation"] > 0, "the augmentation did not change the REFIT predictions")
    forwarded = c.recipe["operator"]["sample_augmentations"][0]["axis"]  # step() has proved the shape
    need((observed.get("augment_axis_sha256"), observed.get("augment_axis_unit"))
         == ((_f64_digest(fit["axis"]), fit["axis_unit"]) if forwarded else (None, None)),
         "the augmenter did not receive the dataset axis" if forwarded else "an axis reached an augmenter that takes none")
    # Route B: explicit three-fold FoldSet. Each fold's augmenter saw that fold's training rows only, its validation
    # rows were never augmented, and the out-of-fold predictions cover the calibration rows once.
    dag = observed.get("dag_cv")
    need(isinstance(dag, dict) and isinstance(dag.get("folds"), list), "DAG fold scope")
    folds, k, rows = dag["folds"], OCTAVE_DAG_CV["folds"], len(fit["sample_ids"])
    need(len(folds) == k == dag.get("fit_cv_result_count") and dag.get("refit_result_count") == 1
         and all(dag.get(key) is True for key in OCTAVE_DAG_OBSERVATIONS)
         and dag.get("augmentations_per_phase") == [f"FIT_CV:fold:{i}" for i in range(k)] + ["REFIT:None"],
         "DAG fold scope")
    for index, fold in enumerate(folds):  # the recipe's fold rule: dataset row index mod k validates fold index
        validation = len(range(index, rows, k))
        need(fold.get("fold_id") == f"fold:{index}" and fold.get("n_validation") == validation
             and fold.get("n_train") == rows - validation and fold.get("seeds") == [c.runtime["seed"]]
             and all(fold.get(key) is True for key in OCTAVE_FOLD_OBSERVATIONS), f"DAG fold {index}")
    # dag-ml-cli hands its REFIT the rows in sorted ID order: that route is not compared numerically with route A, and a run
    # that claims the orders agree must also say its generated rows equal route A's.
    order = dag.get("refit_order_equals_dataset_order")
    need(type(order) is bool and (not order or dag.get("refit_generated_equals_refit_holdout") is True), "REFIT row order")
    others = [output for output in c.result["outputs"] if output.get("partition") != GENERATED_PARTITION]
    need(len(others) == 1, "held-out predictions")
    (heldout,) = others
    values = np.asarray(heldout.get("values", ()), dtype=float)
    need(heldout.get("name") == "y_pred" and heldout.get("partition") == "evaluate"
         and heldout.get("learner") == OCTAVE_LEARNER["methodId"] and heldout.get("sample_ids") == held["sample_ids"]
         and values.shape == (len(held["sample_ids"]),) and np.isfinite(values).all(), "held-out predictions")
    return {"folds": k, "heldout_rows": len(held["sample_ids"]), "refit_order_equals_dataset_order": order}


def _octave_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
    runtime = archived["run"]["runtime"]
    capture = runtime["capture"]
    order = "equal to" if facts["refit_order_equals_dataset_order"] else "different from"
    return {
        "name": "Octave MEX via DAG-ML", "symbol": "N4mRolePipeline sample_augmentations (dagml.cvRefitPredict)",
        "version": capture["methods_version"],
        "note": (f"GNU Octave {capture['octave']} · DAG-ML {runtime['dag_ml_version']} Octave controller, source "
                 f"{runtime['dag_source_commit'][:8]}, dag-ml-cli sha256 {runtime['dag_cli_sha256'][:12]} · Methods library "
                 f"sha256 {runtime['native_library_sha256'][:12]}, procedure MEX {runtime['procedure_mex_sha256'][:12]}, "
                 f"role MEX {runtime['role_pipeline_mex_sha256'][:12]} · explicit seed {facts['seed']}, batch scope, one "
                 "generated row per calibration row. Rows are matched to the Python SDK by origin row, inherited target, "
                 "axis and unit: generated IDs are SDK-local and differ by design, and the stored binary64 rows equal the "
                 "binary32 ones at their storage precision. Octave host route, not native DAG-ML parity: the generated rows "
                 "live inside the Octave controller, which DAG-ML does not register as samples. The numerical comparison is "
                 "the REFIT route on the calibration rows in dataset order, the same input as the Python SDK. The "
                 f"{facts['folds']}-fold DAG-ML route (dagml.cvRefitPredict, explicit FoldSet) shows that each fold's "
                 "augmenter saw its training rows only, that validation rows were never augmented and that the out-of-fold "
                 "predictions cover the calibration rows once; it is not compared numerically, because dag-ml-cli hands its "
                 f"REFIT the rows in an order {order} the dataset order. A fresh target-free worker predicted "
                 f"the {facts['heldout_rows']} held-out rows from the REFIT state without augmenting them."),
        "language": "Octave", "implementationType": "binding", "bindingRoute": "octave", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }


# ---- Supervised two-parent mixtures (Mixup, LocalMixup) ------------------------------------------------------------------
# Each owner seals them under a wire of its own (Core JS/WASM and Core Rust share one). The host's step is the owner's
# batch sample-augmentation step with the explicit seed of the Python recipe and ``count`` 1, ``selection`` all, scope
# ``batch``: a mixture takes no axis and no other count, selection or scope.
MIXTURE_PROFILE = "supervised_mixture"
CORE_MIXTURE_TERMINAL = RUST_TERMINAL  # the Core hosts' final regressor; the Python case has none, so it is not compared
CORE_MIXTURE_SOURCE = "git archive of core_git_commit (no uncommitted byte)"
CORE_MIXTURE_OBSERVATIONS = ("caller_rows_not_mutated", "generated_ids_unique_and_new", "origins_are_calibration_rows_in_order",
                             "every_row_has_two_calibration_parents", "sdk_rows_equal_direct_methods_call",
                             "terminal_fit_equals_plain_fit_on_sdk_training_view", "prediction_rows_are_heldout_rows")
WASM_MIXTURE_OBSERVATIONS = (*CORE_MIXTURE_OBSERVATIONS, "training_ids_are_calibration_then_generated",
                             "calibration_rows_unchanged", "calibration_targets_unchanged", "trained_export_refused")
RUST_MIXTURE_OBSERVATIONS = (*CORE_MIXTURE_OBSERVATIONS, "trained_export_refused")
R_MIXTURE_KEYS = {"id", "function", "method", "params", "variation_scope", "count", "selection"}
R_MIXTURE_TAIL = [R_LEARNER, {"id": "heldout_learner", "function": "nirs4all_pls", "n_components": 2}]
R_MIXTURE_CV = {"function": "nirs4all_dag_cv_refit_predict", "folds": 3, "root_seed": 11,
                "expected": "runs in nirs4all_fit() only"}
R_MIXTURE_OBSERVATIONS = ("targets_mixed", "learner_row_ids_are_base_then_generated", "generated_ids_are_origin_lineage",
                          "origin_ids_are_calibration_rows", "partner_ids_are_calibration_rows", "base_rows_unchanged",
                          "base_targets_unchanged", "learner_targets_are_lineage_mixed_targets",
                          "mixed_targets_differ_from_origin_targets", "feature_names_unchanged",
                          "predict_rows_are_heldout_rows")
OCTAVE_MIXTURE_KEYS = {*OCTAVE_AUGMENTER_KEYS, "targets"}
OCTAVE_MIXTURE_CV = {"entrypoint": OCTAVE_DAG_CV["entrypoint"], "folds": 3, "fold_rule": OCTAVE_DAG_CV["fold_rule"],
                     "root_seed": 11, "expected": "A supervised mixture runs in REFIT only"}
OCTAVE_ONE_PARENT = {"declaration": "the same declaration without targets", "expected": "missing required fit input 'y'"}
OCTAVE_MIXTURE_OBSERVATIONS = ("augment_origins_are_calibration_rows", "generated_ids_are_origin_lineage", "targets_mixed",
                               "declaration_recorded_equals_recipe", "package_plan_operator_equals_recipe",
                               "partner_ids_are_calibration_rows", "learner_row_ids_are_base_then_generated",
                               "learner_rows_are_base_then_generated", "learner_targets_are_base_then_mixed",
                               "mixed_targets_differ_from_origin_targets", "contrast_learner_rows_are_base_only",
                               "predict_rows_are_heldout_rows", "predict_never_augments", "replay_released_hydrated_state",
                               "refit_predictions_cover_calibration_only")


def _mixture_step(step: dict, forwarded: bool = False) -> dict:
    return {"params": step["params"], "variation_scope": step["variation_scope"], "count": step["count"],
            "selection": step["selection"], "axis_forwarded": forwarded}


def _f64_column(values) -> str:
    return _f64_digest(np.asarray(values, dtype="<f8").reshape(-1, 1))


def _heldout_block(c: Context, name: str, partition: str, **identity) -> dict:
    """The one block of held-out predictions a mixture run seals beside its generated rows, checked as a fit-integrity result."""
    others = [output for output in c.result["outputs"] if output.get("partition") != MIXED_CALIBRATION]
    c.need(len(others) == 1, "held-out predictions")
    (heldout,) = others
    values = np.asarray(heldout.get("values", ()), dtype=float)
    held = c.held["sample_ids"]
    c.need(heldout.get("name") == name and heldout.get("partition") == partition and heldout.get("sample_ids") == held
           and all(heldout.get(key) == value for key, value in identity.items()) and values.shape == (len(held),)
           and np.isfinite(values).all(), "held-out predictions")
    return heldout


def _mixture_augment_input(shape_key: str, x_key: str, y_key: str):
    def read(c: Context):
        received = c.observed.get("augment_input")
        if not isinstance(received, dict):
            return None
        return received.get(shape_key), received.get(x_key), received.get(y_key)

    return read


def _r_mixture_step(c: Context) -> dict:
    steps = c.recipe["pipeline"]
    c.need(len(steps) == 3 and steps[1:] == R_MIXTURE_TAIL, "pipeline shape")
    step = steps[0]
    c.need(set(step) == R_MIXTURE_KEYS and step["id"] == "augmenter" and step["function"] == R_AUGMENTATION_FUNCTION
           and step["method"] == c.method, "augmenter step")
    c.need(c.recipe.get("dag_cv_refusal") == R_MIXTURE_CV, "DAG fold refusal declaration")
    return _mixture_step(step)


def _r_mixture_observations(c: Context) -> dict:
    observed = c.observed
    c.need(all(observed.get(key) is True for key in R_MIXTURE_OBSERVATIONS), "R SDK observations")
    c.need(observed.get("self_parent_rows") == [row + 1 for row in c.self_rows], "self-parent rows (1-based)")
    c.need(isinstance(observed.get("max_abs_heldout_minus_no_augmentation"), float)
           and observed["max_abs_heldout_minus_no_augmentation"] > 0, "the augmentation did not change the held-out fit")
    c.need(observed.get("dag_cv_refusal") == {"refused": True, "message_names_refit_only": True}, "DAG fold refusal")
    _heldout_block(c, "y_pred", "evaluate", learner="nirs4all_pls")
    return {"heldout_rows": len(c.held["sample_ids"])}


def _r_mixture_build_proof(c: Context) -> None:
    """The R SDK version, the n4m binding version and the digests of the install tree, the DAG-ML CLI and the Core CLI."""
    runtime, need = c.runtime, c.need
    need(all(isinstance(runtime.get(key), str) and bool(SEMVER.fullmatch(runtime[key]))
             for key in ("sdk_version", "n4m_r_version", "dagml_version")), "an R, n4m R or DAG-ML version is not recorded")
    need(all(bool(HEX64.fullmatch(str(runtime.get(key)))) for key in ("sdk_install_tree", "dag_cli_sha256", "core_cli_sha256")),
         "the R install tree or a CLI is not identified by a sha256")


def _r_mixture_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
    runtime = archived["run"]["runtime"]
    return {
        "name": "R SDK", "symbol": f"{R_AUGMENTATION_FUNCTION} (supervised mixture)", "version": runtime["n4m_r_version"],
        "note": (f"nirs4all {runtime['sdk_version']} ({runtime['sdk_git_commit'][:8]}), install tree sha256 "
                 f"{runtime['sdk_install_tree'][:12]} · R {runtime['R']} · n4m R {runtime['n4m_r_version']} "
                 f"({runtime['n4m_r_source_commit'][:8]}), shared object sha256 {runtime['n4m_r_so_sha256'][:12]} · "
                 f"Methods library sha256 {runtime['native_library_sha256'][:12]} · " + _mixture_note(facts) +
                 " Folds and cross-validation are refused by the R DAG-ML route before any draw. R SDK host route, not "
                 "native DAG-ML parity: the mixed rows live inside the R SDK."),
        "language": "R", "implementationType": "binding", "bindingRoute": "r", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }


def _mixture_note(facts: dict) -> str:
    own = (f"rows {', '.join(str(row + 1) for row in facts['self_parent_rows'])} are their own second parent"
           if facts["self_parent_rows"] else "no row is its own second parent")
    return (f"explicit seed {facts['seed']}, batch scope, one mixed row per calibration row, both parents, both convex "
            f"weights and the mixed target per row ({own}). Rows are matched to the Python SDK by parent IDs, weights, "
            "targets, axis and unit, never by generated ID, and the stored binary64 rows equal the binary32 ones at their "
            f"storage precision. The {facts['heldout_rows']} held-out predictions come from the host's own final regressor "
            "and measure the split's fit integrity only: they are not compared.")


def _wasm_mixture_runtime(c: Context) -> None:
    runtime, need = c.runtime, c.need
    need(isinstance(runtime.get("sdk_version"), str) and bool(SEMVER.fullmatch(runtime["sdk_version"])),
         "no Core SDK version is recorded")
    need(bool(HEX40.fullmatch(str(runtime.get("core_git_commit")))) and runtime.get("core_source") == CORE_MIXTURE_SOURCE,
         "the Core source is not recorded as an exact commit archive")
    need(isinstance(runtime.get("core_native_source"), str) and bool(runtime["core_native_source"]),
         "the Core native module is not described")
    need(runtime.get("library_revision") == c.base.get("library_revision")
         and runtime.get("methods_version") == c.base.get("methods_version"), "Methods build differs")
    need(all(bool(HEX64.fullmatch(str(runtime.get(key)))) for key in (
        "core_native_wasm_sha256", "methods_wasm_sha256", "methods_js_sha256", "methods_estimator_roles_sha256",
        "harness_source_sha256")), "the WebAssembly, JavaScript or host source is not identified")
    need(isinstance(runtime.get("node"), str) and isinstance(runtime.get("platform"), str), "Node runtime")
    need(runtime.get("methods_runtime_linkage") == c.recipe.get("methods_runtime_linkage") == "wasm", "linkage mode")
    need(c.recipe.get("entrypoint") == WASM_ENTRYPOINT, "entrypoint")


def _core_mixture_step(c: Context) -> dict:
    core = c.recipe.get("core_recipe")
    need = c.need
    need(isinstance(core, dict) and set(core) == {"sample_augmentation", "pipeline"}, "recipe definition")
    steps = core["sample_augmentation"]
    need(isinstance(steps, list) and len(steps) == 1 and set(steps[0]) == WASM_AUGMENTER_KEYS
         and steps[0]["class"] == f"n4m:{c.method}", "augmenter step")
    need(core["pipeline"] == [CORE_MIXTURE_TERMINAL], "terminal step")
    return _mixture_step(steps[0])


def _core_mixture_observations(keys: tuple[str, ...]):
    def check(c: Context) -> dict:
        observed, output = c.observed, c.generated
        need = c.need
        need(all(observed.get(key) is True for key in keys) and observed.get("variation_scope") == "batch"
             and observed.get("method_id") == c.method and observed.get("profile") == output.get("profile") == MIXTURE_PROFILE,
             "Core observations")
        need(observed.get("same_parent_rows") == c.self_rows, "self-parent rows")
        need(observed.get("mixed_y_raw_f64le_sha256") == _f64_digest(output["y"])
             and observed.get("primary_weights_raw_f64le_sha256") == _f64_digest(output["primary_weights"])
             and observed.get("heldout_raw_f64le_sha256") == _f64_digest(c.held["x"]), "observed digests")
        need(isinstance(observed.get("max_abs_prediction_vs_no_augmentation"), float)
             and observed["max_abs_prediction_vs_no_augmentation"] > 0, "the augmentation did not change the held-out fit")
        _heldout_block(c, "predictions", "held_out", dtype="float64")
        return {"heldout_rows": len(c.held["sample_ids"])}

    return check


def _wasm_mixture_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
    runtime = archived["run"]["runtime"]
    return {
        "name": "Core WASM SDK", "symbol": "N4mRolePipeline.fitSpectra (supervised mixture)",
        "version": runtime["methods_version"],
        "note": (f"Core {runtime['sdk_version']}, source {runtime['core_git_commit'][:8]} (a local commit) · Node "
                 f"{runtime['node']} · Core WASM sha256 {runtime['core_native_wasm_sha256'][:12]} · Methods WASM sha256 "
                 f"{runtime['methods_wasm_sha256'][:12]} · " + _mixture_note(facts) + " Core JS host route, not native DAG-ML "
                 "parity: the mixed rows live inside N4mRolePipeline.fitSpectra, and a fold or cross-validation request is "
                 "refused."),
        "language": "JavaScript", "implementationType": "binding", "bindingRoute": "js_wasm", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }


def _rust_mixture_row(mode: str) -> Callable[[dict, dict, dict, dict], dict]:
    def row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
        runtime = archived["run"]["runtime"]
        attestation = runtime["attestation"]
        return {
            "name": f"Core Rust SDK ({mode})", "symbol": "N4mRolePipeline::fit_spectra (supervised mixture)",
            "version": attestation["version"],
            "note": (f"Core {runtime['sdk_version']}, source {runtime['core_git_commit'][:8]}, executable sha256 "
                     f"{runtime['harness_executable_sha256'][:12]} · Methods library sha256 "
                     f"{attestation['library_sha256'][:12]} {mode}ly bound · " + _mixture_note(facts) +
                     " Core Rust host route, not native DAG-ML parity: the mixed rows live inside "
                     "N4mRolePipeline::fit_spectra, and a fold or cross-validation request is refused."),
            "language": "Rust", "implementationType": "binding", "bindingRoute": f"rust_{mode}", "status": "measured",
            "nativeCheck": comparison["status"], "nativeDelta": delta,
        }

    return row


def _octave_mixture_step(c: Context) -> dict:
    recipe, need = c.recipe, c.need
    operator = recipe.get("operator")
    need(isinstance(operator, dict) and set(operator) == {"type", "steps", "sample_augmentations"}
         and operator["steps"] == [OCTAVE_LEARNER], "recipe operator")
    need(recipe.get("contrast_operator") == {"type": "N4mRolePipeline", "steps": [OCTAVE_LEARNER]}, "contrast operator")
    need(recipe.get("refit_holdout") == OCTAVE_REFIT_HOLDOUT, "route declarations")
    need(recipe.get("dag_cv_refusal") == OCTAVE_MIXTURE_CV and recipe.get("one_parent_refusal") == OCTAVE_ONE_PARENT,
         "refusal declarations")
    steps = operator["sample_augmentations"]
    need(isinstance(steps, list) and len(steps) == 1 and set(steps[0]) == OCTAVE_MIXTURE_KEYS
         and steps[0]["methodId"] == c.method and steps[0]["axis"] is False and steps[0]["targets"] == "mixed",
         "augmenter step")
    return _mixture_step(steps[0])


def _octave_mixture_observations(c: Context) -> dict:
    observed, need = c.observed, c.need
    need(all(observed.get(key) is True for key in OCTAVE_MIXTURE_OBSERVATIONS), "Octave DAG observations")
    need(observed.get("dag_calls") == OCTAVE_DAG_CALLS, "DAG calls")
    need(all(observed["augment_input"].get(flag) is True for flag in ("equals_calibration_rows", "y_equals_calibration_targets")),
         "the augmenter did not receive the calibration rows and targets")
    need(observed.get("self_parent_rows") == [row + 1 for row in c.self_rows], "self-parent rows (1-based)")
    need(isinstance(observed.get("max_abs_refit_minus_no_augmentation"), float)
         and observed["max_abs_refit_minus_no_augmentation"] > 0, "the augmentation did not change the REFIT predictions")
    need(observed.get("dag_cv_refusal") == {"refused": True, "message_names_refit_only": True, "no_draw_or_fit": True,
                                            "audit_operations": []}, "DAG fold refusal")
    need(observed.get("one_parent_refusal") == {"refused": True, "message_names_missing_target": True,
                                                "no_draw_or_fit": True}, "one-parent refusal")
    _heldout_block(c, "y_pred", "evaluate", learner=OCTAVE_LEARNER["methodId"])
    return {"heldout_rows": len(c.held["sample_ids"])}


def _octave_mixture_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> dict:
    runtime = archived["run"]["runtime"]
    capture = runtime["capture"]
    return {
        "name": "Octave MEX via DAG-ML", "symbol": "N4mRolePipeline sample_augmentations (targets: mixed)",
        "version": capture["methods_version"],
        "note": (f"GNU Octave {capture['octave']} · DAG-ML {runtime['dag_ml_version']} Octave controller, source "
                 f"{runtime['dag_source_commit'][:8]}, dag-ml-cli sha256 {runtime['dag_cli_sha256'][:12]} · Methods library "
                 f"sha256 {runtime['native_library_sha256'][:12]}, procedure MEX {runtime['procedure_mex_sha256'][:12]}, "
                 f"role MEX {runtime['role_pipeline_mex_sha256'][:12]} · " + _mixture_note(facts) +
                 " The numerical comparison is the REFIT route on the calibration rows in dataset order. Octave host "
                 "route, not native DAG-ML parity: the mixed rows live inside the Octave controller, which DAG-ML does not "
                 "register as samples. The controller refuses a fold or cross-validation request before any draw, and a "
                 "declaration without mixed targets is refused by Methods for the missing target."),
        "language": "Octave", "implementationType": "binding", "bindingRoute": "octave", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }


def _verify_mixture_run(host: Host, method: str, native: dict, archived: dict, comparison: dict, route: str) -> dict:
    """The mixture profile of ``verify_augmentation_host_run``: both parents, both weights and the mixed target per row."""
    c = Context(host, method, native, archived)
    need, run, recipe, result = c.need, c.run, c.recipe, c.result
    fit = c.fit
    need(archived.get("wire") == host.wire and native.get("wire", METHODS_WIRE) == METHODS_WIRE, "archive wires")
    need((run["method"], run["scenario"], run["mode"], run["role"]) == (method, c.scenario, "in-n4a", "binding"),
         "run identity")
    need(native["run"]["role"] == "binding" and native["recipe"]["language"] == "Python", "primary is not a Python SDK binding")
    need(archived["datasetSha256"] == native["datasetSha256"] and archived["dataset"] == native["dataset"],
         "dataset differs from the Python archive")

    # Which SDK and which build ran it.
    need(host.identity(c), f"not the {host.label}")
    host.runtime(c)
    need(recipe.get("compute_dtype") == "float64", "compute dtype")

    # The recipe: the Python case's method, parameters, explicit seed and control step; no axis and no derived state.
    step = host.step(c)
    python_steps = {item.get("id"): item for item in native["recipe"]["pipeline"]}
    python_step, control = python_steps.get("augmenter"), python_steps.get("sample-control")
    need(python_step is not None and control is not None
         and str(python_step.get("operator", "")).startswith("n4m.roles."), "Python recipe shape")
    need(step["params"] == python_step["params"], "parameters differ from the Python recipe")
    seed = step["params"].get("seed")
    need(type(seed) is int and seed >= 0, "no explicit seed")
    need(c.observed.get("seeds") == [seed], "seed differs between recipe and observations")
    need("random_state" not in json.dumps(recipe) and "random_state" not in json.dumps(native["recipe"]),
         "an SDK-derived random state")
    need((step["variation_scope"], step["count"], step["selection"]) == ("batch", 1, "all")
         and control["params"] == CONTROL, "scope, count or selection")
    need(step["axis_forwarded"] is False, "an axis reached a two-parent mixture")
    linked = recipe.get("source_case")
    need(isinstance(linked, dict) and linked.get("python_recipe_sha256") == native["memberSha256"]["recipe"]
         and set(linked) <= {"python_recipe_sha256", "method", "scenario", "cpp_run_sha256"}
         and linked.get("method", method) == method and linked.get("scenario", c.scenario) == c.scenario,
         "recipe is not linked to the archived Python recipe")

    # The mixed rows: exactly the generated block and the held-out block. A fold or CV result is a third output and not
    # this profile: those are owner refusals.
    outputs = result["outputs"]
    need(len(outputs) == 2, "sealed outputs")
    generated = [item for item in outputs if item.get("partition") == MIXED_CALIBRATION]
    need(len(generated) == 1, "generated row block")
    output = _both_weights(generated[0])
    rows, features = len(fit["sample_ids"]), len(fit["x"][0])
    need(output.get("name") == "spectra" and output.get("dtype") == "float64" and output.get("shape") == [rows, features]
         and len(output.get("values", ())) == rows, "generated row block")
    try:
        validate_mixed_calibration(output, c.dataset, method_id=method)
    except (ValueError, KeyError, TypeError) as error:
        need(False, f"mixed rows: {error}")
    parents = output["parent_ids"]
    need([pair[0] for pair in parents] == fit["sample_ids"], "first parents are not the calibration rows in order")
    partner = {identifier: index for index, identifier in enumerate(fit["sample_ids"])}
    indices = output.get("partner_indices", [pair[1] for pair in output.get("parent_sample_indices", ())])
    need(indices == [partner[pair[1]] for pair in parents] and output.get("origin_sample_indices", list(range(rows)))
         == list(range(rows)) and output.get("origin_ids", fit["sample_ids"]) == fit["sample_ids"],
         "parent indices differ from the parent IDs")
    need(any(mixed != target for mixed, target in zip(output["y"], fit["y"], strict=True)), "the targets are not mixed")
    c.generated = output
    c.self_rows = [row for row, pair in enumerate(parents) if pair[0] == pair[1]]

    # The SDK's observations, bound to the sealed rows by digest: the owner received the calibration rows and targets.
    received = host.augment_input(c) if host.augment_input else None
    need(received == ([rows, features], _f64_digest(fit["x"]), _f64_column(fit["y"])),
         "the augmenter did not receive the calibration rows and targets")
    need(c.observed.get("generated_raw_f64le_sha256") == _f64_digest(output["values"]),
         "observed generated rows differ from the sealed rows")
    extra = host.observations(c)
    primary = native["result"]["outputs"][0]
    need(primary.get("dtype") == "float32" and primary.get("partition") == MIXED_CALIBRATION,
         "the primary rows are not binary32 generated mixed calibration rows")

    # The shared comparison: lineage, binary32 storage, no tolerance.
    need(comparison["comparison_kind"] == GENERATED_ROWS_KIND and comparison["left"] == route
         and comparison["right"] == host.run_id and comparison["metric"] == "elementwise_allclose"
         and comparison["atol"] == 0.0 and comparison["rtol"] == 0.0
         and comparison["right_rounded_to_binary32"] is True, "comparison")
    host.build_proof(c)
    return {"seed": seed, "axis": None, "rows": rows, "self_parent_rows": c.self_rows, "profile": MIXTURE_PROFILE, **extra}


MIXTURE_HOSTS = {host.route: host for host in (
    Host("r", "R SDK", R_MIXTURE_WIRE, _named_sdk(R_SDK, "R"), "r-sdk-binding", "sdk_git_commit",
         lambda runtime: (runtime.get("library_revision"), runtime.get("native_library_sha256")),
         ("sdk_version", "sdk_install_tree", "n4m_r_version", "n4m_r_so_sha256", "n4m_r_source_commit", "dagml_version",
          "dag_cli_sha256", "core_cli_sha256"),
         lambda runtime: runtime.get("sdk_source_dirty") == "0", _r_runtime, _r_mixture_step, _r_mixture_observations, 1,
         _r_mixture_row, _r_mixture_build_proof, mixture=True,
         augment_input=_mixture_augment_input("shape", "raw_f64le_sha256", "y_raw_f64le_sha256")),
    Host("js_wasm", "Core WASM SDK", CORE_MIXTURE_WIRE, _named_sdk("nirs4all-core-js", "JavaScript"), "core-wasm",
         "core_git_commit", lambda runtime: (runtime.get("library_revision"), None),
         ("sdk_version", "core_native_wasm_sha256", "methods_wasm_sha256", "methods_js_sha256",
          "methods_estimator_roles_sha256", "harness_source_sha256", "methods_version"),
         lambda runtime: runtime.get("core_source") == CORE_MIXTURE_SOURCE, _wasm_mixture_runtime, _core_mixture_step,
         _core_mixture_observations(WASM_MIXTURE_OBSERVATIONS), 1, _wasm_mixture_row, mixture=True,
         augment_input=_mixture_augment_input("x_shape", "x_raw_f64le_sha256", "y_raw_f64le_sha256")),
    *(Host(f"rust_{mode}", f"Core Rust SDK ({mode})", CORE_MIXTURE_WIRE, _named_sdk(RUST_SDK, "Rust"), f"core-{mode}",
           "core_git_commit",
           lambda runtime: ((runtime.get("attestation") or {}).get("git_revision"),
                            (runtime.get("attestation") or {}).get("library_sha256")),
           ("sdk_version", "harness_source_sha256", "harness_executable_sha256"),
           lambda runtime: runtime.get("core_source_dirty") == "0", _rust_runtime(mode), _core_mixture_step,
           _core_mixture_observations(RUST_MIXTURE_OBSERVATIONS), 1, _rust_mixture_row(mode), _rust_build_proof,
           mixture=True, augment_input=_mixture_augment_input("x_shape", "x_raw_f64le_sha256", "y_raw_f64le_sha256"))
      for mode in ("linked", "dynamic")),
    Host("octave", "Octave DAG-ML host", OCTAVE_MIXTURE_WIRE, _octave_identity, "octave-dag-binding", "dag_source_commit",
         lambda runtime: (None, runtime.get("native_library_sha256")),
         ("dag_ml_version", "octave_executable", *(key for key in OCTAVE_BUILD_HASHES if key != "native_library_sha256")),
         lambda runtime: runtime.get("dag_source_dirty") is False, lambda c: _octave_runtime(c, "dag_cv_refusal"),
         _octave_mixture_step, _octave_mixture_observations, 1, _octave_mixture_row, _octave_build_proof, mixture=True,
         augment_input=_mixture_augment_input("shape", "raw_f64le_sha256", "y_raw_f64le_sha256")),
)}


HOSTS = {host.route: host for host in (
    Host("r", "R SDK", R_AUGMENTATION_WIRE, _named_sdk(R_SDK, "R"), "r-sdk-binding", "sdk_git_commit",
         lambda runtime: (runtime.get("library_revision"), runtime.get("native_library_sha256")), (),
         lambda runtime: runtime.get("sdk_source_dirty") == "0", _r_runtime, _r_step, _r_observations, 0, _r_row),
    Host("js_wasm", "Core WASM SDK", WASM_AUGMENTATION_WIRE, _named_sdk(WASM_SDK, "JavaScript"), "wasm-sdk-binding",
         "sdk_git_commit", lambda runtime: (runtime.get("library_revision"), None),
         ("sdk_version", "core_native_wasm_sha256", "methods_wasm_sha256", "methods_js_sha256", "methods_version"),
         lambda runtime: runtime.get("sdk_source") == WASM_SOURCE, _wasm_runtime, _wasm_step, _wasm_observations, 1,
         _wasm_row),
    *(Host(f"rust_{mode}", f"Core Rust SDK ({mode})", RUST_AUGMENTATION_WIRE, _named_sdk(RUST_SDK, "Rust"),
           f"core-rust-{mode}", "core_git_commit",
           lambda runtime: ((runtime.get("attestation") or {}).get("git_revision"),
                            (runtime.get("attestation") or {}).get("library_sha256")),
           ("sdk_version", "harness_source_sha256", "harness_executable_sha256"),
           lambda runtime: runtime.get("core_source_dirty") == "0", _rust_runtime(mode), _rust_step, _rust_observations, 1,
           _rust_row(mode), _rust_build_proof) for mode in ("linked", "dynamic")),
    Host("octave", "Octave DAG-ML host", OCTAVE_AUGMENTATION_WIRE, _octave_identity, "octave-dag-binding",
         "dag_source_commit", lambda runtime: (None, runtime.get("native_library_sha256")),
         ("dag_ml_version", "octave_executable", *(key for key in OCTAVE_BUILD_HASHES if key != "native_library_sha256")),
         lambda runtime: runtime.get("dag_source_dirty") is False, _octave_runtime, _octave_step, _octave_observations, 1,
         _octave_row, _octave_build_proof, ("equals_calibration_rows",)),
)}
HOSTS_BY_RUN = {(host.wire, host.run_id): host for host in (*HOSTS.values(), *MIXTURE_HOSTS.values())}
WIRES = frozenset(host.wire for host in (*HOSTS.values(), *MIXTURE_HOSTS.values()))


def forwarded_axis(host: Host, method: str, native: dict, archived: dict) -> bool:
    """Whether the host's own recipe or observations say the dataset axis was passed to the augmenter."""
    return host.step(Context(host, method, native, archived))["axis_forwarded"]


def verify_augmentation_host_run(host: Host, method: str, native: dict, archived: dict, comparison: dict,
                                 route: str) -> dict:
    """Check one sealed host augmentation run against its Python SDK binding archive.

    ``native`` and ``archived`` are Core-verified records. Returns the facts a displayed row states.
    """
    if host.mixture:
        return _verify_mixture_run(host, method, native, archived, comparison, route)
    c = Context(host, method, native, archived)
    need, run, recipe, result, runtime = c.need, c.run, c.recipe, c.result, c.runtime
    fit, held = c.fit, c.held
    need(archived.get("wire") == host.wire and native.get("wire", METHODS_WIRE) == METHODS_WIRE, "archive wires")
    need((run["method"], run["scenario"], run["mode"], run["role"]) == (method, c.scenario, "in-n4a", "binding"),
         "run identity")
    need(native["run"]["role"] == "binding" and native["recipe"]["language"] == "Python", "primary is not a Python SDK binding")
    need(archived["datasetSha256"] == native["datasetSha256"] and archived["dataset"] == native["dataset"],
         "dataset differs from the Python archive")

    # Which SDK and which build ran it.
    need(host.identity(c), f"not the {host.label}")
    host.runtime(c)
    need(recipe.get("compute_dtype") == "float64", "compute dtype")

    # The recipe: the Python case's method, parameters, explicit seed and control step.
    step = host.step(c)
    python_steps = {item.get("id"): item for item in native["recipe"]["pipeline"]}
    python_step, control = python_steps.get("augmenter"), python_steps.get("sample-control")
    need(python_step is not None and control is not None
         and str(python_step.get("operator", "")).startswith("n4m.roles."), "Python recipe shape")
    need(step["params"] == python_step["params"], "parameters differ from the Python recipe")
    seed = step["params"].get("seed")
    need(type(seed) is int and seed >= 0, "no explicit seed")
    need(runtime.get("seed") == seed == c.base.get("seed") and c.observed.get("seeds") == [seed],
         "seed differs between recipe, runtime and observations")
    need("random_state" not in json.dumps(recipe) and "random_state" not in json.dumps(native["recipe"]),
         "an SDK-derived random state")
    need((step["variation_scope"], step["count"], step["selection"]) == ("batch", 1, "all")
         and control["params"] == CONTROL, "scope, count or selection")
    linked = recipe.get("source_case")
    need(isinstance(linked, dict) and linked.get("python_recipe_sha256") == native["memberSha256"]["recipe"]
         and set(linked) <= {"python_recipe_sha256", "method", "scenario"}
         and linked.get("method", method) == method and linked.get("scenario", c.scenario) == c.scenario,
         "recipe is not linked to the archived Python recipe")
    need(not step["axis_forwarded"] or fit["axis_unit"] == "nm", "axis forwarding")

    # The generated rows: one per calibration row, origin lineage, SDK-local identities.
    outputs = result["outputs"]
    need(len(outputs) == 1 + host.outputs, "sealed outputs")
    generated = [item for item in outputs if item.get("partition") == GENERATED_PARTITION]
    need(len(generated) == 1, "generated row block")
    (output,) = generated
    rows, features = len(fit["sample_ids"]), len(fit["x"][0])
    ids = output["sample_ids"]
    need(output["name"] == "spectra" and output["dtype"] == "float64" and output["shape"] == [rows, features]
         and len(output["values"]) == rows, "generated row block")
    need(output["origin_ids"] == fit["sample_ids"]
         and output["origin_sample_indices"] == list(range(rows)) and output["y"] == fit["y"],
         "origins, origin order or inherited targets")
    need(output["axis"] == fit["axis"] and output["axis_unit"] == fit["axis_unit"], "axis or unit")
    need(len(ids) == len(set(ids)) == rows and not set(ids) & {*fit["sample_ids"], *held["sample_ids"]}
         and ids != output["origin_ids"], "generated identities")
    primary = native["result"]["outputs"][0]
    need(primary.get("dtype") == "float32" and primary.get("partition") == GENERATED_PARTITION,
         "the primary rows are not binary32 generated calibration rows")

    # The SDK's observations, bound to the sealed rows by digest.
    observed = c.observed
    received = observed.get("augment_input")
    need(isinstance(received, dict) and set(received) == {"shape", "raw_f64le_sha256", *host.augment_input_flags}
         and received["shape"] == [rows, features] and received["raw_f64le_sha256"] == _f64_digest(fit["x"])
         and all(received[flag] is True for flag in host.augment_input_flags),
         "the augmenter did not receive the calibration rows")
    need(observed.get("generated_raw_f64le_sha256") == _f64_digest(output["values"]),
         "observed generated rows differ from the sealed rows")
    extra = host.observations(c)

    # The shared comparison: lineage, binary32 storage, no tolerance.
    need(comparison["comparison_kind"] == "sdk_generated_rows_vs_portable" and comparison["left"] == route
         and comparison["right"] == host.run_id and comparison["metric"] == "elementwise_allclose"
         and comparison["atol"] == 0.0 and comparison["rtol"] == 0.0
         and comparison["right_rounded_to_binary32"] is True, "comparison")
    host.build_proof(c)
    return {"seed": seed, "axis": DATASET_AXIS if step["axis_forwarded"] else None, "rows": rows, **extra}


def augmentation_host_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> tuple[str, dict]:
    """The displayed binding row of a verified host augmentation run, and its binding route."""
    host = HOSTS_BY_RUN[archived["wire"], comparison["right"]]
    return host.route, host.row(archived, facts, comparison, delta)
