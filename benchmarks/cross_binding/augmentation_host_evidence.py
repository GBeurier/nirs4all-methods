# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify sealed host-SDK sample-augmentation runs against the Python SDK archive of the same scope.

Each host SDK seals its own sample-augmentation qualification archives under its owner's wire (the R SDK
under ``nirs4all-r``, Core JS/WASM under ``nirs4all``, Core Rust under ``nirs4all-core``). Core opens them like any container, and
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
* a host whose build must be proven beyond its source commit (a published version and a hash of the
  executable that ran) is refused unless the run records both: a capability that is not proven is not staged.

It computes nothing new: the rows are the host's and the comparison is the shared elementwise one. This is a
host SDK route, not native DAG-ML parity: the generated rows live inside the SDK.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    R_AUGMENTATION_WIRE,
    RUST_AUGMENTATION_WIRE,
    WASM_AUGMENTATION_WIRE,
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

    def need(self, condition, message):
        if not condition:
            raise ValueError(f"{self.method}/{self.scenario}: incompatible {self.host.label} augmentation run ({message})")


@dataclass(frozen=True)
class Host:
    """What one host SDK seals differently: the common contract is ``verify_augmentation_host_run``."""

    route: str  # the displayed row's bindingRoute
    label: str
    wire: str
    language: str  # of the archived recipe
    sdk: str
    run_id: str  # the sealed run and its archive stem
    commit_key: str  # runtime key of the SDK's exact source commit
    library: Callable[[dict], tuple[str | None, str | None]]  # (Methods revision, libn4m sha256) a run records; None = not recorded
    expected_keys: tuple[str, ...]  # runtime keys a collector must be told the exact value of
    source_clean: Callable[[dict], bool]
    runtime: Callable[[Context], None]
    step: Callable[[Context], dict]
    observations: Callable[[Context], dict]
    outputs: int  # sealed outputs besides the generated rows
    row: Callable[[dict, dict, dict, dict], dict]
    build_proof: Callable[[Context], None] = lambda c: None  # checked last: the published version and executable the run records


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
           "no published Core version")
    c.need(bool(HEX40.fullmatch(str(runtime.get("sdk_git_commit")))) and runtime.get("sdk_source") == WASM_SOURCE,
           "the Core source is not recorded as an exact commit archive")
    c.need(runtime.get("core_native_source") == WASM_NATIVE_SOURCE.format(version=runtime["sdk_version"]),
           "the Core native is not the published one")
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
    """What a Rust run must still prove beyond its commit: a published Core version and the executable that ran."""
    runtime = c.runtime
    c.need(isinstance(runtime.get("sdk_version"), str) and bool(SEMVER.fullmatch(runtime["sdk_version"])),
           "no published Core version is recorded")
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


HOSTS = {host.route: host for host in (
    Host("r", "R SDK", R_AUGMENTATION_WIRE, "R", R_SDK, "r-sdk-binding", "sdk_git_commit",
         lambda runtime: (runtime.get("library_revision"), runtime.get("native_library_sha256")), (),
         lambda runtime: runtime.get("sdk_source_dirty") == "0", _r_runtime, _r_step, _r_observations, 0, _r_row),
    Host("js_wasm", "Core WASM SDK", WASM_AUGMENTATION_WIRE, "JavaScript", WASM_SDK, "wasm-sdk-binding",
         "sdk_git_commit", lambda runtime: (runtime.get("library_revision"), None),
         ("sdk_version", "core_native_wasm_sha256", "methods_wasm_sha256", "methods_js_sha256", "methods_version"),
         lambda runtime: runtime.get("sdk_source") == WASM_SOURCE, _wasm_runtime, _wasm_step, _wasm_observations, 1,
         _wasm_row),
    *(Host(f"rust_{mode}", f"Core Rust SDK ({mode})", RUST_AUGMENTATION_WIRE, "Rust", RUST_SDK, f"core-rust-{mode}",
           "core_git_commit",
           lambda runtime: ((runtime.get("attestation") or {}).get("git_revision"),
                            (runtime.get("attestation") or {}).get("library_sha256")),
           ("sdk_version", "harness_source_sha256", "harness_executable_sha256"),
           lambda runtime: runtime.get("core_source_dirty") == "0", _rust_runtime(mode), _rust_step, _rust_observations, 1,
           _rust_row(mode), _rust_build_proof) for mode in ("linked", "dynamic")),
)}
HOSTS_BY_RUN = {(host.wire, host.run_id): host for host in HOSTS.values()}
WIRES = frozenset(host.wire for host in HOSTS.values())


def forwarded_axis(host: Host, method: str, native: dict, archived: dict) -> bool:
    """Whether the host's own recipe or observations say the dataset axis was passed to the augmenter."""
    return host.step(Context(host, method, native, archived))["axis_forwarded"]


def verify_augmentation_host_run(host: Host, method: str, native: dict, archived: dict, comparison: dict,
                                 route: str) -> dict:
    """Check one sealed host augmentation run against its Python SDK binding archive.

    ``native`` and ``archived`` are Core-verified records. Returns the facts a displayed row states.
    """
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
    need(runtime.get("sdk") == host.sdk and recipe.get("sdk") == host.sdk and recipe.get("language") == host.language,
         f"not the {host.label}")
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
    need(observed.get("augment_input") == {"shape": [rows, features], "raw_f64le_sha256": _f64_digest(fit["x"])},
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
