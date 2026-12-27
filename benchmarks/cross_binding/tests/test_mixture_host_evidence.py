"""Supervised two-parent mixtures (Mixup, LocalMixup) sealed by the host SDKs: the second profile of the host contract.

Synthetic runs with the shape the five owner routes seal (R SDK, Core JS/WASM, Core Rust linked and dynamic, Octave DAG-ML):
the mixed rows with both parents, both weights and the mixed target per row, the held-out predictions beside them as a
fit-integrity block, the explicit seed, the exact augmenter input, and the refusals of folds and cross-validation.
"""

import json
import re
from copy import deepcopy

import numpy as np
import pytest

from benchmarks.cross_binding import matched_route_evidence as route
from benchmarks.cross_binding.augmentation_host_evidence import (
    CORE_MIXTURE_SOURCE,
    HOSTS,
    MIXTURE_HOSTS,
    OCTAVE_BUILD_HASHES,
    OCTAVE_DAG_CALLS,
    OCTAVE_HOST,
    OCTAVE_LEARNER,
    OCTAVE_MIXTURE_CV,
    OCTAVE_MIXTURE_OBSERVATIONS,
    OCTAVE_ONE_PARENT,
    OCTAVE_REFIT_HOLDOUT,
    R_LEARNER,
    R_MIXTURE_CV,
    R_MIXTURE_OBSERVATIONS,
    R_MIXTURE_TAIL,
    RUST_ENTRYPOINT,
    RUST_MIXTURE_OBSERVATIONS,
    RUST_SDK,
    RUST_TERMINAL,
    WASM_ENTRYPOINT,
    WASM_MIXTURE_OBSERVATIONS,
    _f64_column,
    _f64_digest,
    augmentation_host_row,
    verify_augmentation_host_run,
)
from benchmarks.cross_binding.matched_route_evidence import GENERATED_ROWS_KIND, edge
from benchmarks.cross_binding.pipeline_qualification import (
    CORE_MIXTURE_WIRE,
    METHODS_WIRE,
    MIXED_CALIBRATION,
    OCTAVE_MIXTURE_WIRE,
    QUALIFICATION_WIRES,
    R_AUGMENTATION_WIRE,
    R_MIXTURE_WIRE,
)
from benchmarks.cross_binding.tests.test_multi_target_prediction_identity import NODE
from benchmarks.cross_binding.tests.test_augmentation_host_evidence import (
    READER,
    read_with,
)

METHOD = "augmentation.mixup.local_mixup"
SCENARIO = "joint-neighbors-2-v1"
SEED = 1
ROUTE = "python-binding"
LIBRARY = "a" * 64
REVISION = "e" * 40
METHODS_VERSION = "1.6.0+abi.2.26.0"
RECIPE_DIGEST = "c" * 64
FIT_IDS = ["fit-1", "fit-2", "fit-3"]
HELD_IDS = ["held-1", "held-2"]
AXIS = [4000.0, 4010.0, 4020.0, 4030.0]
X = [[0.5, 1.5, 2.5, 3.5], [1.5, 2.5, 3.5, 4.5], [2.5, 3.5, 4.5, 5.5]]
Y = [1.0, 2.0, 3.0]
HELD_X = X[:2]
HELD_PREDICTIONS = [1.5, 2.5]
PARAMS = {"alpha": 0.65, "seed": SEED, "k_neighbors": 2}
PARENTS = [["fit-1", "fit-2"], ["fit-2", "fit-3"], ["fit-3", "fit-1"]]
WEIGHTS = [[0.25, 0.75], [0.5, 0.5], [0.75, 0.25]]  # dyadic: every mixed value is exact at binary32 and at binary64
LIBRARY_PATH = "/candidate/libn4m.so.2.26.0"
SNAPSHOT_PATH = "/tmp/private/libn4m.so.2.26.0"
OCTAVE_COMMIT = "a" * 40
OCTAVE_HASH = {key: str(index % 10) * 64 for index, key in enumerate(OCTAVE_BUILD_HASHES) if key != "native_library_sha256"}


def dataset():
    return deepcopy({"fit": {"sample_ids": FIT_IDS, "x": X, "y": Y, "x_dtype": "float32", "axis": AXIS, "axis_unit": "cm-1"},
                     "evaluate": {"sample_ids": HELD_IDS, "x": HELD_X, "y": Y[:2], "x_dtype": "float32", "axis": AXIS,
                                  "axis_unit": "cm-1"}})


def mixed(parents=PARENTS, weights=WEIGHTS):
    """The convex combination of each pair of calibration rows and of their targets."""
    index = {identifier: row for row, identifier in enumerate(FIT_IDS)}
    values = [[a * left + b * right for left, right in zip(X[index[p]], X[index[q]], strict=True)]
              for (p, q), (a, b) in zip(parents, weights, strict=True)]
    targets = [a * Y[index[p]] + b * Y[index[q]] for (p, q), (a, b) in zip(parents, weights, strict=True)]
    return values, targets


VALUES, TARGETS = mixed()
GENERATED_IDS = [f"mixed:{row}" for row in range(3)]


def python_record(method=METHOD):
    output = deepcopy({"name": "spectra", "sample_ids": GENERATED_IDS, "axis": AXIS, "axis_unit": "cm-1", "dtype": "float32",
                       "shape": [3, 4], "values": VALUES, "partition": MIXED_CALIBRATION, "parent_ids": PARENTS,
                       "parent_weights": WEIGHTS, "y": TARGETS})
    return {
        "wire": METHODS_WIRE, "datasetSha256": "d" * 64, "sha256": "p" * 64, "dataset": dataset(),
        "memberSha256": {"recipe": RECIPE_DIGEST},
        "run": {"method": method, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding",
                "runtime": {"sdk": "nirs4all", "library_revision": REVISION, "native_library_sha256": LIBRARY,
                            "methods_version": METHODS_VERSION}},
        "recipe": {"language": "Python", "pipeline": [
            {"id": "sample-control", "operator": "sample_augmentation",
             "params": {"count": 1, "selection": "all", "variation_scope": "batch"}},
            {"id": "augmenter", "operator": "n4m.roles.LocalMixup", "params": deepcopy(PARAMS)}]},
        "result": {"outputs": [output]},
    }


def generated_block(**extra):
    return deepcopy({"name": "spectra", "partition": MIXED_CALIBRATION, "sample_ids": GENERATED_IDS, "parent_ids": PARENTS,
                     "y": TARGETS, "axis": AXIS, "axis_unit": "cm-1", "dtype": "float64", "shape": [3, 4], "values": VALUES,
                     **extra})


def augment_input(shape_key, x_key):
    return {shape_key: [3, 4], x_key: _f64_digest(X), "y_raw_f64le_sha256": _f64_column(Y)}


def r_record():
    observations = {**{key: True for key in R_MIXTURE_OBSERVATIONS}, "self_parent_rows": [], "seeds": [SEED],
                    "augment_input": augment_input("shape", "raw_f64le_sha256"),
                    "generated_raw_f64le_sha256": _f64_digest(VALUES), "max_abs_heldout_minus_no_augmentation": 0.15,
                    "dag_cv_refusal": {"refused": True, "message_names_refit_only": True}}
    heldout = {"name": "y_pred", "partition": "evaluate", "learner": "nirs4all_pls", "sample_ids": HELD_IDS,
               "values": HELD_PREDICTIONS}
    return {
        "wire": R_MIXTURE_WIRE, "datasetSha256": "d" * 64, "sha256": "r" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding",
                "runtime": {"R": "4.3.3", "sdk": "nirs4all-r", "sdk_version": "0.8.0", "sdk_git_commit": "9" * 40,
                            "sdk_source_dirty": "0", "sdk_install_tree": "4" * 64, "n4m_r_version": "1.6.0",
                            "n4m_r_source_commit": "7" * 40, "n4m_r_so_sha256": "6" * 64, "library_revision": REVISION,
                            "native_library_sha256": LIBRARY, "dagml_version": "0.7.1", "dag_cli_sha256": "5" * 64,
                            "core_cli_sha256": "3" * 64}},
        "recipe": {"language": "R", "sdk": "nirs4all-r", "compute_dtype": "float64",
                   "source_case": {"python_recipe_sha256": RECIPE_DIGEST},
                   "pipeline": [{"id": "augmenter", "function": "nirs4all_sample_augmentation", "method": METHOD,
                                 "params": deepcopy(PARAMS), "variation_scope": "batch", "count": 1, "selection": "all"},
                                deepcopy(R_LEARNER), *deepcopy(R_MIXTURE_TAIL[1:])],
                   "dag_cv_refusal": deepcopy(R_MIXTURE_CV)},
        "result": {"outputs": [generated_block(parent_weights=deepcopy(WEIGHTS), partner_indices=[1, 2, 0]), heldout],
                   "observations": observations},
    }


def core_outputs():
    return [generated_block(profile="supervised_mixture", origin_ids=FIT_IDS, origin_sample_indices=[0, 1, 2],
                            parent_sample_indices=[[0, 1], [1, 2], [2, 0]], primary_weights=[w[0] for w in WEIGHTS]),
            {"name": "predictions", "partition": "held_out", "sample_ids": HELD_IDS, "dtype": "float64",
             "values": HELD_PREDICTIONS}]


def core_observations(keys):
    generated = core_outputs()[0]
    return {**{key: True for key in keys}, "method_id": METHOD, "profile": "supervised_mixture", "variation_scope": "batch",
            "seeds": [SEED], "augment_input": augment_input("x_shape", "x_raw_f64le_sha256"),
            "generated_raw_f64le_sha256": _f64_digest(VALUES), "mixed_y_raw_f64le_sha256": _f64_digest(TARGETS),
            "primary_weights_raw_f64le_sha256": _f64_digest(generated["primary_weights"]),
            "heldout_raw_f64le_sha256": _f64_digest(HELD_X), "same_parent_rows": [],
            "max_abs_prediction_vs_no_augmentation": 0.2}


def core_recipe(sdk, language, **extra):
    return {"language": language, "sdk": sdk, "compute_dtype": "float64",
            "source_case": {"method": METHOD, "scenario": SCENARIO, "python_recipe_sha256": RECIPE_DIGEST},
            "core_recipe": {"sample_augmentation": [{"class": f"n4m:{METHOD}", "params": deepcopy(PARAMS), "count": 1,
                                                     "selection": "all", "variation_scope": "batch"}],
                            "pipeline": [deepcopy(RUST_TERMINAL)]}, **extra}


def wasm_record():
    runtime = {"language": "JavaScript", "sdk": "nirs4all-core-js", "node": "v24.16.0", "platform": "linux-x64",
               "sdk_version": "0.7.0", "core_git_commit": "b" * 40, "core_source": CORE_MIXTURE_SOURCE,
               "core_native_wasm_sha256": "1" * 64, "core_native_source": "combined Core native WASM rebuilt",
               "methods_version": METHODS_VERSION, "library_revision": REVISION, "methods_wasm_sha256": "2" * 64,
               "methods_js_sha256": "3" * 64, "methods_estimator_roles_sha256": "4" * 64, "methods_runtime_linkage": "wasm",
               "harness_source_sha256": "8" * 64}
    return {
        "wire": CORE_MIXTURE_WIRE, "datasetSha256": "d" * 64, "sha256": "w" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding", "runtime": runtime},
        "recipe": core_recipe("nirs4all-core-js", "JavaScript", methods_runtime_linkage="wasm", entrypoint=WASM_ENTRYPOINT),
        "result": {"outputs": core_outputs(), "observations": core_observations(WASM_MIXTURE_OBSERVATIONS)},
    }


def rust_record(mode="linked", proven=True):
    """A Core Rust mixture run as the SDK seals it; ``proven=False`` lacks the version and executable hash it never recorded."""
    loaded = LIBRARY_PATH if mode == "linked" else SNAPSHOT_PATH
    runtime = {
        "methods_runtime_linkage": mode, "requested_library": LIBRARY_PATH, "requested_library_sha256": LIBRARY,
        "attestation": {"source_library_path": LIBRARY_PATH, "linkage": mode, "library_path": loaded,
                        "library_sha256": LIBRARY, "abi_version": [2, 26, 0], "version": METHODS_VERSION,
                        "git_revision": REVISION, "build_info": "n4m-build-capabilities-v1;blas=0;openmp=0;cuda=0"},
        "mapped_libn4m_before_first_call": [LIBRARY_PATH] if mode == "linked" else [], "language": "Rust",
        "sdk": RUST_SDK, "core_git_commit": "9" * 40, "core_source_dirty": "0", "harness_source_sha256": "8" * 64,
        "mapped_libn4m_after": [loaded]}
    if proven:
        runtime |= {"sdk_version": "0.7.0", "harness_executable_sha256": "5" * 64}
    return {
        "wire": CORE_MIXTURE_WIRE, "datasetSha256": "d" * 64, "sha256": "u" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding", "runtime": runtime},
        "recipe": core_recipe(RUST_SDK, "Rust", methods_runtime_linkage=mode, entrypoint=RUST_ENTRYPOINT),
        "result": {"outputs": core_outputs(), "observations": core_observations(RUST_MIXTURE_OBSERVATIONS)},
    }


def octave_record(proven=True):
    observations = {
        **{key: True for key in OCTAVE_MIXTURE_OBSERVATIONS}, "dag_calls": deepcopy(OCTAVE_DAG_CALLS), "seeds": [SEED],
        "augment_input": {**augment_input("shape", "raw_f64le_sha256"), "equals_calibration_rows": True,
                          "y_equals_calibration_targets": True},
        "self_parent_rows": [], "generated_raw_f64le_sha256": _f64_digest(VALUES),
        "max_abs_refit_minus_no_augmentation": 0.09,
        "dag_cv_refusal": {"refused": True, "message_names_refit_only": True, "no_draw_or_fit": True, "audit_operations": []},
        "one_parent_refusal": {"refused": True, "message_names_missing_target": True, "no_draw_or_fit": True}}
    heldout = {"name": "y_pred", "partition": "evaluate", "learner": OCTAVE_LEARNER["methodId"], "sample_ids": HELD_IDS,
               "values": HELD_PREDICTIONS}
    runtime = {
        "python": "3.11.14", "dag_source_commit": OCTAVE_COMMIT, "dag_source_dirty": False, **OCTAVE_HASH,
        "native_library": LIBRARY_PATH, "native_library_sha256": LIBRARY,
        "octave_executable": "/opt/conda/envs/octave/bin/octave-cli-10.3.0",
        "capture": {"worker_pid": 11, "methods_version": METHODS_VERSION, "octave": "10.3.0", "native_library": LIBRARY_PATH,
                    "role_pipeline_mex_sha256": OCTAVE_HASH["role_pipeline_mex_sha256"], "procedure_mex_mapped": True},
        "replay": {"worker_pid": 12, "methods_version": METHODS_VERSION, "octave": "10.3.0", "native_library": LIBRARY_PATH,
                   "role_pipeline_mex_sha256": OCTAVE_HASH["role_pipeline_mex_sha256"], "procedure_mex_mapped": False},
        "dag_cv_refusal": {"octave_driver": "dagml.cvRefitPredict", "returncode": 1}}
    if proven:
        runtime["dag_ml_version"] = "0.7.1"
    step = {"methodId": METHOD, "params": deepcopy(PARAMS), "variation_scope": "batch", "count": 1, "selection": "all",
            "axis": False, "targets": "mixed"}
    return {
        "wire": OCTAVE_MIXTURE_WIRE, "datasetSha256": "d" * 64, "sha256": "o" * 64, "dataset": dataset(),
        "run": {"method": METHOD, "scenario": SCENARIO, "mode": "in-n4a", "role": "binding", "runtime": runtime},
        "recipe": {"language": "Octave", "compute_dtype": "float64", "host": OCTAVE_HOST,
                   "source_case": {"python_recipe_sha256": RECIPE_DIGEST},
                   "operator": {"type": "N4mRolePipeline", "steps": [deepcopy(OCTAVE_LEARNER)], "sample_augmentations": [step]},
                   "contrast_operator": {"type": "N4mRolePipeline", "steps": [deepcopy(OCTAVE_LEARNER)]},
                   "refit_holdout": deepcopy(OCTAVE_REFIT_HOLDOUT), "dag_cv_refusal": deepcopy(OCTAVE_MIXTURE_CV),
                   "one_parent_refusal": deepcopy(OCTAVE_ONE_PARENT)},
        "result": {"outputs": [generated_block(parent_weights=deepcopy(WEIGHTS), partner_indices=[1, 2, 0]), heldout],
                   "observations": observations},
    }


# Per route: the host profile, the run id its comparison names, how to build the run and where its augmenter step lives.
ROUTES = {
    "r": ("r-sdk-binding", r_record, lambda r: r["recipe"]["pipeline"][0]),
    "js_wasm": ("core-wasm", wasm_record, lambda r: r["recipe"]["core_recipe"]["sample_augmentation"][0]),
    "rust_linked": ("core-linked", lambda: rust_record("linked"), lambda r: r["recipe"]["core_recipe"]["sample_augmentation"][0]),
    "rust_dynamic": ("core-dynamic", lambda: rust_record("dynamic"),
                     lambda r: r["recipe"]["core_recipe"]["sample_augmentation"][0]),
    "octave": ("octave-dag-binding", octave_record, lambda r: r["recipe"]["operator"]["sample_augmentations"][0]),
}
CORE_ROUTES = ("js_wasm", "rust_linked", "rust_dynamic")


def comparison(run_id, native, archived):
    outputs = {ROUTE: {"outputs": native["result"]["outputs"]}, run_id: {"outputs": route.comparable_outputs(archived)}}
    return edge(outputs, ROUTE, run_id, GENERATED_ROWS_KIND, {"atol": 0.0, "rtol": 0.0}, binary32_right=True)


def verify(key, native=None, archived=None, compared=None, method=METHOD):
    run_id, build, _ = ROUTES[key]
    native, archived = native or python_record(method), archived or build()
    return verify_augmentation_host_run(MIXTURE_HOSTS[key], method, native, archived,
                                        compared or comparison(run_id, native, archived), ROUTE)


def generated(archived):
    return next(o for o in archived["result"]["outputs"] if o["partition"] == MIXED_CALIBRATION)


def heldout(archived):
    return next(o for o in archived["result"]["outputs"] if o["partition"] != MIXED_CALIBRATION)


@pytest.mark.parametrize("key", sorted(ROUTES))
def test_a_matching_mixture_run_is_verified_and_displayed_as_a_host_route_with_no_binding_timing(key):
    run_id, build, _ = ROUTES[key]
    native, archived = python_record(), build()
    facts = verify(key, native, archived)
    assert facts["seed"] == SEED and facts["rows"] == 3 and facts["self_parent_rows"] == [] and facts["heldout_rows"] == 2
    assert facts["profile"] == "supervised_mixture" and facts["axis"] is None
    delta = {"metric": "Max absolute spectral difference", "value": 0.0, "tolerance": 0.0}
    identity, row = augmentation_host_row(archived, facts, comparison(run_id, native, archived), delta)
    assert identity == key and row["bindingRoute"] == key and row["implementationType"] == "binding"
    assert row["nativeCheck"] == "pass" and row["status"] == "measured" and ("mixture" in row["symbol"] or "mixed" in row["symbol"])
    assert "held-out predictions" in row["note"] and "fit integrity" in row["note"] and "are not compared" in row["note"]
    assert "not native DAG-ML parity" in row["note"]
    assert "milliseconds" not in row and "elapsed" not in row["note"]


def test_the_three_mixture_wires_are_distinct_registered_wires_of_their_owners():
    wires = {host.route: host.wire for host in MIXTURE_HOSTS.values()}
    assert wires == {"r": R_MIXTURE_WIRE, "js_wasm": CORE_MIXTURE_WIRE, "rust_linked": CORE_MIXTURE_WIRE,
                     "rust_dynamic": CORE_MIXTURE_WIRE, "octave": OCTAVE_MIXTURE_WIRE}
    assert {R_MIXTURE_WIRE, CORE_MIXTURE_WIRE, OCTAVE_MIXTURE_WIRE} <= QUALIFICATION_WIRES
    single = {host.wire for host in HOSTS.values()}
    assert not single & {R_MIXTURE_WIRE, CORE_MIXTURE_WIRE, OCTAVE_MIXTURE_WIRE}
    assert {host.run_id for host in MIXTURE_HOSTS.values()} == {"r-sdk-binding", "core-wasm", "core-linked", "core-dynamic",
                                                                "octave-dag-binding"}
    assert all(host.mixture and host.augment_input for host in MIXTURE_HOSTS.values())


def test_the_two_rust_linkage_modes_are_distinct_hosts_on_the_shared_core_wire():
    linked, dynamic = MIXTURE_HOSTS["rust_linked"], MIXTURE_HOSTS["rust_dynamic"]
    assert linked.wire == dynamic.wire == CORE_MIXTURE_WIRE and linked.run_id != dynamic.run_id
    with pytest.raises(ValueError, match="incompatible Core Rust SDK \\(dynamic\\) augmentation run"):
        verify("rust_dynamic", archived=rust_record("linked"), compared=comparison("core-dynamic", python_record(), rust_record("linked")))
    with pytest.raises(ValueError, match="incompatible Core Rust SDK \\(linked\\) augmentation run"):
        verify("rust_linked", archived=rust_record("dynamic"), compared=comparison("core-linked", python_record(), rust_record("dynamic")))


@pytest.mark.parametrize("key", ["r", "js_wasm", "octave"])
def test_a_host_profile_cannot_verify_another_hosts_mixture_archive(key):
    other = next(name for name in ("r", "js_wasm", "octave") if name != key)
    run_id, build, _ = ROUTES[other]
    with pytest.raises(ValueError, match="incompatible"):
        verify(key, archived=build(), compared=comparison(run_id, python_record(), build()))


def test_the_single_parent_profile_refuses_a_mixture_archive_and_the_mixture_profile_refuses_a_single_parent_run():
    archived = r_record()
    with pytest.raises(ValueError):
        verify_augmentation_host_run(HOSTS["r"], METHOD, python_record(), archived,
                                     comparison("r-sdk-binding", python_record(), archived), ROUTE)
    archived = deepcopy(archived)
    archived["wire"] = R_AUGMENTATION_WIRE
    with pytest.raises(ValueError, match="incompatible R SDK augmentation run"):
        verify("r", archived=archived, compared=comparison("r-sdk-binding", python_record(), r_record()))


# ---- global Mixup: a row may be its own second parent, and the sealed run must say so ----

GLOBAL = "augmentation.mixup.mixup"
SELF_PARENTS = [["fit-1", "fit-1"], ["fit-2", "fit-3"], ["fit-3", "fit-2"]]  # the second parents are each calibration row once


def self_parent_runs(key):
    values, targets = mixed(SELF_PARENTS)
    _, build, _ = ROUTES[key]
    native, archived = python_record(GLOBAL), build()
    archived["run"]["method"] = GLOBAL
    step, observed = ROUTES[key][2](archived), archived["result"]["observations"]
    for name, value in (("method", GLOBAL), ("methodId", GLOBAL), ("class", f"n4m:{GLOBAL}")):
        if name in step:
            step[name] = value
    if "method_id" in observed:
        observed["method_id"] = GLOBAL
    if "method" in archived["recipe"]["source_case"]:
        archived["recipe"]["source_case"]["method"] = GLOBAL
    for record in (native, archived):
        for output in record["result"]["outputs"]:
            if output["partition"] == MIXED_CALIBRATION:
                output.update(values=values, y=targets, parent_ids=deepcopy(SELF_PARENTS))
                if "partner_indices" in output:
                    output["partner_indices"] = [0, 2, 1]
                if "parent_sample_indices" in output:
                    output["parent_sample_indices"] = [[0, 0], [1, 2], [2, 1]]
    return native, archived, values, targets


def reseal_self_parent(key, archived, values, targets):
    observed = archived["result"]["observations"]
    if "generated_raw_f64le_sha256" in observed:
        observed["generated_raw_f64le_sha256"] = _f64_digest(values)
    if "mixed_y_raw_f64le_sha256" in observed:
        observed["mixed_y_raw_f64le_sha256"] = _f64_digest(targets)
        observed["same_parent_rows"] = [0]
    else:
        observed["self_parent_rows"] = [1]  # R and Octave count rows from 1


@pytest.mark.parametrize("key", sorted(ROUTES))
def test_global_mixup_records_a_row_that_is_its_own_second_parent_and_displays_it(key):
    native, archived, values, targets = self_parent_runs(key)
    reseal_self_parent(key, archived, values, targets)
    run_id = ROUTES[key][0]
    facts = verify(key, native, archived, method=GLOBAL)
    assert facts["self_parent_rows"] == [0]
    _, row = augmentation_host_row(archived, facts, comparison(run_id, native, archived),
                                   {"metric": "m", "value": 0.0, "tolerance": 0.0})
    assert "row 1 are their own second parent" in row["note"] or "rows 1 are their own second parent" in row["note"]


@pytest.mark.parametrize("key", ["r", "js_wasm", "octave"])
def test_a_self_parent_row_the_run_does_not_report_is_refused(key):
    native, archived, values, targets = self_parent_runs(key)
    reseal_self_parent(key, archived, values, targets)
    observed = archived["result"]["observations"]
    observed["same_parent_rows" if key == "js_wasm" else "self_parent_rows"] = []
    with pytest.raises(ValueError, match="incompatible"):
        verify(key, native, archived, method=GLOBAL)


def test_a_local_mixup_row_may_never_be_its_own_second_parent():
    native, archived, values, targets = self_parent_runs("r")
    native["run"]["method"] = archived["run"]["method"] = METHOD
    reseal_self_parent("r", archived, values, targets)
    archived["recipe"]["pipeline"][0]["method"] = METHOD
    with pytest.raises(ValueError, match="invalid mixture parents"):
        verify("r", native, archived, comparison("r-sdk-binding", native, archived), method=METHOD)


# ---- the refusals, shared by the five routes: each is one fact changed in an otherwise matching run ----


def mutate(edit):
    def apply(key, native, archived):
        edit(key, native, archived)
    return apply


def on_generated(name, value):
    return mutate(lambda key, native, archived: generated(archived).__setitem__(name, value))


def on_observation(name, value):
    return mutate(lambda key, native, archived: archived["result"]["observations"].__setitem__(name, value))


def on_runtime(name, value):
    return mutate(lambda key, native, archived: archived["run"]["runtime"].__setitem__(name, value))


def on_step(name, value):
    return mutate(lambda key, native, archived: ROUTES[key][2](archived).__setitem__(name, value))


def other_params(key, native, archived):
    ROUTES[key][2](archived)["params"] = {**PARAMS, "alpha": 0.5}


def no_seed(key, native, archived):
    del ROUTES[key][2](archived)["params"]["seed"]


def derived_state(key, native, archived):
    ROUTES[key][2](archived)["params"]["random_state"] = 3


def no_heldout(key, native, archived):
    archived["result"]["outputs"].remove(heldout(archived))


def third_output(key, native, archived):
    archived["result"]["outputs"].append({**heldout(archived), "name": "fold_predictions", "partition": "fold:0"})


def heldout_other_rows(key, native, archived):
    heldout(archived)["sample_ids"] = ["held-1", "fit-1"]


def heldout_not_finite(key, native, archived):
    heldout(archived)["values"] = [1.5, float("nan")]


def second_generated_block(key, native, archived):
    archived["result"]["outputs"].append(deepcopy(generated(archived)))


def parent_is_a_heldout_row(key, native, archived):
    generated(archived)["parent_ids"][1][1] = "held-1"


def first_parents_reordered(key, native, archived):
    generated(archived)["parent_ids"][0], generated(archived)["parent_ids"][1] = (
        generated(archived)["parent_ids"][1], generated(archived)["parent_ids"][0])


def targets_inherited(key, native, archived):
    generated(archived)["y"] = list(Y)


def weights_swapped(key, native, archived):
    block = generated(archived)
    if "primary_weights" in block:
        block["primary_weights"] = [w[1] for w in WEIGHTS]
    else:
        block["parent_weights"] = [[b, a] for a, b in WEIGHTS]


def weights_not_convex(key, native, archived):
    block = generated(archived)
    if "primary_weights" in block:
        block["primary_weights"] = [1.0, 0.5, 0.75]
    else:
        block["parent_weights"] = [[1.0, 0.0], [0.5, 0.5], [0.75, 0.25]]


def other_values(key, native, archived):
    generated(archived)["values"] = [[v + 1.0 for v in row] for row in VALUES]


def other_ids(key, native, archived):
    generated(archived)["sample_ids"] = ["held-1", "mixed:1", "mixed:2"]


def augmenter_other_targets(key, native, archived):
    observed = archived["result"]["observations"]
    observed["augment_input"] = {**observed["augment_input"], "y_raw_f64le_sha256": "0" * 64}


def augmenter_other_rows(key, native, archived):
    observed = archived["result"]["observations"]
    name = "raw_f64le_sha256" if "raw_f64le_sha256" in observed["augment_input"] else "x_raw_f64le_sha256"
    observed["augment_input"] = {**observed["augment_input"], name: "0" * 64}


def no_cv_refusal(key, native, archived):
    observed = archived["result"]["observations"]
    if key in ("r", "octave"):
        observed["dag_cv_refusal"] = {**observed["dag_cv_refusal"], "refused": False}
    else:
        observed["trained_export_refused"] = False


def no_one_parent_refusal(key, native, archived):
    archived["result"]["observations"]["one_parent_refusal"] = {"refused": False}


def python_sealed_elsewhere(key, native, archived):
    native["wire"] = R_MIXTURE_WIRE


def primary_is_not_binary32(key, native, archived):
    native["result"]["outputs"][0]["dtype"] = "float64"


COMMON_REFUSED = {
    "wire": mutate(lambda key, native, archived: archived.__setitem__("wire", METHODS_WIRE)),
    "single-parent augmentation wire": mutate(lambda key, native, archived: archived.__setitem__("wire", R_AUGMENTATION_WIRE)),
    "primary sealed by another owner": python_sealed_elsewhere,
    "other scenario": mutate(lambda key, native, archived: archived["run"].__setitem__("scenario", "another")),
    "other role": mutate(lambda key, native, archived: archived["run"].__setitem__("role", "reference")),
    "other mode": mutate(lambda key, native, archived: archived["run"].__setitem__("mode", "pipeline")),
    "other dataset digest": mutate(lambda key, native, archived: archived.__setitem__("datasetSha256", "0" * 64)),
    "other dataset": mutate(lambda key, native, archived: archived["dataset"]["fit"].__setitem__("y", [1.0, 2.0, 4.0])),
    "unlinked recipe": mutate(lambda key, native, archived: archived["recipe"].__setitem__(
        "source_case", {"python_recipe_sha256": "0" * 64})),
    "other parameters": other_params,
    "no explicit seed": no_seed,
    "SDK-derived random state": derived_state,
    "seed differs from the observations": on_observation("seeds", [SEED + 1]),
    "sample scope": on_step("variation_scope", "sample"),
    "more than one mixed row per row": on_step("count", 2),
    "selection": on_step("selection", "random"),
    "held-out predictions lost": no_heldout,
    "a fold or cross-validation result sealed beside the rows": third_output,
    "held-out predictions of other rows": heldout_other_rows,
    "held-out predictions not finite": heldout_not_finite,
    "two generated blocks": second_generated_block,
    "a held-out row as a second parent": parent_is_a_heldout_row,
    "first parents reordered": first_parents_reordered,
    "targets inherited instead of mixed": targets_inherited,
    "weights swapped between the parents": weights_swapped,
    "weights not convex": weights_not_convex,
    "mixed values of other rows": other_values,
    "a generated ID that is a held-out ID": other_ids,
    "other axis": on_generated("axis", [1.0, 2.0, 3.0, 4.0]),
    "other unit": on_generated("axis_unit", "nm"),
    "other partition": on_generated("partition", "generated_calibration"),
    "other shape": on_generated("shape", [3, 5]),
    "binary32 rows": on_generated("dtype", "float32"),
    "the augmenter did not receive the calibration targets": augmenter_other_targets,
    "the augmenter did not receive the calibration rows": augmenter_other_rows,
    "observed rows are not the sealed rows": on_observation("generated_raw_f64le_sha256", "0" * 64),
    "the Python primary is not binary32": primary_is_not_binary32,
    "fold or cross-validation refusal not recorded": no_cv_refusal,
}
ROUTE_REFUSED = {
    "r": {
        "not the R SDK": on_runtime("sdk", "nirs4all"),
        "unrecorded R SDK commit": on_runtime("sdk_git_commit", "dcd8a09"),
        "dirty R SDK": on_runtime("sdk_source_dirty", "1"),
        "unidentified n4m R library": on_runtime("n4m_r_so_sha256", "short"),
        "other Methods revision": on_runtime("library_revision", "f" * 40),
        "other Methods library": on_runtime("native_library_sha256", "b" * 64),
        "no DAG-ML version": on_runtime("dagml_version", None),
        "unidentified install tree": on_runtime("sdk_install_tree", "short"),
        "unidentified DAG-ML CLI": on_runtime("dag_cli_sha256", "short"),
        "unidentified Core CLI": on_runtime("core_cli_sha256", None),
        "other augmenter function": on_step("function", "nirs4all_native_augmentation"),
        "an axis reached the mixture": on_step("axis", "dataset.fit.axis"),
        "DAG refusal declaration": mutate(lambda key, native, archived: archived["recipe"].__setitem__(
            "dag_cv_refusal", {**R_MIXTURE_CV, "folds": 5})),
        "targets not mixed in the learner": on_observation("targets_mixed", False),
        "self-parent rows not reported": on_observation("self_parent_rows", [1]),
        "the augmentation did not change the held-out fit": on_observation("max_abs_heldout_minus_no_augmentation", 0.0),
    },
    "js_wasm": {
        "other SDK": on_runtime("sdk", "nirs4all"),
        "no Core version": on_runtime("sdk_version", None),
        "source is not an exact commit archive": on_runtime("core_source", "a checkout"),
        "WebAssembly module not identified": on_runtime("core_native_wasm_sha256", "short"),
        "estimator roles not identified": on_runtime("methods_estimator_roles_sha256", None),
        "host source not identified": on_runtime("harness_source_sha256", None),
        "other Methods version": on_runtime("methods_version", "1.5.0+abi.2.0.0"),
        "other Methods revision": on_runtime("library_revision", "f" * 40),
        "not the wasm linkage": on_runtime("methods_runtime_linkage", "native"),
        "other terminal": mutate(lambda key, native, archived: archived["recipe"]["core_recipe"].__setitem__("pipeline", [])),
        "other profile": on_observation("profile", "origin"),
        "other method in the observations": on_observation("method_id", "augmentation.mixup.mixup"),
        "caller rows mutated": on_observation("caller_rows_not_mutated", False),
        "every row has two calibration parents is false": on_observation("every_row_has_two_calibration_parents", False),
        "mixed targets digest": on_observation("mixed_y_raw_f64le_sha256", "0" * 64),
        "weights digest": on_observation("primary_weights_raw_f64le_sha256", "0" * 64),
        "held-out rows digest": on_observation("heldout_raw_f64le_sha256", "0" * 64),
        "the augmentation did not change the held-out fit": on_observation("max_abs_prediction_vs_no_augmentation", 0.0),
    },
    "octave": {
        "other host": mutate(lambda key, native, archived: archived["recipe"].__setitem__("host", "another controller")),
        "dirty DAG-ML source": on_runtime("dag_source_dirty", True),
        "unrecorded DAG-ML commit": on_runtime("dag_source_commit", "abc"),
        "other Methods library": on_runtime("native_library_sha256", "b" * 64),
        "the held-out replay augmented": mutate(lambda key, native, archived: archived["run"]["runtime"]["replay"].__setitem__(
            "procedure_mex_mapped", True)),
        "other driver": mutate(lambda key, native, archived: archived["run"]["runtime"]["dag_cv_refusal"].__setitem__(
            "octave_driver", "another")),
        "targets not declared mixed": mutate(lambda key, native, archived: ROUTES[key][2](archived).__setitem__(
            "targets", "origin")),
        "an axis reached the mixture": on_step("axis", True),
        "other DAG calls": on_observation("dag_calls", {"capture": ["REFIT"], "replay": []}),
        "the augmenter did not receive the calibration rows": mutate(
            lambda key, native, archived: archived["result"]["observations"]["augment_input"].__setitem__(
                "equals_calibration_rows", False)),
        "the augmentation did not change the REFIT predictions": on_observation("max_abs_refit_minus_no_augmentation", 0.0),
        "one-parent refusal not recorded": no_one_parent_refusal,
        "fold refusal drew or fitted": mutate(
            lambda key, native, archived: archived["result"]["observations"]["dag_cv_refusal"].__setitem__("no_draw_or_fit", False)),
        "unidentified extension": on_runtime("dag_ml_extension_sha256", "short"),
        "unidentified MEX": on_runtime("procedure_mex_sha256", None),
    },
}
for _key in ("rust_linked", "rust_dynamic"):
    ROUTE_REFUSED[_key] = {
        "other SDK": on_runtime("sdk", "nirs4all"),
        "dirty Core source": on_runtime("core_source_dirty", "1"),
        "unrecorded Core commit": on_runtime("core_git_commit", "dcd8a09"),
        "host source not identified": on_runtime("harness_source_sha256", None),
        "other linkage in the recipe": mutate(lambda key, native, archived: archived["recipe"].__setitem__(
            "methods_runtime_linkage", "static")),
        "other entrypoint": mutate(lambda key, native, archived: archived["recipe"].__setitem__("entrypoint", "other")),
        "other Methods revision": mutate(
            lambda key, native, archived: archived["run"]["runtime"]["attestation"].__setitem__("git_revision", "f" * 40)),
        "library attestation of another file": mutate(
            lambda key, native, archived: archived["run"]["runtime"]["attestation"].__setitem__("library_sha256", "b" * 64)),
        "other terminal": mutate(lambda key, native, archived: archived["recipe"]["core_recipe"].__setitem__("pipeline", [])),
        "other profile": on_observation("profile", "origin"),
        "terminal fit differs from the plain fit": on_observation("terminal_fit_equals_plain_fit_on_sdk_training_view", False),
        "heldout rows digest": on_observation("heldout_raw_f64le_sha256", "0" * 64),
        "the augmentation did not change the held-out prediction": on_observation("max_abs_prediction_vs_no_augmentation", 0.0),
    }
CASES = [(key, label) for key in sorted(ROUTES) for label in sorted({**COMMON_REFUSED, **ROUTE_REFUSED[key]})]


@pytest.mark.parametrize(("key", "label"), CASES)
def test_a_mixture_run_that_differs_in_provenance_is_refused(key, label):
    run_id, build, _ = ROUTES[key]
    native, archived = python_record(), build()
    {**COMMON_REFUSED, **ROUTE_REFUSED[key]}[label](key, native, archived)
    try:
        compared = comparison(run_id, native, archived)
    except (ValueError, KeyError, StopIteration):
        return  # the shared comparison already refuses these rows
    with pytest.raises(ValueError, match=re.escape(f"incompatible {MIXTURE_HOSTS[key].label} augmentation run")):
        verify(key, native, archived, compared)


def test_every_mutation_is_a_real_change_to_a_matching_run():
    for key, label in CASES:
        _, build, _ = ROUTES[key]
        before_native, before_archived = python_record(), build()
        native, archived = deepcopy(before_native), deepcopy(before_archived)
        {**COMMON_REFUSED, **ROUTE_REFUSED[key]}[label](key, native, archived)
        assert (native, archived) != (before_native, before_archived), f"{key}: {label} changed nothing"


# The same defect sealed by the Python SDK and by the host agrees in the comparison and must still be refused by the contract
# itself: the lineage comparison alone never admits a held-out parent, a non-convex weight or a target that is not mixed.


def both(edit):
    def apply(key, native, archived):
        edit(native["result"]["outputs"][0], key)
        edit(generated(archived), key)
    return apply


def consistent_weights(output, key):
    first = [1.0, *[w[0] for w in WEIGHTS[1:]]]
    if "primary_weights" in output:
        output["primary_weights"] = first
    else:
        output["parent_weights"] = [[a, 1 - a] for a in first]


CONSISTENT = {
    "a held-out row as a second parent": both(lambda output, key: output["parent_ids"][1].__setitem__(1, "held-1")),
    "first parents are not the calibration rows in order": both(lambda output, key: output["parent_ids"].reverse()),
    "targets inherited instead of mixed": both(lambda output, key: output.__setitem__("y", list(Y))),
    "a weight that is not strictly inside the convex range": both(consistent_weights),
    "generated IDs reuse a calibration ID": both(lambda output, key: output.__setitem__("sample_ids", ["fit-1", "mixed:1", "mixed:2"])),
    "mixed rows that are not the convex combination": both(lambda output, key: output["values"][1].__setitem__(0, 9.0)),
}


@pytest.mark.parametrize(("key", "label"), [(key, label) for key in sorted(ROUTES) for label in sorted(CONSISTENT)])
def test_a_defect_both_records_share_is_still_refused_by_the_host_contract(key, label):
    run_id, build, _ = ROUTES[key]
    native, archived = python_record(), build()
    CONSISTENT[label](key, native, archived)
    compared = comparison(run_id, native, archived)  # the lineage comparison cannot tell: it agrees
    assert compared["status"] == "pass"
    with pytest.raises(ValueError, match=re.escape(f"incompatible {MIXTURE_HOSTS[key].label} augmentation run")):
        verify(key, native, archived, compared)


# ---- a run that records no build proof is refused only after every other check ----


@pytest.mark.parametrize("mode", ["linked", "dynamic"])
def test_a_rust_mixture_run_that_records_no_sdk_version_and_no_executable_is_refused_for_exactly_that(mode):
    archived = rust_record(mode, proven=False)
    key = f"rust_{mode}"
    compared = comparison(f"core-{mode}", python_record(), archived)  # the rows, parents, weights and targets all agree
    with pytest.raises(ValueError, match="no Core SDK version is recorded"):
        verify(key, archived=archived, compared=compared)
    archived["run"]["runtime"]["sdk_version"] = "0.7.0"
    with pytest.raises(ValueError, match="the executable that ran is not identified by a sha256"):
        verify(key, archived=archived, compared=compared)
    archived["run"]["runtime"]["harness_executable_sha256"] = "5" * 64
    assert verify(key, archived=archived, compared=compared)["rows"] == 3


def test_an_octave_mixture_run_that_records_no_dag_ml_version_is_refused_for_exactly_that():
    archived = octave_record(proven=False)
    compared = comparison("octave-dag-binding", python_record(), archived)
    with pytest.raises(ValueError, match="no DAG-ML version is recorded"):
        verify("octave", archived=archived, compared=compared)
    archived["run"]["runtime"]["dag_ml_version"] = "0.7.1"
    assert verify("octave", archived=archived, compared=compared)["rows"] == 3


def test_a_missing_build_proof_is_not_waivable_by_an_unrelated_defect_elsewhere():
    archived = octave_record(proven=False)
    archived["result"]["observations"]["seeds"] = [SEED + 1]  # an earlier defect is reported before the build proof
    with pytest.raises(ValueError, match="seed differs between recipe and observations"):
        verify("octave", archived=archived, compared=comparison("octave-dag-binding", python_record(), archived))


# ---- the comparison keeps the lineage of a mixture: parents, weights and targets, never the generated IDs ----


def test_mixed_rows_are_matched_by_parents_weights_and_targets_never_by_their_ids():
    native, archived = python_record(), r_record()
    generated(archived)["sample_ids"] = ["other-a", "other-b", "other-c"]
    compared = comparison("r-sdk-binding", native, archived)
    assert compared["status"] == "pass" and compared["max_abs_error"] == 0.0
    assert compared["comparison_scope"] == "generated mixed calibration spectra, parent IDs, weights and targets"
    for change in ({"parent_ids": [PARENTS[1], PARENTS[0], PARENTS[2]]}, {"y": [1.0, 2.0, 9.0]},
                   {"parent_weights": [[0.5, 0.5], [0.5, 0.5], [0.75, 0.25]]}, {"axis": [1.0, 2.0, 3.0, 4.0]},
                   {"axis_unit": "nm"}):
        changed = r_record()
        generated(changed).update(change)
        with pytest.raises(ValueError, match="different"):
            comparison("r-sdk-binding", native, changed)


def test_a_core_run_states_only_the_first_weight_and_the_second_is_the_remainder():
    native, archived = python_record(), wasm_record()
    (output,) = route.comparable_outputs(archived)[:1]
    assert output["parent_weights"] == [[w[0], 1 - w[0]] for w in WEIGHTS] and "primary_weights" in output
    assert comparison("core-wasm", native, archived)["status"] == "pass"
    archived["result"]["outputs"][0]["primary_weights"] = [0.5, 0.5, 0.75]
    with pytest.raises(ValueError, match="different parent_weights"):
        comparison("core-wasm", native, archived)


def test_the_comparison_is_exact_at_binary32_storage_and_reports_a_difference():
    native, archived = python_record(), r_record()
    generated(archived)["values"][0][0] += 1e-9  # a binary64 difference far below binary32 storage: identical when stored
    assert comparison("r-sdk-binding", native, archived)["max_abs_error"] == 0.0
    generated(archived)["values"][0][0] += 1e-3
    compared = comparison("r-sdk-binding", native, archived)
    assert compared["status"] == "fail" and compared["max_abs_error"] > 0
    assert not np.isclose(compared["max_abs_error"], 0.0)


def test_a_comparison_other_than_the_exact_binary32_lineage_comparison_is_refused():
    native, archived = python_record(), r_record()
    for change in ({"comparison_kind": "sdk_variant_vs_portable"}, {"atol": 1e-6}, {"rtol": 1e-6},
                   {"right_rounded_to_binary32": False}, {"left": "someone-else"}, {"right": "core-wasm"},
                   {"metric": "max_abs"}):
        with pytest.raises(ValueError, match="comparison"):
            verify("r", native, archived, {**comparison("r-sdk-binding", native, archived), **change})


def test_the_receipt_is_json_serialisable_and_carries_no_timing():
    native, archived = python_record(), r_record()
    facts = verify("r", native, archived)
    _, row = augmentation_host_row(archived, facts, comparison("r-sdk-binding", native, archived),
                                   {"metric": "m", "value": 0.0, "tolerance": 0.0})
    text = json.dumps(row)
    assert "elapsed" not in text and "milliseconds" not in text and "timing" not in text


# ---- the three mixture wires are read only when named, and only under their own owner ----

MIXTURE_WIRE_OWNERS = {CORE_MIXTURE_WIRE: "nirs4all-core", R_MIXTURE_WIRE: "nirs4all-r", OCTAVE_MIXTURE_WIRE: "dag-ml"}


def test_the_python_and_javascript_readers_register_the_same_qualification_wires():
    text = READER.read_text(encoding="utf-8")
    declared = set(re.findall(r'export const [A-Z_]*WIRE = "([^"]+)"', text))
    assert declared == set(QUALIFICATION_WIRES)
    owners = dict(re.findall(r'\[([A-Z_]*WIRE)\]: "([^"]+)"', text))
    assert len(owners) == len(QUALIFICATION_WIRES)
    assert {wire: owners[name] for wire, name in
            ((CORE_MIXTURE_WIRE, "CORE_MIXTURE_WIRE"), (R_MIXTURE_WIRE, "R_MIXTURE_WIRE"),
             (OCTAVE_MIXTURE_WIRE, "OCTAVE_MIXTURE_WIRE"))} == MIXTURE_WIRE_OWNERS


@pytest.mark.skipif(NODE is None, reason="Node.js 18 or newer is required")
@pytest.mark.parametrize(("wire", "owner"), sorted(MIXTURE_WIRE_OWNERS.items()))
def test_a_mixture_archive_is_read_only_when_its_wire_is_named_and_only_under_its_owner(wire, owner):
    assert read_with(wire, artifacts_from=(wire, owner))["wire"] == wire
    assert "Unsupported archived record" in read_with(None, artifacts_from=(wire, owner))["error"]
    assert "Unsupported archived record" in read_with(METHODS_WIRE, artifacts_from=(wire, owner))["error"]
    for other in set(MIXTURE_WIRE_OWNERS) - {wire}:
        assert "Unsupported archived record" in read_with(other, artifacts_from=(wire, owner))["error"]
    assert "Unsupported archived record" in read_with(wire, artifacts_from=(METHODS_WIRE, "nirs4all-methods"))["error"]
    assert "identity differs" in read_with(wire, artifacts_from=(wire, owner), identity_owner="nirs4all-methods")["error"]
    assert "fingerprint differs" in read_with(wire, artifacts_from=(wire, owner), fingerprint_ok=False)["error"]
