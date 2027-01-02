# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
from __future__ import annotations

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.cross_binding.matched_route_evidence import recompute, selection_edge
from benchmarks.cross_binding.method_operations import OPERATIONS
from benchmarks.cross_binding.run_archived_selection_hosts import (
    bound_binding_library,
    native_fold_plan,
    native_manifest,
)
from benchmarks.cross_binding.selection_host_evidence import (
    COMPARISON_KIND,
    OCTAVE_FOLD_GAP,
    READERS,
    SELECTION_OBSERVER,
    SOURCE_ROUTE,
    digest,
    expected_inputs,
    host_comparison,
    host_run,
    host_steps,
    recipe_steps,
    selection_outputs,
    verify_selection_run,
)
from benchmarks.cross_binding.spectral_replay_evidence import WASM_TERMINAL

METHOD = "selection.cars"
PARAMS = {"n_components": 2, "n_iterations": 8, "min_features": 4, "cv": 3}
AXIS = [1000.0, 1010.0, 1020.0, 1030.0, 1040.0]


def dataset(folds=True):
    rng = np.random.default_rng(7)
    fit_x = rng.normal(size=(6, 5)).astype(np.float32).astype(np.float64)
    eval_x = rng.normal(size=(2, 5)).astype(np.float32).astype(np.float64)
    fit = {"sample_ids": [f"f{i}" for i in range(6)], "x": fit_x.tolist(), "y": [[float(i)] for i in range(6)],
           "axis": AXIS, "axis_unit": "cm-1"}
    if folds:
        fit["fold_ids"] = [0, 0, 1, 1, 2, 2]
    return {"fit": fit, "evaluate": {"sample_ids": ["e0", "e1"], "x": eval_x.tolist(), "axis": AXIS, "axis_unit": "cm-1"}}


def primary(data, columns):
    held_out = np.asarray(data["evaluate"]["x"], dtype=np.float32)[:, columns]
    output = {"name": "selected-spectra", "sample_ids": data["evaluate"]["sample_ids"], "values": held_out.tolist(),
              "dtype": "float32", "selected_columns": columns, "selected_axis": [AXIS[i] for i in columns],
              "selected_axis_unit": "cm-1"}
    raw = json.dumps(data).encode()
    return {"sha256": "a" * 64, "datasetSha256": sha256(raw).hexdigest(), "raw": raw,
            "run": {"method": METHOD, "scenario": "case", "mode": "in-n4a", "role": "binding",
                    "runtime": {"library_revision": "r" * 40, "native_library_sha256": "l" * 64}},
            "recipe": {"profile": "python-sdk-supervised-selection-v1",
                       "pipeline": [{"method": METHOD, "params": PARAMS},
                                    {"kind": "selection_observer", "operator": SELECTION_OBSERVER}]},
            "result": {"outputs": [output]}}


def observation(data, order):
    columns = sorted(order)
    held_out = np.asarray(data["evaluate"]["x"])[:, columns]
    expected = expected_inputs(data, "fold_ids" in data["fit"])
    prediction = [0.5, -0.25]
    return {"effective_input_raw_f64le_sha256": expected["sha256"], "effective_input_shapes": expected["shapes"],
            "fitted_state_replay_exact": True, "fitted_envelope_sha256": "e" * 64, "selection_order": order,
            "selector_state_sha256": "s" * 64, "sample_ids": data["evaluate"]["sample_ids"],
            "shape": list(held_out.shape), "values": [repr(float(v)) for v in held_out.reshape(-1)],
            "prediction": [repr(v) for v in prediction]}


def scope(data, columns):
    source = primary(data, columns)
    return {"method": METHOD, "id": "case", "dataset": data, "source": source, "fold_ids": "fold_ids" in data["fit"],
            "fold_policy": {"declared_by_method": True}, "reference": {"sha256": "c" * 64}}


ARGS = SimpleNamespace(revision="r" * 40, library_sha="l" * 64)


def test_native_fold_plan_matches_the_adapter_default():
    assert native_fold_plan(48, 3) == [0] * 16 + [1] * 16 + [2] * 16
    assert native_fold_plan(58, 3) == [0] * 19 + [1] * 19 + [2] * 20
    assert native_fold_plan(2, 5) == [0, 1]


def test_expected_inputs_add_the_fold_vector_only_when_it_is_passed():
    data = dataset()
    with_folds, without = expected_inputs(data, True), expected_inputs(data, False)
    assert set(with_folds["sha256"]) - set(without["sha256"]) == {"fold_ids"}
    assert with_folds["sha256"]["fold_ids"] == digest(np.asarray(data["fit"]["fold_ids"], dtype=float))
    assert with_folds["shapes"]["y_train"] == [6, 1]


def test_host_steps_are_the_archived_selector_then_the_fixed_terminal():
    assert host_steps(METHOD, PARAMS) == [{"class": f"n4m:{METHOD}", "params": PARAMS}, WASM_TERMINAL]
    octave = {"language": "Octave", "pipeline": [{"steps": [{"methodId": METHOD, "params": PARAMS},
                                                             {"methodId": "models.regularized.ridge",
                                                              "params": WASM_TERMINAL["params"]}]}]}
    assert recipe_steps(octave) == host_steps(METHOD, PARAMS)


def test_selection_outputs_label_the_axis_and_keep_native_order():
    data = dataset()
    selected, prediction = selection_outputs(data, observation(data, [3, 0, 2]))
    assert selected["selected_columns"] == [0, 2, 3] and selected["selection_order"] == [3, 0, 2]
    assert selected["selected_axis"] == [AXIS[0], AXIS[2], AXIS[3]] and selected["selection_mask"] == [1, 0, 1, 1, 0]
    assert prediction["name"] == "prediction" and prediction["values"] == [[0.5], [-0.25]]


def test_selection_outputs_refuse_a_projection_that_is_not_the_selected_held_out_columns():
    data = dataset()
    wrong = observation(data, [0, 2])
    wrong["values"][0] = repr(float(wrong["values"][0]) + 1e-9)
    with pytest.raises(ValueError, match="not the held-out values"):
        selection_outputs(data, wrong)
    repeated = observation(data, [0, 2])
    repeated["selection_order"] = [0, 0]
    with pytest.raises(ValueError, match="selected columns"):
        selection_outputs(data, repeated)


def test_host_run_refuses_inputs_that_differ_from_the_archived_dataset():
    data = dataset()
    row = scope(data, [0, 2])
    runtime = {"engine_note": "x"}
    recipe = {"language": "R", "pipeline": host_steps(METHOD, PARAMS)}
    run = host_run("r", row, observation(data, [0, 2]), runtime, recipe, ARGS)
    assert run["id"] == "r-sdk-selection-role-pipeline" and run["runtime"]["fold_ids_passed"] is True
    assert run["runtime"]["input_archive_sha256"] == row["source"]["sha256"]
    tampered = observation(data, [0, 2])
    tampered["effective_input_raw_f64le_sha256"] = {**tampered["effective_input_raw_f64le_sha256"], "x_train": "0" * 64}
    with pytest.raises(ValueError, match="inputs or restored state differ"):
        host_run("r", row, tampered, runtime, recipe, ARGS)


def test_exact_comparison_reports_every_different_column_and_projection():
    data = dataset()
    row = scope(data, [0, 2])
    run = host_run("wasm", row, observation(data, [2, 0]), {}, {"language": "JavaScript", "pipeline": host_steps(METHOD, PARAMS)}, ARGS)
    check = host_comparison("wasm", row, run)
    assert check["status"] == "pass" and check["metric"] == "selection_exact" and check["different_columns"] == []
    assert check["comparison_kind"] == COMPARISON_KIND and check["left_archive_sha256"] == row["source"]["sha256"]
    operands = {SOURCE_ROUTE: {"outputs": row["source"]["result"]["outputs"]}, run["id"]: {"outputs": run["outputs"]}}
    assert recompute(check, operands) == {key: value for key, value in check.items()
                                          if key not in {"left_archive_sha256", "left_role", "right_role"}}
    other = host_run("wasm", scope(data, [0, 3]), observation(data, [0, 3]), {}, {"language": "JavaScript", "pipeline": host_steps(METHOD, PARAMS)}, ARGS)
    different = selection_edge({SOURCE_ROUTE: {"outputs": row["source"]["result"]["outputs"]}, other["id"]: {"outputs": other["outputs"]}},
                               SOURCE_ROUTE, other["id"], COMPARISON_KIND)
    assert different["status"] == "fail" and different["different_columns"] == [2, 3]
    assert different["axis_equal"] is False


def sealed(data, order, **runtime):
    row = scope(data, [0, 2])
    run = host_run("r", row, observation(data, order), {"engine": "nirs4all-r-sdk"}, {
        "language": "R", "pipeline": host_steps(METHOD, PARAMS)}, ARGS)
    comparison = host_comparison("r", row, run)
    archived = {"datasetSha256": row["source"]["datasetSha256"], "run": {"role": "binding", "mode": "in-n4a",
                                                                         "runtime": {**run["runtime"], **runtime}},
                "recipe": run["recipe"], "result": {"outputs": run["outputs"]}}
    native = {key: value for key, value in row["source"].items() if key != "raw"}
    return native, row["source"]["raw"], archived, comparison


def test_a_sealed_host_run_is_rederived_from_the_archived_dataset_bytes():
    native, raw, archived, comparison = sealed(dataset(), [0, 2])
    verify_selection_run(METHOD, native, raw, archived, comparison)


@pytest.mark.parametrize("change", [
    {"fitted_state_replay_exact": False},
    {"library_revision": "x" * 40},
    {"input_archive_sha256": "b" * 64},
    {"selection_reader": "a Python subprocess calling R"},
    {"fold_ids_passed": False},
])
def test_a_host_run_with_other_identities_is_refused(change):
    native, raw, archived, comparison = sealed(dataset(), [0, 2], **change)
    with pytest.raises(ValueError, match="incompatible"):
        verify_selection_run(METHOD, native, raw, archived, comparison)


def test_a_sealed_selection_output_that_differs_from_its_dataset_is_refused():
    native, raw, archived, comparison = sealed(dataset(), [0, 2])
    archived["result"]["outputs"][0]["selected_axis"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="selection output differs"):
        verify_selection_run(METHOD, native, raw, archived, comparison)


def test_the_octave_gap_names_its_owner_contract():
    assert "fold_ids" in OCTAVE_FOLD_GAP and "sample_weight" in OCTAVE_FOLD_GAP
    assert set(READERS) == {"r", "wasm", "rust", "octave"} and "Python binding" in READERS["octave"]


def test_an_operation_of_one_method_id_is_verified_against_its_generic_role_not_the_card_id():
    """``selection.interval`` is one card with two operations; the archived selector step runs ``selection.interval_select``."""
    method = "selection.interval"
    params = {"n_components": 2, "interval_width": 4, "interval_step": 2}
    step = {**OPERATIONS[method]["interval_select"]["step"], "params": params}
    data = dataset()
    row = scope(data, [0, 2])
    row["method"], row["source"]["recipe"]["pipeline"][0] = method, step
    recipe = {"language": "R", "pipeline": host_steps("selection.interval_select", params)}
    run = host_run("r", row, observation(data, [0, 2]), {"engine": "nirs4all-r-sdk"}, recipe, ARGS)
    comparison = host_comparison("r", row, run)
    archived = {"datasetSha256": row["source"]["datasetSha256"], "run": {"role": "binding", "mode": "in-n4a", "runtime": run["runtime"]},
                "recipe": run["recipe"], "result": {"outputs": run["outputs"]}}
    native = {key: value for key, value in row["source"].items() if key != "raw"}
    verify_selection_run(method, native, row["source"]["raw"], archived, comparison)
    # The card id alone is not the tested operator: a host that ran the generator's role is refused.
    wrong = {**archived, "recipe": {**archived["recipe"], "pipeline": host_steps(method, params)}}
    with pytest.raises(ValueError, match="incompatible"):
        verify_selection_run(method, native, row["source"]["raw"], wrong, comparison)


LIBRARY = os.environ.get("N4M_LIB_PATH")


@pytest.mark.skipif(not LIBRARY or not Path(LIBRARY).is_file(), reason="needs the libn4m under test in N4M_LIB_PATH")
def test_the_role_manifest_and_the_binding_come_from_the_library_under_qualification():
    manifest = native_manifest(Path(LIBRARY))
    role = manifest["selection.interval_select"]
    assert role["roles"] == ["selector"] and role["inputs"]["y"] == "required" and role["inputs"]["fold_ids"] == "optional"
    assert {param["name"] for param in role["params"]} == {
        "n_components", "interval_width", "interval_step", "cv", "search", "preset",
        "component_selection", "max_steps", "full_path", "scoring", "combination_method", "scale_x",
    }
    assert manifest["selection.interval"]["roles"] == ["transformer"]
    from n4m.roles._base import manifest as binding_manifest

    assert binding_manifest()["methods"] == list(manifest.values())
    # In a fresh process: a run of the Core SDK in another test maps its own copy of the library.
    code = ("import sys; from pathlib import Path; from n4m.roles._base import manifest; "
            "from benchmarks.cross_binding.run_archived_selection_hosts import bound_binding_library; "
            "manifest(); bound_binding_library(Path(sys.argv[1]))")
    subprocess.run([sys.executable, "-c", code, LIBRARY], check=True, cwd=Path(__file__).parents[3])
    with pytest.raises(ValueError, match="Python binding mapped"):
        bound_binding_library(Path(LIBRARY).parent / "another" / "libn4m.so")
