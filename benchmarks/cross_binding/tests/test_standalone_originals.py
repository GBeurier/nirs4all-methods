"""Comparison, invariant and verification rules of the standalone-originals receipts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from benchmarks.cross_binding import project_standalone_originals as projection
from benchmarks.cross_binding import run_standalone_originals as run


def test_float_comparison_separates_bitwise_identity_from_tolerance():
    values = np.array([[1.0, -2.5], [np.nan, 3.0]])
    same = run._float_compare(values, values.copy())
    assert same["status"] == "pass" and same["bitwise_identical"]
    near = run._float_compare(values + np.array([[1e-13, 0], [0, 0]]), values)
    assert near["status"] == "pass" and not near["bitwise_identical"]
    assert run._float_compare(values + 1e-9, values)["status"] == "fail"
    assert run._float_compare(np.nan_to_num(values), values)["status"] == "fail"
    assert run._float_compare(values[:1], values)["status"] == "fail"


def test_result_entries_must_match_by_name_and_kind():
    entry = {"x": {"kind": "int64_vector", "value": [1, 2]}}
    assert run.compare_entries(entry, json.loads(json.dumps(entry)))["status"] == "pass"
    assert run.compare_entries(entry, {"y": entry["x"]})["status"] == "fail"
    other = {"x": {"kind": "int_vector", "value": [1, 2]}}
    assert run.compare_entries(entry, other)["status"] == "fail"


def test_quantile_invariant_reproduces_the_c_test_expectations():
    # Literal expectations of cpp/tests/test_finite_column_quantiles.c.
    expected = np.array([1.3, 7, np.nan, 2.4, 2.5, 7, np.nan, 4, 3.7, 7, np.nan, 5.6,
                         1, 7, np.nan, 2, 4, 7, np.nan, 6, 2.5, 7, np.nan, 4]).reshape(6, 4)
    invariant = run.quantile_invariant(run.QUANTILE_CTEST_X, run.QUANTILE_CTEST_P)
    np.testing.assert_allclose(invariant["quantiles"], expected, rtol=0, atol=1e-15)
    assert invariant["finite_counts"] == [4, 1, 0, 2]


def test_captured_calls_replay_their_exact_operation():
    matrix = {"rows": 1, "cols": 2, "data": [1.0, 2.0]}
    events = [
        {"kind": "estimator_role", "method_id": "m", "op": "import", "n4me_hex": "00",
         "role": "transform", "eval": {"X": matrix}},
        {"kind": "estimator_fit", "method_id": "m", "params": {"a": 1}, "inputs": {"X": matrix}},
        {"kind": "normalize_loss", "method_id": "model_selection.normalize_loss",
         "values": [1.0], "baselines": [2.0]},
    ]
    requests = [request for request, _ in run.capture_requests(events)]
    assert requests[0]["op"] == "import" and requests[0]["roles"] == ["transform"]
    assert requests[1] == {"id": "capture/m/0001", "op": "fit", "method_id": "m",
                           "params": {"a": 1}, "inputs": {"X": matrix}, "roles": []}
    assert requests[2]["op"] == "normalize_loss" and requests[2]["baselines"] == [2.0]


def test_procedure_fixture_requests_use_selected_loss_vectors_and_case_labels():
    normalize = "model_selection.normalize_loss"
    association = "diagnostics.factor_association_exact"
    fixture = {
        "cases": [],
        "procedures": [
            {"method_id": normalize, "x": "x_losses", "y": "y_loss_baselines", "inputs": ["y"], "params": {}},
            {"method_id": association, "x": "x_train", "inputs": ["labels"], "labels": [1, 0], "params": {}},
        ],
        "x_losses": [[0.25], [0.5]],
        "y_loss_baselines": [1.0, 2.0],
        "x_train": [[0.0, 1.0], [1.0, 0.0]],
        "labels_train": [10, 20],
    }

    requests = [request for request, _ in run.fixture_requests(fixture, {normalize, association})]

    assert requests[0]["inputs"] == {
        "X": {"rows": 2, "cols": 1, "data": [0.25, 0.5]},
        "Y": {"rows": 2, "cols": 1, "data": [1.0, 2.0]},
    }
    assert requests[1]["inputs"] == {
        "X": {"rows": 2, "cols": 2, "data": [0.0, 1.0, 1.0, 0.0]},
        "labels": [1, 0],
    }


def _receipt(tmp_path):
    store = run.Store(tmp_path)
    native_out = store.outputs({"predict": {"rows": 2, "cols": 1, "data": [0.5, 1.5]}})
    binding_out = store.outputs({"predict": {"rows": 2, "cols": 1, "data": [0.5, 1.5]}})
    identity = {"library_revision": "r", "library_sha256": "l"}
    cell = {
        "method": "m", "case_id": "fixture/m/refit", "status": "pass", "expected_refusal": False,
        "inputs": {"inputs.X": store.array([[1.0], [2.0]])},
        "operands": {
            "native_c_abi": {"language": "C++", "kind": "standalone_c_abi", "executable_sha256": "e",
                             "runner_status": "ok", "output": native_out, **identity},
            "python_binding": {"output": binding_out},
        },
        "comparisons": [{"right": "python_binding"}],
    }
    receipt = {
        "schema": run.SCHEMA, "candidate": identity, "runner": {"executable_sha256": "e"},
        "tolerance": run.TOLERANCE, "summary": {}, "cells": [cell],
        "methods": {"m": {"status": "standalone_output_pass", "symbols": [], "cohorts": [],
                          "passing_output_cells": 1, "expected_refusal_cells": 0,
                          "all_bitwise_identical": True, "max_abs": 0.0, "owning_tests": []}},
    }
    (tmp_path / run.ARTIFACT).write_text(json.dumps(receipt))
    return native_out["predict"]


def test_projection_recomputes_comparisons_from_archived_arrays(tmp_path):
    native = _receipt(tmp_path)
    result = projection.project(tmp_path, "r", "l")
    assert result["verified"] and result["methods"]["m"]["standalone_cpp_output"]
    assert not projection.project(tmp_path, "other", None)["verified"]
    # Replacing a stored array breaks its digest.
    np.save(tmp_path / native["path"], np.array([[0.5], [9.0]]), allow_pickle=False)
    with pytest.raises(ValueError, match="digest"):
        projection.project(tmp_path, "r", "l")


def test_unobserved_estimator_reuses_observed_address(monkeypatch):
    import ctypes
    from types import SimpleNamespace
    from unittest.mock import Mock

    from benchmarks.cross_binding import standalone_originals_capture as capture

    monkeypatch.setattr(capture, "Manifest", lambda lib: SimpleNamespace(by_index={0: "other"}))
    monkeypatch.setattr(capture, "ESTIMATORS", {})
    lib = Mock()
    lib.n4m_estimator_create.return_value = lib.n4m_estimator_import_from_buffer.return_value = 0
    capture.install(lib, {"observed"})
    out = ctypes.byref(ctypes.c_void_p(1))
    lib.n4m_estimator_create(None, b"observed", None, out)
    assert capture.ESTIMATORS[1]["method_id"] == "observed"
    lib.n4m_estimator_create(None, b"other", None, out)
    assert not capture.ESTIMATORS
    lib.n4m_estimator_create(None, b"observed", None, out)
    lib.n4m_estimator_import_from_buffer(None, b"data", 4, out)
    assert not capture.ESTIMATORS


def test_procedure_fixture_restores_exact_missing_positions():
    case = {"outputs": {"icc": [[0.0], [0.0]]}, "nan_masks": {"icc": [[1], [0]]}}
    matrix = {"rows": 2, "cols": 1, "data": [np.nan, 0.0]}
    entry = {"kind": "double_matrix", "value": matrix}
    response = {"status": "ok", "outputs": {"result": {"icc": entry}}}
    binding, comparison = run.evaluate_fixture(case, "procedure", response)
    assert comparison["status"] == "pass" and np.isnan(binding["icc"][0][0])
    for matrix["data"] in ([0.0, 0.0], [0.0, np.nan]):
        assert run.evaluate_fixture(case, "procedure", response)[1]["status"] == "fail"
