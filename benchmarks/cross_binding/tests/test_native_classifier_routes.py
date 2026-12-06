# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The standalone C++ classifier route: native class order, shapes, projection and port controls."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.cross_binding import cpp_pipeline_reference_evidence as cpp_evidence
from benchmarks.cross_binding import run_classification_qualification as qualification
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    external_comparisons,
    native_comparison,
)
from benchmarks.cross_binding.matched_classification_evidence import (
    PORT_CONTROLS,
    expose_port_control,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_CLASSIFICATION_OPERATOR,
    CPP_METHOD_BASIS,
    CPP_REFERENCE_BASIS,
    classification_delta,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
)

METHOD = "models.classification.pls_lda"
X = np.arange(12.0).reshape(6, 2)
LABELS = np.array([0, 1, 2, 0, 1, 2])


def _runner(monkeypatch, respond):
    requests = []

    def run(runner, request):
        requests.append(request)
        return respond(request)

    monkeypatch.setattr(qualification, "run_role_request", run)
    return requests


def _response(request, *, classes=(0, 1, 2), labels=None, shape=None):
    outputs = {"classes": list(classes)}
    if "eval" in request:
        rows = request["eval"]["X"]["rows"]
        outputs["predict_labels"] = list(labels) if labels is not None else [0] * rows
        width_rows, width = shape or (rows, len(classes))
        outputs["decision_function"] = {"rows": width_rows, "cols": width, "data": [0.5] * (width_rows * width)}
    return outputs


def test_one_native_fit_answers_labels_and_fields_in_the_fitted_class_order(monkeypatch):
    requests = _runner(monkeypatch, _response)
    model = qualification.CppRoleClassifier(METHOD, {"n_components": 1}, {}, ("decision_function",)).fit(X, LABELS)
    assert model.classes_.tolist() == [0, 1, 2]
    assert model.predict(X[:4]).tolist() == [0, 0, 0, 0]
    assert model.decision_function(X[:4]).shape == (4, 3)
    # One request reads the class order at fit, one fitted state answers every role of a query.
    assert [request["roles"] for request in requests] == [
        ["classes"], ["classes", "predict_labels", "decision_function"]]
    assert requests[1]["inputs"]["labels"] == LABELS.tolist() and requests[1]["eval"]["X"]["rows"] == 4


@pytest.mark.parametrize("response, message", [
    (lambda request: _response(request, classes=(0, 2, 1) if "eval" in request else (0, 1, 2)), "class order"),
    (lambda request: _response(request, labels=[0, 1]), "labels"),
    (lambda request: _response(request, labels=[0, 1, 2, 7]), "labels"),
    (lambda request: _response(request, shape=(4, 2)), "one row per sample and class"),
])
def test_native_order_scope_and_shape_are_refused(monkeypatch, response, message):
    _runner(monkeypatch, response)
    model = qualification.CppRoleClassifier(METHOD, {}, {}, ("decision_function",)).fit(X, LABELS)
    with pytest.raises(ValueError, match=message):
        model.predict(X[:4])


def _blocks(labels, scores):
    ids, classes = ["a", "b"], ["cedar", "fir", "spruce"]
    blocks = [{"name": "prediction_labels", "sample_ids": ids, "classes": classes, "values": labels}]
    if scores is not None:
        blocks.append({"name": "decision_scores", "sample_ids": ids, "classes": classes, "values": scores})
    return {"outputs": blocks}


def test_classification_pipeline_checks_compare_fields_by_name():
    case = {"kind": "classification", "classOutputs": [{"field": "prediction_labels"},
                                                       {"field": "decision_scores", "atol": 1e-8}]}
    binding = _blocks(["fir", "cedar"], [[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])
    shifted = _blocks(["fir", "cedar"], [[0.1, 0.8 + 1e-9, 0.1], [0.7, 0.2, 0.1]])
    check, metric, value = native_comparison(case, binding, binding)
    assert (check["status"], metric, value) == ("pass", "Different predicted class labels", 0)
    assert native_comparison(case, binding, shifted)[0]["status"] == "fail"
    archive = {"run": {"role": "reference", "mode": "in-n4a", "method": METHOD, "scenario": "s"},
               "datasetSha256": "d", "recipe": {"pipeline": [{"id": "folds"}, {"id": "test"}]}}
    primary = {**archive, "run": {**archive["run"], "role": "binding"}, "result": binding}
    measured = external_comparisons(case, primary, {"result": shifted},
                                    {**archive, "result": _blocks(["fir", "cedar"], [[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])})
    assert measured["referenceComparison"]["status"] == "pass"
    assert measured["referenceComparison"]["tolerance"] == 1e-8
    delta = classification_delta(measured["referenceComparison"], "decision_scores")
    assert delta["metric"] == "Max absolute decision-score difference"
    assert delta["value"] == pytest.approx(1e-9)
    assert classification_delta(measured["referenceComparison"], "prediction_labels")["value"] == 0
    assert measured["bindingComparison"]["status"] == "fail"


def test_classification_resolves_a_separately_sealed_reference_by_its_declared_scenario():
    case = {"id": "test-matched-routes", "kind": "classification", "referenceScenario": "test-reference",
            "classOutputs": [{"field": "prediction_labels"}]}
    primary = {"run": {"role": "binding", "mode": "in-n4a", "method": METHOD, "scenario": case["id"]},
               "datasetSha256": "d", "recipe": {"pipeline": [{"id": "test"}]}, "result": _blocks(["fir", "cedar"], None)}
    reference = {**primary, "run": {**primary["run"], "role": "reference", "scenario": "test-reference"}}
    assert external_comparisons(case, primary, primary, reference)["referenceComparison"]["status"] == "pass"
    reference["run"]["scenario"] = "elsewhere-reference"
    with pytest.raises(ValueError, match="different operation, method or input"):
        external_comparisons(case, primary, primary, reference)


def test_classification_projection_keeps_the_old_scenario_with_its_archive(monkeypatch):
    labels = _blocks(["fir", "cedar"], None)
    primary = {"result": labels}
    cpp = {"result": labels, "run": {"runtime": {}}}
    case = {
        "id": "held-out",
        "kind": "classification",
        "reference": "held-out-reference/python.n4a",
        "referenceScenario": "held-out-reference",
        "comparison": {"value": 0.0, "status": "pass"},
    }
    comparison, _, _ = native_comparison(case, labels, labels)
    case["cppReference"] = {"archive": "held-out/cpp.n4a", "comparison": comparison}
    old_measurement = {"name": "Python control"}
    scenario = {"native": {}, "reference": old_measurement, "variants": [], "libraries": []}
    monkeypatch.setattr(cpp_evidence, "_verify_cpp", lambda *args: {"name": "n4m", "language": "C++"})

    cpp_evidence._project(METHOD, case, scenario, primary, cpp, "revision")

    assert case["reference"] == "held-out/cpp.n4a"
    assert "referenceScenario" not in case
    assert case["scientificControl"] == {
        "archive": "held-out-reference/python.n4a",
        "referenceScenario": "held-out-reference",
        "comparison": {"value": 0.0, "status": "pass"},
        "measurement": old_measurement,
    }


@pytest.mark.parametrize("role, basis, recognized", [
    ("methods", CPP_METHOD_BASIS, is_cpp_pipeline_method),
    ("reference", CPP_REFERENCE_BASIS, is_cpp_pipeline_reference),
])
def test_cpp_classifier_pipeline_runs_are_recognized(role, basis, recognized):
    recipe = {"pipeline": [{"id": "folds"}, {"id": "test", "operator": CPP_CLASSIFICATION_OPERATOR,
                                             "method": METHOD}]}
    run = {"method": METHOD, "mode": "in-n4a", "role": role,
           "runtime": {"evidence_basis": basis, "implementation_language": "C++",
                       "build_profile": "dev-release", "native_probe_sha256": "f" * 64}}
    assert recognized(recipe, run)
    assert not recognized({"pipeline": [recipe["pipeline"][0], {**recipe["pipeline"][1], "id": "learner"}]}, run)


def test_same_lineage_port_reference_is_never_canonical():
    (method, operator), = PORT_CONTROLS.items()
    recipe = {"pipeline": [{"id": "folds"}, {"id": "test", "operand": "reference", "operator": operator}]}
    row = expose_port_control({"name": "NumPy", "note": "nirs4all 1.4.15"}, method, recipe)
    assert row["canonicalEligible"] is False and "not R spls" in row["note"]
    assert expose_port_control({"name": "R"}, METHOD, recipe) == {"name": "R"}
    binding = {"pipeline": [{"id": "test", "operand": "binding", "operator": operator}]}
    assert "canonicalEligible" not in expose_port_control({"name": "n4m"}, method, binding)
