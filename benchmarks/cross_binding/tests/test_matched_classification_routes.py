"""Keep the matched classifier routes bound to their archived cases and like-for-like fields."""

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.pipeline_qualification import classification_check
from benchmarks.cross_binding.run_classification_qualification import (
    CLASSES,
    CLASSIFIERS,
    case_inputs,
    case_recipe,
    default_engine,
    sdk_classify,
)
from benchmarks.cross_binding.run_matched_classification_routes import (
    case_id,
    exposed_fields,
    find_case,
    scenarios,
)

ARCHIVED_CASES = {
    "models.classification.pls_lda": ["multiclass_holdout_v1-1735", "multiclass_holdout_v1-1799"],
    "models.classification.pls_logistic": [
        "multiclass_holdout_v1-1735", "multiclass_holdout_v1-1799",
    ],
    "models.classification.pls_qda": ["multiclass_holdout_v1-1735", "multiclass_holdout_v1-1799"],
    "models.sparse.sparse_pls_da": [],
}


def test_cohort_contains_only_supported_archived_sdk_cases():
    assert {
        method: [case_id(case) for case in scenarios(method)] for method in CLASSIFIERS
    } == ARCHIVED_CASES


@pytest.mark.parametrize(
    ("method", "declared", "fields"),
    [
        ("models.classification.pls_lda", "decision_scores", ("decision_scores",)),
        ("models.classification.pls_logistic", "decision_scores",
         ("decision_scores", "prediction_probabilities")),
        ("models.classification.pls_qda", "prediction_probabilities",
         ("decision_scores", "prediction_probabilities")),
    ],
)
def test_binding_fields_come_from_the_native_manifest(method, declared, fields):
    case = next(iter(scenarios(method)))
    binding = case_recipe(method, case, "binding", default_engine(method))
    reference = case_recipe(method, case, "reference", default_engine(method))
    assert binding["pipeline"][0] == reference["pipeline"][0]
    assert binding["pipeline"][1]["observation"] == declared
    assert reference["pipeline"][1]["observation"] == declared
    assert binding["pipeline"][1]["operator"] == f"n4m.roles.{CLASSIFIERS[method].__name__}"
    assert exposed_fields(method) == fields


def test_sparse_pls_da_exposes_decision_scores_independently_of_the_archive():
    assert exposed_fields("models.sparse.sparse_pls_da") == ("decision_scores",)


def test_inputs_keep_class_codes_and_disjoint_identities():
    inputs = case_inputs(find_case("models.classification.pls_qda", "multiclass_holdout_v1-1799"))
    assert inputs["classes"] == CLASSES
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    assert set(fit["y"]) == {0, 1, 2}
    assert not set(fit["sample_ids"]) & set(evaluate["sample_ids"])


@pytest.mark.parametrize(
    ("operand", "fields"),
    [
        # A reference reports its declared field only.
        ("reference", ("decision_scores", "prediction_probabilities")),
        # Fields follow the fixed label, score, probability order.
        ("binding", ("prediction_probabilities", "decision_scores")),
        # The declared field cannot be dropped.
        ("binding", ("prediction_probabilities",)),
    ],
)
def test_sdk_refuses_unsupported_field_requests(operand, fields):
    method = "models.classification.pls_logistic"
    case = next(iter(scenarios(method)))
    recipe = case_recipe(method, case, operand, default_engine(method))
    with pytest.raises(ValueError, match="unsupported classification output fields"):
        sdk_classify("refusal", case_inputs(case), recipe, fields)


def block(name, values):
    return {"name": name, "sample_ids": ["a", "b"], "classes": ["x", "y"], "values": values}


def test_fields_are_compared_only_with_the_same_field():
    labels = block("prediction_labels", ["x", "y"])
    scores = block("decision_scores", [[3.0, -3.0], [-2.0, 2.0]])
    probabilities = block("prediction_probabilities", [[0.75, 0.25], [0.5, 0.5]])
    binding = {"outputs": [labels, scores, probabilities]}
    check = classification_check(
        binding, {"outputs": [labels, probabilities]}, 0.0, "binding", "reference"
    )
    assert [field["field"] for field in check["fields"]] == [
        "prediction_labels", "prediction_probabilities",
    ]
    assert check["status"] == "pass"
    # Scores are never matched against probabilities.
    with pytest.raises(ValueError, match="binding has no decision_scores output"):
        classification_check(
            {"outputs": [labels, probabilities]}, {"outputs": [labels, scores]},
            1.0, "binding", "reference",
        )


def test_labels_must_agree_exactly():
    swapped = {"outputs": [block("prediction_labels", ["y", "y"])]}
    check = classification_check(
        swapped, {"outputs": [block("prediction_labels", ["x", "y"])]}, 1.0, "a", "b"
    )
    assert check["status"] == "fail"
    assert check["fields"][0]["different_labels"] == 1
