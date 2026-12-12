"""A prediction library row is measured again against the C++ run that becomes the canonical reference."""

import pytest

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    _rebase_prediction_library,
)
from benchmarks.cross_binding.prediction_library_evidence import MBPLS_SYMBOL

WESTERHUIS = "models.multiblock.mb_pls"
STANDARDIZED = "models.multiblock.mb_pls_standardized_simpls"
CASE = {"id": "scope"}


def output(values):
    return {"name": "prediction", "sample_ids": ["a", "b"], "values": values}


def library(method, features, values, dataset="same"):
    params = {"n_components": 2, "n_blocks": 3, **({"standardized": True} if method == STANDARDIZED else {})}
    return {
        "run": {"method": method, "role": "third_party"},
        "datasetSha256": dataset,
        "dataset": {"fit": {"x": [[0.0] * features]}},
        "recipe": {"pipeline": [{"id": "folds"}, {"id": "learner", "operator": MBPLS_SYMBOL, "params": params}]},
        "result": {"outputs": [output(values)]},
    }


def r_library(method, values):
    """An R SDK library archive names its package call, not an operator."""
    record = library(method, 12, values)
    record["recipe"]["pipeline"][-1] = {"id": "learner", "call": "multiblock::mbpls", "params": {"ncomp": 2}}
    return record


def cpp(values, dataset="same"):
    return {"datasetSha256": dataset, "result": {"outputs": [output(values)]}}


def row(warned):
    return {"name": "mbpls", "externalWarning": warned, "note": "kept", "referenceCheck": "informational"}


def test_unequal_width_westerhuis_variant_keeps_its_warning_and_gets_the_delta_to_cpp():
    changed = row(True)
    _rebase_prediction_library(WESTERHUIS, CASE, changed, library(WESTERHUIS, 64, [[2.0], [4.0]]), cpp([[1.0], [4.0]]))
    assert changed["referenceCheck"] == "informational"
    assert changed["referenceDelta"]["metric"] == "Relative RMSE"
    assert changed["referenceDelta"]["value"] == pytest.approx((1 / 2) ** 0.5 / (17 / 2) ** 0.5)
    assert "tolerance" not in changed["referenceDelta"]
    assert (changed["note"], changed["externalWarning"]) == ("kept", True)


def test_an_exact_counterpart_passes_against_cpp_and_keeps_a_pass_bound():
    exact = row(False)
    _rebase_prediction_library(STANDARDIZED, CASE, exact, library(STANDARDIZED, 12, [[1.0], [4.0]]), cpp([[1.0], [4.0]]))
    assert exact["referenceCheck"] == "pass"
    assert exact["referenceDelta"]["value"] == 0 and "tolerance" in exact["referenceDelta"]


def test_unequal_block_widths_turn_the_standardized_profile_into_a_variant():
    unequal = row(True)
    _rebase_prediction_library(STANDARDIZED, CASE, unequal, library(STANDARDIZED, 64, [[1.1], [4.0]]), cpp([[1.0], [4.0]]))
    assert unequal["referenceCheck"] == "informational"


def test_a_row_without_the_required_warning_cannot_become_informational():
    with pytest.raises(ValueError, match="profile warns"):
        _rebase_prediction_library(WESTERHUIS, CASE, row(False), library(WESTERHUIS, 64, [[2.0], [4.0]]), cpp([[1.0], [4.0]]))


def test_the_archive_must_be_a_run_of_the_same_dataset_and_method():
    with pytest.raises(ValueError, match="not a run of the C\\+\\+ scope's dataset"):
        _rebase_prediction_library(WESTERHUIS, CASE, row(True), library(WESTERHUIS, 12, [[1.0], [4.0]], dataset="other"),
                                   cpp([[1.0], [4.0]]))
    with pytest.raises(ValueError, match="not a run of the C\\+\\+ scope's dataset"):
        _rebase_prediction_library(STANDARDIZED, CASE, row(False), library(WESTERHUIS, 12, [[1.0], [4.0]]), cpp([[1.0], [4.0]]))


def test_an_r_library_archive_is_measured_against_cpp_with_the_warning_its_row_carries():
    changed = row(False)
    _rebase_prediction_library(WESTERHUIS, CASE, changed, r_library(WESTERHUIS, [[2.0], [4.0]]), cpp([[1.0], [4.0]]))
    assert changed["referenceCheck"] == "fail"
    assert changed["referenceDelta"]["value"] == pytest.approx((1 / 2) ** 0.5 / (17 / 2) ** 0.5)
    assert "tolerance" in changed["referenceDelta"]
    exact = row(False)
    _rebase_prediction_library(STANDARDIZED, CASE, exact, r_library(STANDARDIZED, [[1.0], [4.0]]), cpp([[1.0], [4.0]]))
    assert exact["referenceCheck"] == "pass" and exact["referenceDelta"]["value"] == 0
