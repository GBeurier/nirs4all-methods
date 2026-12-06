# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reference chain adoption: what is accepted as the reference of a case and how its rows are written."""

import copy
import sys
from pathlib import Path

import pytest

from benchmarks.cross_binding import adopt_reference_chain as adopt
from benchmarks.cross_binding.classification_third_party import (
    LOGISTIC,
    PROBABILITIES,
    declared_tolerance,
    inverse_link_probabilities,
    match_output_fields,
    outputs_sha256,
)
from benchmarks.cross_binding.run_classification_reference_chain import (
    PROFILE,
    RUN_ID,
)
from benchmarks.cross_binding.run_classification_third_party import case_operands

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "docs" / "_extras"))
import comparison_reference

IDS = ["a", "b"]
CLASSES = ["cedar", "fir", "spruce"]


def _outputs(shift: float = 0.0) -> list[dict]:
    return [
        {"name": "prediction_labels", "sample_ids": IDS, "classes": CLASSES, "values": ["fir", "cedar"]},
        {"name": "decision_scores", "sample_ids": IDS, "classes": CLASSES,
         "values": [[0.0, 1.0 + shift, 0.5], [0.0, -1.0, 2.0]]},
    ]


def _recipe(operand: str, operator: str) -> dict:
    return {"language": "python", "profile": "python-sdk-classification-v1", "engine": "dag-ml",
            "pipeline": [{"id": "folds", "kind": "splitter"},
                         {"id": "test", "kind": "classifier", "method": LOGISTIC, "operator": operator,
                          "params": {"n_components": 2}, "operand": operand, "observation": "decision_scores"}]}


def _record(role: str, outputs: list[dict], operator: str, runtime: dict | None = None, scenario: str = "s") -> dict:
    return {"run": {"role": role, "mode": "in-n4a", "method": LOGISTIC, "scenario": scenario,
                    "runtime": runtime or {}},
            "recipe": _recipe("binding" if role == "binding" else "third_party", operator),
            "result": {"outputs": outputs}, "datasetSha256": "d" * 64, "sha256": role[0] * 64}


def _chain(**changes) -> dict:
    runtime = {"reference_versions": {"R": "4.3.3", "pls": "2.8-5", "mgcv": "1.9-3"},
               "direct_outputs_sha256": outputs_sha256(_outputs()), "sdk_version": "1.4.15",
               "third_party_observation": {"kkt_residual": 1e-13}}
    record = _record("reference", _outputs(), PROFILE.call, runtime)
    record["run"].update(changes.pop("run", {}))
    record["run"]["runtime"].update(changes.pop("runtime", {}))
    record.update(changes)
    return record


CASE = {"id": "s", "classOutputs": [{"field": "prediction_labels", "different_labels": 0, "passed": True},
                                    {"field": "decision_scores", "atol": 1e-8, "passed": True}]}


def _verify(chain: dict, cpp_shift: float = 0.0) -> dict:
    primary = _record("binding", _outputs(), "n4m.roles.PLSLogistic")
    previous = _record("reference", _outputs(1e-12), "SIMPLS + scipy.optimize.root")
    cpp = _record("methods", _outputs(cpp_shift), "n4m_cpp.standalone_fit_classify")
    return adopt.verify_chain("m/s", CASE, primary, chain, previous, cpp)


def test_declared_tolerance_is_the_field_atol_and_labels_stay_exact():
    assert declared_tolerance(CASE) == 1e-8
    assert declared_tolerance({"classOutputs": [{"field": "prediction_labels", "different_labels": 0}]}) == 0.0


def test_third_party_case_uses_the_adopted_reference_and_native_cpp_archive(tmp_path):
    relative = f"{LOGISTIC}/s"
    case = {
        **CASE,
        "native": f"{relative}/python-binding.n4a",
        "reference": f"{relative}/r-reference.n4a",
        "cppNative": {"archive": f"{relative}/native-cpp/cpp-sdk-method.n4a"},
    }
    assert case_operands(tmp_path, LOGISTIC, case) == (
        tmp_path / case["native"], tmp_path / case["reference"], tmp_path / case["cppNative"]["archive"], 1e-8,
    )


def test_reference_campaign_discovers_cpp_for_original_and_matched_cases(tmp_path):
    original = {"id": "s", "cppReference": {"archive": f"{LOGISTIC}/s/native-cpp/cpp-sdk-reference.n4a"}}
    matched = {"id": "s-matched-routes"}
    assert adopt.cpp_archive(tmp_path, LOGISTIC, original) == tmp_path / original["cppReference"]["archive"]
    assert adopt.cpp_archive(tmp_path, LOGISTIC, matched) == (
        tmp_path / LOGISTIC / "s-matched-routes" / "native-cpp" / "cpp-sdk-reference.n4a")
    original["cppReference"]["archive"] = f"{LOGISTIC}/other/another.n4a"
    with pytest.raises(ValueError, match=r"invalid C\+\+ operand path"):
        adopt.cpp_archive(tmp_path, LOGISTIC, original)


def test_a_verified_chain_passes_its_three_checks():
    assert {name: check["status"] for name, check in _verify(_chain()).items()} == {
        "pipeline": "pass", "previous": "pass", "cpp": "pass"}


@pytest.mark.parametrize("changes, message", [
    ({"run": {"role": "third_party"}}, "not the reference run"),
    ({"run": {"scenario": "other"}}, "not the reference run"),
    ({"datasetSha256": "e" * 64}, "not the reference run"),
    ({"runtime": {"reference_versions": {"R": "4.3.3", "pls": "2.8-5"}}}, "does not record its R, pls and mgcv"),
    ({"runtime": {"direct_outputs_sha256": "0" * 64}}, "direct run of the chain differs"),
    ({"runtime": {"third_party_observation": {"kkt_residual": 1e-6}}}, "score equations"),
])
def test_a_chain_that_is_not_the_verified_reference_run_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        _verify(_chain(**changes))


def test_a_chain_beyond_the_declared_tolerance_of_the_c_plus_plus_run_is_refused_not_adopted():
    with pytest.raises(ValueError, match=r"differs from \['cpp'\] beyond the declared tolerance"):
        _verify(_chain(), cpp_shift=1e-6)


def _with_probabilities(outputs: list[dict]) -> list[dict]:
    return [*outputs, inverse_link_probabilities(outputs[1])]


def test_inverse_link_probabilities_normalize_and_are_the_softmax_of_the_scores():
    block = inverse_link_probabilities(_outputs()[1])
    assert block["name"] == PROBABILITIES and block["classes"] == CLASSES and block["sample_ids"] == IDS
    assert all(abs(sum(row) - 1.0) < 1e-15 for row in block["values"])
    assert block["values"][1][0] == pytest.approx(1.0 / (1.0 + 2.718281828459045 ** -1 + 2.718281828459045 ** 2))


def test_the_chain_exposes_the_fields_of_the_archive_it_is_compared_with():
    own = _outputs()
    assert match_output_fields(own, ["prediction_labels", "decision_scores"]) is own
    assert match_output_fields(own, ["prediction_labels", "decision_scores", PROBABILITIES]) == _with_probabilities(own)
    for wanted in (["prediction_labels"], ["prediction_labels", PROBABILITIES], ["decision_scores", "prediction_labels"]):
        with pytest.raises(ValueError, match="the compared archive"):
            match_output_fields(own, wanted)


def test_a_matched_case_chain_with_derived_probabilities_is_verified_against_the_same_fields():
    own = _outputs()
    chain = _chain()
    chain["result"] = {"outputs": _with_probabilities(own)}
    chain["run"]["runtime"]["direct_outputs_sha256"] = outputs_sha256(own)
    primary = _record("binding", _with_probabilities(own), "n4m.roles.PLSLogistic")
    previous = _record("reference", _outputs(1e-12), "SIMPLS + scipy.optimize.root")  # staged: no probabilities
    cpp = _record("methods", _with_probabilities(own), "n4m_cpp.standalone_fit_classify")
    checks = adopt.verify_chain("m/s", CASE, primary, chain, previous, cpp)
    assert {name: check["status"] for name, check in checks.items()} == {"pipeline": "pass", "previous": "pass",
                                                                           "cpp": "pass"}
    assert [field["field"] for field in checks["pipeline"]["fields"]] == ["prediction_labels", "decision_scores",
                                                                          PROBABILITIES]
    # The previous reference is compared on the fields it archived.
    assert [field["field"] for field in checks["previous"]["fields"]] == ["prediction_labels", "decision_scores"]
    # The portable archive exposes probabilities but the chain archive does not: the pair would not open in the browser.
    with pytest.raises(ValueError, match="does not expose the fields of the portable archive"):
        adopt.verify_chain("m/s", CASE, primary, _chain(), previous, cpp)
    # A derived field that is not the inverse link of the scores is refused.
    forged = copy.deepcopy(chain)
    forged["result"]["outputs"][2]["values"][0] = [0.5, 0.25, 0.25]
    with pytest.raises(ValueError, match="not the inverse link of its scores"):
        adopt.verify_chain("m/s", CASE, primary, forged, previous, cpp)


def test_the_reference_row_is_a_valid_declared_composition_with_recorded_versions():
    chain = _chain()
    row = adopt.reference_row(chain)
    assert row["name"] == "R pls and mgcv" and row["language"] == "R" and row["version"] == "pls 2.8-5 / mgcv 1.9-3"
    assert [c["callable"] for c in row["composition"]["components"]] == ["pls::simpls.fit", "mgcv::gam"]
    assert "not a claim that R and any other implementation are interchangeable" in row["composition"]["scope"]
    # The owner accepts it as a named implementation only through its explicit composition.
    row = {**row, "symbol": PROFILE.call}
    assert comparison_reference._named_implementation(row)
    assert not comparison_reference._named_implementation({key: value for key, value in row.items()
                                                           if key != "composition"})
    broken = copy.deepcopy(row)
    broken["composition"]["components"][1]["version"] = ""
    assert not comparison_reference._named_implementation(broken)


def test_the_native_note_keeps_its_provenance_and_names_the_new_comparison():
    matched = ("nirs4all 1.4.15 (dag-ml engine) · Python 3.11.15 · Compared with the reference: 0 different labels, "
               "decision scores max |Δ| 1.31e-12 (tolerance 1e-08) · Binding fields: labels, decision scores")
    earlier = ("nirs4all 1.4.15 · Python 3.11.15 · Maximum absolute decision scores difference 1.31184e-12 "
               "(tolerance 1e-08)")
    assert adopt._native_note(matched, "NEW") == (
        "nirs4all 1.4.15 (dag-ml engine) · Python 3.11.15 · Compared with the reference: NEW · Binding fields: labels, "
        "decision scores")
    assert adopt._native_note(earlier, "NEW") == "nirs4all 1.4.15 · Python 3.11.15 · Compared with the reference: NEW"


def test_the_previous_reference_is_kept_as_a_measured_third_party_row():
    previous = {"run": {"runtime": {"reference_versions": {"scipy": "1.17.1"}, "sdk_version": "1.4.15"}},
                "recipe": {"pipeline": [{}, {"operator": "SIMPLS + scipy.optimize.root"}]}}
    check = {"status": "pass", "fields": [{"field": "prediction_labels", "different_labels": 0},
                                          {"field": "decision_scores", "maximum_absolute_difference": 2e-12}],
             "max_absolute_difference": 2e-12, "tolerance": 1e-8}
    row = adopt._scipy_row(previous, check)
    assert (row["name"], row["language"], row["version"], row["referenceCheck"]) == ("SciPy", "Python", "1.17.1", "pass")
    assert row["referenceDelta"] == {"metric": "Maximum per-class output difference vs the R pls and mgcv reference",
                                     "value": 2e-12, "tolerance": 1e-8}
    assert RUN_ID == "r-reference"
