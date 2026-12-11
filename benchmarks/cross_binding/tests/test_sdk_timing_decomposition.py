import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "docs" / "_extras"))

import anchored_campaign


def _decomposition(binding_operator=0.1, reference_operator=17.0):
    arms = {}
    for arm, operator in (("binding", binding_operator), ("reference", reference_operator)):
        arms[arm] = {
            "receipt_window_ms": 40.0 + operator,
            "operator_ms": operator,
            "operator_calls": {"fit": {"calls": 1}, "transform": {"calls": 1}},
            "output_sha256": f"{arm}-digest",
        }
    return {"method": "m", "fixture": "f", "samples": 5, "arms": arms}


def _case():
    runs = [
        {"id": "b", "mode": "sdk", "role": "binding", "language": "Python", "output_sha256": "binding-digest"},
        {"id": "r", "mode": "sdk", "role": "reference", "language": "Python", "output_sha256": "reference-digest", "entry_point": "nirs4all.run",
         "implementation": "ref"},
    ]
    return {"scenario": "f", "fixture_sha256": "sha", "runs": runs}


def _pair():
    return {"binding": "b", "reference": "r", "sdk": "Python", "samples": 3, "entry_point": "nirs4all.run",
            "binding_ms": 39.4, "reference_ms": 57.9}


def test_operator_clocks_separate_the_shared_pipeline_work():
    split = anchored_campaign._operator_split(_decomposition())
    assert split["ratio"] == pytest.approx(170.0)
    assert split["shared_ms"] == pytest.approx(40.0)
    assert split["calls"]["reference"] == {"fit": 1, "transform": 1}


def test_reference_collection_is_reported_separately_from_shared_work():
    decomposition = _decomposition()
    reference = decomposition["arms"]["reference"]
    reference["receipt_window_ms"] += 25.0
    reference["forced_gc_ms"] = 25.0
    split = anchored_campaign._operator_split(decomposition)
    assert split["ratio"] == pytest.approx(170.0)
    assert split["shared_ms"] == pytest.approx(40.0)
    assert split["reference_forced_gc_ms"] == 25.0


def test_sdk_pairs_keep_the_end_to_end_ratio_and_attach_the_operator_scope():
    operators = {("m", "f", "sha", "b", "r"): _decomposition()}
    [pair] = anchored_campaign._sdk_timing_pairs(
        "m", [_case()], ("Python", "ref"), {("m", "f", "sha"): [_pair()]}, operators
    )
    assert pair["ratio"] == pytest.approx(57.9 / 39.4)
    assert pair["operator"]["ratio"] == pytest.approx(170.0)
    stats = anchored_campaign._stats([], "m", [pair["ratio"]], [pair["operator"]])
    assert stats["speed_display"] == "1.47×"
    assert stats["operator_speed_display"] == "170×"
    assert stats["operator_speed_ratio"] == pytest.approx(170.0)


@pytest.mark.parametrize("swapped", [False, True])
def test_decomposition_of_other_outputs_is_refused(swapped):
    decomposition = _decomposition()
    arms = decomposition["arms"]
    if swapped:
        arms["binding"]["output_sha256"] = "reference-digest"
        arms["reference"]["output_sha256"] = "binding-digest"
    else:
        arms["reference"]["output_sha256"] = "another-digest"
    with pytest.raises(ValueError, match="other outputs"):
        anchored_campaign._sdk_timing_pairs(
            "m", [_case()], ("Python", "ref"), {("m", "f", "sha"): [_pair()]},
            {("m", "f", "sha", "b", "r"): decomposition},
        )


def test_partial_decomposition_reports_operator_ratio_with_its_coverage():
    stats = anchored_campaign._stats([], "m", [1.4, 2.0], [anchored_campaign._operator_split(_decomposition())])
    assert stats["operator_speed_display"] == "170×"
    assert stats["operator_timed"] == 1
    assert stats["timed"] == 2
    assert stats["speed_display"] == "1.67×"


def test_pipeline_that_reads_expected_values_has_no_speed_ratio():
    case = _case()
    case["runs"][1]["timing_scope"] = "Pipeline reads precomputed signal type and confidence values"
    [pair] = anchored_campaign._sdk_timing_pairs(
        "m", [case], ("Python", "ref"), {("m", "f", "sha"): [_pair()]}
    )
    assert pair["reference_ms"] > 0
    assert pair["binding_ms"] > 0
    assert pair["ratio"] is None
