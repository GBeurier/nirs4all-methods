import pytest

from benchmarks.cross_binding.qualification_validation import budget, qualified_edge


def test_peak_error_can_fail_when_prediction_rms_passes():
    actual, reference = [0.0] * 100, [0.0] * 100
    actual[0] = 2e-12
    score = budget(actual, reference, prediction=True)
    assert score["rms_ratio"] == pytest.approx(0.2)
    assert score["score"] == pytest.approx(2)
    assert not score["within_budget"]


def test_binary32_storage_and_bitwise_checks_have_distinct_requirements():
    assert budget([1.0], [1 + 1e-8], single_precision=True)["within_budget"]
    assert not budget([1.0], [1 + 1e-8])["within_budget"]
    assert not budget([-0.0], [0.0], exact=True)["within_budget"]
    assert not budget([1], [2])["within_budget"]


def test_augmented_rows_are_paired_on_lineage_and_threshold_is_checked():
    common = {"origin_ids": ["original"], "dtype": "float64", "values": [[0.5]]}
    left = {"role": "native", "output": {**common, "sample_ids": ["native-id"]}}
    right = {"role": "reference", "output": {**common, "sample_ids": ["reference-id"]}}
    edge = {"metric": "Maximum absolute error", "status": "pass"}
    assert qualified_edge(edge, left, right)["status"] == "pass"
    right["output"]["origin_ids"] = ["different"]
    scored = qualified_edge(edge, left, right)
    assert scored["status"] == "fail"
    assert scored["validation"]["rule"] == "output-contract"
