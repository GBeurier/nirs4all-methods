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


def test_relative_error_uses_reference_energy_and_discrete_mismatches():
    measured = budget([1.01, 2.02], [1.0, 2.0])
    scaled = budget([1.01e12, 2.02e12], [1e12, 2e12])
    assert measured["relative_error"] == pytest.approx(0.01)
    assert scaled["relative_error"] == pytest.approx(measured["relative_error"])
    assert budget([1, 2], [1, 3])["relative_error"] == 0.5
    assert "relative_error" not in budget([1e-14], [0.0])


def test_roundoff_scale_reference_keeps_budget_and_has_no_percentage():
    scaled = budget([1.66e-30], [1e-30])
    assert scaled["within_budget"]
    assert scaled["score"] == pytest.approx(6.6e-19, rel=1e-12, abs=0.0)
    assert "relative_error" not in scaled
    assert "relative_unavailable" in scaled
    failed = budget([1e-5], [1e-30])
    assert not failed["within_budget"]
    assert budget([1e-30], [1e-30])["relative_error"] == 0.0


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


def test_mixed_effects_reference_recomputes_field_specific_budgets():
    left = {"role": "native", "output": {"fields": {"variances": {"values": [0.500001]}}}}
    right = {"role": "reference", "output": {"fields": {"variances": {"values": [0.5]}}}}
    edge = {"metric": "variances · elementwise_allclose", "status": "pass"}
    scored = qualified_edge(edge, left, right, method="model_selection.mixed_effects")
    assert scored["status"] == "pass"
    assert scored["validation"]["atol"] == 1e-8
    assert scored["validation"]["rtol"] == 5e-5
    assert scored["validation"]["score"] == pytest.approx(1e-6 / (1e-8 + 2.5e-5))

    left["output"]["fields"]["variances"]["values"] = [0.5001]
    scored = qualified_edge(edge, left, right, method="model_selection.mixed_effects")
    assert scored["status"] == "fail"
    assert scored["validation"]["score"] > 1


def test_upstream_warning_is_rechecked_outside_the_reference_defect_list():
    left = {"role": "native", "output": {"values": [1.0], "dtype": "float64"}}
    right = {"role": "reference", "output": {"values": [1.1], "dtype": "float64"}}
    edge = {"metric": "Maximum absolute error", "status": "warning"}
    assert qualified_edge(edge, left, right, method="models.pls.opls")["status"] == "fail"
    assert qualified_edge(edge, left, right, method="models.pls.kernel")["status"] == "warning"
    kept = qualified_edge(edge, left, right, method="preprocessing.baselines.beads")
    assert kept["status"] == "warning"
    right["output"]["values"] = [1.0]
    assert qualified_edge(edge, left, right, method="models.pls.opls")["status"] == "pass"


def test_one_binary32_side_keeps_the_binary64_budget():
    left = {"role": "binding", "output": {"values": [1.0], "dtype": "float32"}}
    right = {"role": "native", "output": {"values": [1 + 1e-8], "dtype": "float64"}}
    edge = {"metric": "Maximum absolute error", "status": "pass"}
    assert qualified_edge(edge, left, right)["status"] == "fail"
    right["output"]["dtype"] = "float32"
    assert qualified_edge(edge, left, right)["status"] == "pass"


def test_missing_or_empty_outputs_fail():
    edge = {"metric": "Maximum absolute error", "status": "pass"}
    native = {"role": "native", "output": {"values": [1.0], "dtype": "float64"}}
    assert qualified_edge(edge, {"role": "binding", "output": None}, native)["status"] == "fail"
    empty = {"role": "binding", "output": {"values": [], "dtype": "float64"}}
    assert qualified_edge(edge, empty, {"role": "native", "output": {"values": [], "dtype": "float64"}})["status"] == "fail"
    nan = {"role": "native", "output": {"values": [float("nan")], "dtype": "float64"}}
    assert qualified_edge(edge, nan, nan)["status"] == "fail"
