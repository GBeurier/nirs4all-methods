from benchmarks.cross_binding.rerun_prediction_fixtures import summarize


def test_timing_ratio_uses_matching_means():
    def case(name, binding, reference, status):
        return {
            "id": name,
            "runs": [{"runtime": {"elapsed_ms": elapsed}} for elapsed in (binding, reference)],
            "comparisons": [{"status": status, "value": 0.0, "max_absolute_difference": 0.0}],
        }

    result = summarize([
        case("small", 1.0, 10.0, "pass"),
        case("large", 99.0, 100.0, "pass"),
        case("divergent", 1.0, 1000.0, "fail"),
    ])

    assert result["paired_cases"] == ["small", "large"]
    assert result["mean_binding_ms"] == 50.0
    assert result["mean_reference_ms"] == 55.0
    assert result["reference_over_binding"] == 1.1
