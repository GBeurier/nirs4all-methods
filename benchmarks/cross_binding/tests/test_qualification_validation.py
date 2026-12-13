import pytest

from benchmarks.cross_binding.qualification_validation import budget, qualified_edge


def test_peak_error_decides_even_when_the_rms_error_is_small():
    actual, reference = [0.0] * 100, [0.0] * 100
    actual[0] = 2e-12
    score = budget(actual, reference)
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


def test_mixed_effects_uses_common_budget_and_requires_convergence_evidence():
    left = {"role": "native", "output": {"fields": {"variances": {"values": [0.5000001]}}}}
    right = {
        "role": "reference", "reference_role": "primary", "reference_id": "r-lme4-lmer",
        "output": {"fields": {"variances": {"values": [0.5]}}},
    }
    edge = {"metric": "variances · elementwise_allclose", "status": "pass"}
    def check():
        return qualified_edge(edge, left, right, method="model_selection.mixed_effects",
                              profile="mixed-crossed-ml")

    scored = check()
    assert scored["status"] == "fail"
    assert scored["validation"]["atol"] == 1e-12
    assert scored["validation"]["rtol"] == 1e-10
    for run in (left, right):
        run["output"]["convergence"] = {"variance_score": [1e-5, 0, 0], "log_likelihood": 0.1}
    scored = check()
    assert scored["status"] == "warning"
    assert not scored["validation"]["within_budget"]
    assert scored["validation"]["convergence"]["native"]["variance_score"] == [1e-5, 0, 0]
    left["output"]["convergence"]["variance_score"][0] = 3e-4
    assert check()["status"] == "fail"


@pytest.mark.parametrize("status", ["pass", "warning", "fail", "measured"])
@pytest.mark.parametrize(
    ("expected", "metadata"),
    [
        ([[1.0, 2.0]], {}),
        ([[1.0], [2.0]], {}),
        ([1.0, 2.0], {"sample_ids": ["new", "row"]}),
        ([1.0, float("nan")], {}),
        ([1.0, 2.0], {"shape": [1, 2]}),
    ],
)
def test_structural_errors_are_unconditional_failures(status, expected, metadata):
    left = {"role": "native", "output": {"values": [1.0, 2.0], "sample_ids": ["a", "b"], "shape": [2]}}
    right = {
        "role": "reference", "reference_role": "primary",
        "reference_id": "r-kernlab-kernelmatrix-and-pls-plsr-on-the-centered-gram-des",
        "output": {"values": expected, "sample_ids": ["a", "b"], **metadata},
    }
    scored = qualified_edge({"status": status}, left, right, method="models.pls.kernel",
                            profile="kernel_pls-wide-sigmoid-v1")
    assert scored["status"] == "fail"
    assert scored["validation"]["rule"] == "output-contract"


def test_retired_kernel_warning_cannot_qualify_the_old_reference():

    method = "models.pls.kernel"
    native = {"role": "native", "output": {"folds": [{"sample_ids": ["one"], "values": [1.0]}]}}
    reference = {
        "role": "reference", "reference_role": "primary",
        "reference_id": "r-kernlab-kernelmatrix-and-pls-plsr-on-the-centered-gram-des",
        "output": {"folds": [{"sample_ids": ["one"], "values": [1.0 + 1e-9]}]},
    }
    incoming = {"status": "warning", "metric": "Maximum fold relative RMSE", "delta": 1e-12}

    def check():
        return qualified_edge(incoming, native, reference, method=method, profile="kernel_pls-wide-sigmoid-v1")

    assert check()["status"] == "fail"
    reference["output"]["folds"][0]["values"] = [1.0 + 1.2e-9]
    assert check()["status"] == "fail"
    reference["output"]["folds"][0]["sample_ids"] = ["different"]
    assert check()["validation"]["rule"] == "output-contract"


def test_warning_requires_a_matching_scope_and_a_measured_delta_inside_the_bound(monkeypatch):
    from benchmarks.cross_binding import reference_model

    monkeypatch.setattr(reference_model, "declaration", lambda method: {
        "justified_warnings": [{
            "id": "test-reviewed-stop", "reference_id": "r-jico",
            "profiles": ["45x8-seed123-alpha0.9-k2"],
            "metrics": ["predictions"], "max_abs_diff": 3.25e-10,
        }],
    })
    left = {"role": "native", "output": {"values": [1.0, 1.0]}}
    right = {
        "role": "reference", "reference_role": "primary", "reference_id": "r-jico",
        "output": {"values": [1.0 + 3e-10, 1.0]},
    }
    edge = {"metric": "predictions", "status": "warning"}
    def check(profile):
        return qualified_edge(edge, left, right, method="models.regularized.continuum_regression",
                              profile=profile)

    case = "45x8-seed123-alpha0.9-k2"
    result = check(case)
    assert result["status"] == "warning"
    assert result["validation"]["justified_warning"]["id"] == "test-reviewed-stop"
    assert not result["validation"]["within_budget"]
    assert check("unreviewed-profile")["status"] == "fail"
    right["output"]["values"][0] = 1.0 + 3.5e-10
    assert check(case)["status"] == "fail"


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


def test_vca_warning_requires_convergence_for_each_band():
    fit = {"variance_score": [0.0, 0.0], "log_likelihood": -2.0}
    native = {
        "role": "native",
        "output": {"fields": {"between_variance": {"values": [1.0, 2.0]}},
                   "convergence": [fit.copy(), fit.copy()]},
    }
    reference = {
        "role": "reference", "reference_role": "primary", "reference_id": "r-vca-remlvca",
        "output": {"fields": {"between_variance": {"values": [1.00001, 2.0]}},
                   "convergence": [fit.copy(), fit.copy()]},
    }
    edge = {"status": "pass", "metric": "between_variance"}
    options = {"method": "diagnostics.variance_components", "profile": "balanced-6x4x3"}
    compared = qualified_edge(edge, native, reference, **options)
    assert compared["status"] == "warning"
    assert len(compared["validation"]["convergence"]) == 2
    reference["output"]["convergence"][1]["variance_score"] = [0.0002, 0.0]
    assert qualified_edge(edge, native, reference, **options)["status"] == "fail"
    reference["output"]["convergence"].pop()
    assert qualified_edge(edge, native, reference, **options)["status"] == "fail"


def test_verdict_engine_names_no_method():
    import inspect
    import re
    from pathlib import Path

    from benchmarks.cross_binding import qualification_validation, reference_model

    source = inspect.getsource(qualification_validation)
    methods = {path.stem for path in (Path(reference_model.PATH).parents[1] / "catalog/methods").glob("*.yaml")}
    named = {token for token in re.findall(r"[a-z_]+\.[a-z_.]+", source) if token in methods}
    assert not named, f"method-specific branches belong in parity/reference_model.json: {named}"


def _runs(native, reference, reference_id="ref"):
    return (
        {"role": "native", "output": {"values": native}},
        {
            "role": "reference", "reference_role": "primary", "reference_id": reference_id,
            "output": {"values": reference},
        },
    )


def test_declared_comparators_and_upstream_rescoring_come_from_the_declaration(monkeypatch):
    from benchmarks.cross_binding import reference_model

    declarations = {
        "typed": {"declared_comparators": [{"metric": "structural_rule", "relative": False}]},
        "rescored": {"rescore_upstream_failures": True},
    }
    monkeypatch.setattr(reference_model, "declaration", lambda method: declarations.get(method, {}))
    left, right = _runs([1.0, 2.0], [1.0, 2.0])
    edge = {"status": "fail", "metric": "Maximum absolute error · structural_rule"}
    # A typed comparator keeps the recorded failure even when the arrays agree.
    assert qualified_edge(edge, left, right, method="typed")["status"] == "fail"
    assert qualified_edge({**edge, "status": "pass"}, left, right, method="typed")["status"] == "pass"
    plain = {"status": "fail", "metric": "values"}
    assert qualified_edge(plain, left, right, method="other")["status"] == "fail"
    assert qualified_edge(plain, left, right, method="rescored")["status"] == "pass"
