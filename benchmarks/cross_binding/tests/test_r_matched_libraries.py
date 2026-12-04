"""Check which canonical references have an exact R ``pls`` pipeline and how its row reads."""

import pytest

from benchmarks.cross_binding.run_r_matched_libraries import r_learner
from benchmarks.cross_binding.stage_spectral_sdk_preview import _library_row


def reference(operator, params):
    return {"language": "Python", "engine": "legacy", "pipeline": [
        {"id": "folds", "operator": "sklearn.model_selection.KFold", "params": {"n_splits": 2}},
        {"id": "learner", "operator": operator, "params": params},
    ]}


PLS = "sklearn.cross_decomposition.PLSRegression"
PCR = "sklearn.pipeline.Pipeline"
PCR_PARAMS = {"pca": {"n_components": 2, "svd_solver": "full"}, "linear_regression": {"fit_intercept": True}}
FINAL_WINDOW = "sklearn_reference.FinalWindowPLS"


def test_exact_counterparts_keep_component_count_and_scaling():
    assert r_learner("models.pls.pls_regression", reference(PLS, {"n_components": 3, "scale": False}), 1) == (
        "pls::plsr", {"ncomp": 3, "center": True, "scale": False, "validation": "none", "method": "simpls"})
    assert r_learner("models.pls.pls_fit_simple", reference(PLS, {"n_components": 2, "scale": True}), 1)[1]["scale"]
    assert r_learner("models.pls.pcr", reference(PCR, PCR_PARAMS), 2) == (
        "pls::pcr", {"ncomp": 2, "center": True, "scale": False, "validation": "none", "method": "svdpc"})
    assert r_learner("models.specialized.recursive", reference(FINAL_WINDOW, {"n_components": 2, "window_size": 16}), 1) == (
        "pls::plsr", {"ncomp": 2, "center": True, "scale": True, "validation": "none",
                     "method": "simpls", "window_size": 16})


@pytest.mark.parametrize("method, recipe, responses", [
    ("models.pls.pls_regression", reference(PLS, {"n_components": 3, "scale": False}), 2),
    ("models.pls.pls_regression", reference(PLS, {"n_components": 3, "scale": False, "tol": 1e-9}), 1),
    ("models.pls.pcr", reference(PCR, {**PCR_PARAMS, "pca": {"n_components": 2, "svd_solver": "randomized"}}), 2),
    ("models.pls.pcr", reference(PCR, {**PCR_PARAMS, "linear_regression": {"fit_intercept": False}}), 1),
    ("models.regularized.ridge", reference("sklearn.linear_model.Ridge", {"alpha": 1.0}), 1),
    ("models.specialized.recursive", reference(FINAL_WINDOW, {"n_components": 3, "window_size": 3}), 1),
    ("models.specialized.recursive", reference(FINAL_WINDOW, {"n_components": 2, "window_size": 16}), 2),
])
def test_settings_without_an_exact_counterpart_are_refused(method, recipe, responses):
    with pytest.raises(ValueError):
        r_learner(method, recipe, responses)


def test_library_row_states_the_external_warning_without_a_pass_bound():
    record = {"run": {"runtime": {"library": "pls", "library_version": "2.8.5", "sdk_version": "0.8.0",
                                  "language_version": "4.3.3", "response_pipelines": 2}},
              "recipe": {"language": "R", "pipeline": [{"id": "input"}, {
                  "id": "learner", "call": "pls::pcr", "params": {"method": "svdpc"}}]}}
    comparison = {"metric": "rmse_rel", "value": 1e-15, "tolerance": 1e-8, "status": "pass"}
    row = _library_row(record, comparison)
    assert (row["referenceCheck"], row["externalWarning"], row["referenceDelta"]["tolerance"]) == ("pass", False, 1e-8)
    assert "one SDK pipeline per response (2)" in row["note"]
    warned = _library_row(record, {**comparison, "external_warning": "Different deflation."})
    assert (warned["referenceCheck"], warned["note"], "tolerance" in warned["referenceDelta"]) == (
        "informational", "Different deflation.", False)
