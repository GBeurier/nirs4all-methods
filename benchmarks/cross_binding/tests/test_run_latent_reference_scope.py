"""The retest of the latent-model twin scopes reads sealed archives and decides nothing by observation."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.cross_binding.kernel_pls_controls import kernel_pls_predictions
from benchmarks.cross_binding.run_latent_reference_scope import (
    delta,
    load_case,
    measure_case,
    summarize,
    twin_cases,
)
from benchmarks.cross_binding.tests.test_latent_reference_scope import recipe, runtime

MIR, KERNEL = "models.multiblock.mir_pls", "models.pls.kernel"


def archive(path, method, x, y, evaluate, params, operator=None, versions=True):
    body = recipe(method)
    body["pipeline"][-1].update(params=params, **({"operator": operator} if operator else {}))
    with ZipFile(path, "w") as zipped:
        zipped.writestr("dataset.json", json.dumps({
            "fit": {"x": x.tolist(), "y": y.ravel().tolist()}, "evaluate": {"x": evaluate.tolist()}}))
        zipped.writestr("recipe.json", json.dumps(body))
        zipped.writestr("run.json", json.dumps({"runtime": runtime(method) if versions else {}}))


def data(rows=30, features=8):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(rows + 10, features))
    y = x[:, :2] @ np.array([1.0, -2.0]) + 0.05 * rng.normal(size=rows + 10)
    return x[:rows], y[:rows].reshape(-1, 1), x[rows:]


def preview(tmp_path, method, params, **options):
    x, y, evaluate = data()
    archive(tmp_path / "twin.n4a", method, x, y, evaluate, params, **options)
    cases = [{"id": "scenario-matched-routes", "reference": "twin.n4a"}, {"id": "scenario", "reference": "twin.n4a"}]
    (tmp_path / "index.json").write_text(json.dumps({method: {"cases": cases, "scenarios": []}}))
    return x, y, evaluate


def test_delta_is_the_scope_metric_and_refuses_other_shapes():
    reference = np.array([[1.0], [2.0], [3.0]])
    measured = delta(reference + 1e-3, reference)
    assert measured["max_abs"] == pytest.approx(1e-3)
    assert measured["rmse_rel"] == pytest.approx(1e-3 / np.sqrt(14.0 / 3.0))
    with pytest.raises(ValueError, match="shapes differ"):
        delta(reference, reference.T)


def test_only_the_twin_whose_archive_proves_the_declared_program_is_measured(tmp_path):
    preview(tmp_path, MIR, {"n_components": 1})
    (identifier, path, scope), = twin_cases(tmp_path, MIR)
    assert identifier == "scenario-matched-routes" and scope.adapter == "r_reference.MIRPLS"
    loaded = load_case(path)
    assert loaded["params"] == {"n_components": 1} and loaded["x_fit"].shape == (30, 8)
    assert len(loaded["dataset_sha256"]) == len(loaded["archive_sha256"]) == 64
    unproven = tmp_path / "other"
    unproven.mkdir()
    preview(unproven, MIR, {"n_components": 1}, versions=False)
    assert list(twin_cases(unproven, MIR)) == []
    wrong = tmp_path / "wrong"
    wrong.mkdir()
    preview(wrong, MIR, {"n_components": 1}, operator="n4m_cpp.standalone_fit_predict")
    assert list(twin_cases(wrong, MIR)) == []


def runners(**overrides):
    values = {"cpp": lambda *a: np.zeros((10, 1)), "program": lambda *a: np.zeros((10, 1)),
              "primitive": lambda *a: np.ones((10, 1)), "bigplsr": lambda *a: np.ones((10, 1))}
    return SimpleNamespace(**{**values, **overrides})


def test_the_plain_primitive_is_reported_apart_from_the_r_program_for_mir_pls(tmp_path):
    preview(tmp_path, MIR, {"n_components": 1})
    (_, path, _), = twin_cases(tmp_path, MIR)
    case = load_case(path)
    truth = np.linspace(1, 2, 10).reshape(-1, 1)
    measured = measure_case(MIR, case, runners(cpp=lambda *a: truth, program=lambda *a: truth, primitive=lambda *a: truth * 1.2))
    assert measured["cpp_vs_r_program"]["pass"] and measured["cpp_vs_r_program"]["max_abs"] == 0
    assert measured["cpp_vs_plain_simpls_fit"]["rmse_rel"] == pytest.approx(0.2 / 1.2)
    assert "cpp_vs_bigplsr_rkhs" not in measured


def test_a_disagreement_with_the_r_program_is_a_failed_check_not_a_relabelling(tmp_path):
    preview(tmp_path, MIR, {"n_components": 1})
    (_, path, _), = twin_cases(tmp_path, MIR)
    truth = np.linspace(1, 2, 10).reshape(-1, 1)
    measured = measure_case(MIR, load_case(path), runners(cpp=lambda *a: truth, program=lambda *a: truth + 1e-3))
    assert measured["cpp_vs_r_program"]["pass"] is False
    assert summarize(MIR, {"c": measured})["cpp_agrees_with_the_r_program_on_every_case"] is False


def test_kernel_scope_separates_the_gram_design_estimator_from_rosipal_trejo(tmp_path):
    params = {"n_components": 2, "kernel": "polynomial", "gamma": 0.03, "coef0": 1.0, "degree": 2}
    x, y, evaluate = preview(tmp_path, KERNEL, params)
    (_, path, _), = twin_cases(tmp_path, KERNEL)
    trejo, design = kernel_pls_predictions("polynomial", 0.03, 1.0, 2, 2, x, y, evaluate)
    # Methods and the kernlab + pls program compute the Gram design; the independent R implementation computes Rosipal and Trejo.
    measured = measure_case(KERNEL, load_case(path), runners(
        cpp=lambda *a: design, program=lambda *a: design, bigplsr=lambda *a: trejo))
    assert measured["cpp_vs_r_program"]["pass"]
    assert measured["cpp_vs_numpy_gram_design_pls"]["max_abs"] == 0
    assert measured["cpp_vs_numpy_rosipal_trejo"]["rmse_rel"] > 1e-3
    assert measured["cpp_vs_bigplsr_rkhs"]["rmse_rel"] == pytest.approx(measured["cpp_vs_numpy_rosipal_trejo"]["rmse_rel"])
    assert measured["numpy_rosipal_trejo_vs_bigplsr_rkhs"]["max_abs"] == 0


def test_the_sigmoid_kernel_is_not_sent_to_the_package_that_rejects_it(tmp_path):
    params = {"n_components": 1, "kernel": "sigmoid", "gamma": 0.03, "coef0": 0.1, "degree": 2}
    preview(tmp_path, KERNEL, params)
    (_, path, _), = twin_cases(tmp_path, KERNEL)

    def refuse(*_):
        raise AssertionError("bigPLSR must not run for the sigmoid kernel")

    measured = measure_case(KERNEL, load_case(path), runners(bigplsr=refuse))
    assert "rejects the sigmoid kernel" in measured["bigplsr_rkhs"] and "cpp_vs_bigplsr_rkhs" not in measured


def test_the_summary_promotes_no_candidate():
    for method in (MIR, KERNEL, "models.sparse.fused_sparse_pls"):
        summary = summarize(method, {})
        assert summary["canonical_reference"] == "portable n4m C++" and summary["qualified_replacements"] == []
        assert summary["candidates"]
