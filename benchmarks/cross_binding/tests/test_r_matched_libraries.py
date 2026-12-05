"""Check which canonical references have an exact R ``pls`` pipeline and how its row reads."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding.run_r_matched_libraries import MIXOMICS, r_learner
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


def test_mixomics_counterpart_keeps_component_count_and_scaling_and_refuses_the_rest():
    pls = "models.pls.pls_regression"
    assert r_learner(pls, reference(PLS, {"n_components": 3, "scale": False}), 1, MIXOMICS) == (
        "mixOmics::pls", {"ncomp": 3, "scale": False, "mode": "regression"})
    assert r_learner(pls, reference(PLS, {"n_components": 2, "scale": True}), 1, MIXOMICS)[1]["scale"] is True
    for method, recipe, responses in (
        (pls, reference(PLS, {"n_components": 3, "scale": False}), 2),
        (pls, reference(PLS, {"n_components": 3, "scale": False, "tol": 1e-9}), 1),
        (pls, reference(PLS, {"n_components": 3, "scale": 0}), 1),
        ("models.pls.pcr", reference(PCR, PCR_PARAMS), 1),
        ("models.pls.pls_fit_simple", reference(PLS, {"n_components": 2, "scale": False}), 1),
    ):
        with pytest.raises(ValueError):
            r_learner(method, recipe, responses, MIXOMICS)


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


def test_mixomics_library_row_names_the_regression_deflation_mode():
    record = {"run": {"runtime": {"library": "mixOmics", "library_version": "6.26.0", "sdk_version": "0.8.0",
                                  "language_version": "4.3.3", "response_pipelines": 1}},
              "recipe": {"language": "R", "pipeline": [{"id": "input"}, {
                  "id": "learner", "call": "mixOmics::pls", "params": {"ncomp": 3, "scale": False, "mode": "regression"}}]}}
    row = _library_row(record, {"metric": "rmse_rel", "value": 1e-15, "tolerance": 1e-8, "status": "pass"})
    assert (row["name"], row["symbol"], row["version"], row["language"], row["referenceCheck"]) == (
        "mixOmics", "mixOmics::pls (regression)", "6.26.0", "R", "pass")


def sealed_archive(tmp_path, monkeypatch, outputs):
    """A stand-in sealed library archive read through Core and an R driver answering ``outputs``."""
    import hashlib
    import json
    import zipfile
    from types import SimpleNamespace

    from benchmarks.cross_binding import run_r_matched_libraries as runner

    raw = json.dumps({"fit": {"x": [[1.0]], "y": [0.1]}, "evaluate": {}}).encode()
    archives = tmp_path / "archives"
    (archives / "m" / "case").mkdir(parents=True)
    with zipfile.ZipFile(archives / "m" / "case" / f"{runner.RUN_ID}.n4a", "w") as bundle:
        bundle.writestr("dataset.json", raw)
    record = {
        "run": {"method": "m", "scenario": "case", "role": "third_party", "mode": "in-n4a",
                "runtime": {"library_version": "2.8.5"}},
        "recipe": {"language": "R", "pipeline": []},
        "datasetSha256": hashlib.sha256(raw).hexdigest(),
        "sha256": "a" * 64,
        "result": {"outputs": {"p": [1.0]}},
    }
    sent = []
    monkeypatch.setattr(runner, "r_environment", lambda *_: {})
    monkeypatch.setattr(runner, "read_archives", lambda paths, *_: [record for _ in paths])
    monkeypatch.setattr(
        runner, "run_r",
        lambda _rscript, _env, data, *_: sent.append(data) or [{"outputs": outputs, "runtime": {"library_version": "2.8.5"}}])
    library, source = tmp_path / "libn4m.so", tmp_path / "src"
    library.write_bytes(b"lib")
    source.mkdir()
    args = SimpleNamespace(archives=archives, native_library=library, library=runner.PLS, r_sdk_source=source, r_sdk_revision="rev",
                           core_sdk=Path("sdk.js"), node="node", rscript="Rscript", out=tmp_path / "replay.json")
    return runner, args, sent


def test_cold_replay_refits_from_the_archived_dataset_and_demands_equal_outputs(tmp_path, monkeypatch):
    runner, args, sent = sealed_archive(tmp_path, monkeypatch, {"p": [1.0]})
    assert runner.cold_replay(args) == 0
    assert json.loads(args.out.read_text())["exact"] == 1
    # The calibration targets reach R at the SDK's binary32 storage, as they were measured.
    assert sent[0]["fit"]["y"] == [float(np.float32(0.1))]


def test_cold_replay_reports_an_inexact_refit(tmp_path, monkeypatch):
    runner, args, _ = sealed_archive(tmp_path, monkeypatch, {"p": [1.0 + 1e-12]})
    assert runner.cold_replay(args) == 1
    report = json.loads(args.out.read_text())
    assert (report["exact"], report["inexact"][0]["outputs_exact"]) == (0, False)
