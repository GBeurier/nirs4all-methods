"""Check which canonical references have an exact R ``pls`` pipeline and how its row reads."""

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding.run_r_matched_libraries import (
    ADE4,
    WESTERHUIS_VARIANTS,
    GROUP_SPARSE_METHOD,
    LWPLS,
    LWPLS_METHOD,
    MBANALYSIS,
    MIXOMICS,
    MULTIBLOCK,
    ROSA_METHOD,
    SGPLS,
    r_learner,
)
from benchmarks.cross_binding.run_r_matched_libraries import (
    PLS as PLS_LIBRARY,
)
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


def test_rosa_keeps_component_count_unequal_blocks_and_single_response():
    oracle = reference("numpy_reference.ROSA", {"n_components": 2, "n_blocks": 3})
    native = reference("n4m.roles.ROSA", {"n_components": 2, "blocks": [3, 5, 2]})
    assert r_learner(ROSA_METHOD, oracle, 1, MULTIBLOCK, native) == (
        "multiblock::rosa", {"ncomp": 2, "blocks": [3, 5, 2], "canonical": True})
    with pytest.raises(ValueError, match="matching block widths and one response"):
        r_learner(ROSA_METHOD, oracle, 2, MULTIBLOCK, native)
    with pytest.raises(ValueError, match="matching block widths and one response"):
        r_learner(ROSA_METHOD, oracle, 1, MULTIBLOCK, reference(
            "n4m.roles.ROSA", {"n_components": 2, "blocks": [3, 5]}))


def test_lwpls_uses_the_archived_bandwidth_without_limiting_calibration_rows():
    params = {"n_components": 2, "n_neighbors": 13}
    oracle = reference("sklearn_reference.WeightedLocalPLS", params)
    native = reference("n4m.roles.LWPLS", {**params, "lambda_in_similarity": 0.0})
    assert r_learner(LWPLS_METHOD, oracle, 1, LWPLS, native) == (
        "lwpls::lwpls_fit", {"num_comp": 2, "localization": 6.5, "neighbors": None,
                            "similarity": "euclidean", "sparsity": 0.0, "scale": False, "robust": False})
    for responses, fitted in (
        (2, native),
        (1, reference("n4m.roles.LWPLS", {**params, "mode": "knn"})),
    ):
        with pytest.raises(ValueError, match="matching local PLS parameters and one response"):
            r_learner(LWPLS_METHOD, oracle, responses, LWPLS, fitted)


def test_sgpls_comparison_preserves_contiguous_group_boundaries():
    params = {"n_components": 2, "keep_groups": [0, 2], "feature_groups": [0, 0, 1, 1, 1, 2]}
    oracle = reference("r_reference.GroupSparsePLS", params)
    native = reference("n4m.roles.GroupSparsePLS", params)
    assert r_learner(GROUP_SPARSE_METHOD, oracle, 1, SGPLS, native) == (
        "sgPLS::gPLS", {"ncomp": 2, "ind.block.x": [2, 5], "keepX": [3, 2], "mode": "regression", "scale": True})
    disjoint = {**params, "feature_groups": [0, 0, 1, 1, 0, 2]}
    with pytest.raises(ValueError, match="contiguous"):
        r_learner(GROUP_SPARSE_METHOD, reference("r_reference.GroupSparsePLS", disjoint), 1,
                  SGPLS, reference("n4m.roles.GroupSparsePLS", disjoint))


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


WESTERHUIS = "models.multiblock.mb_pls"
STANDARDIZED = "models.multiblock.mb_pls_standardized_simpls"


def sdk_baseline(operator, blocks, components=2):
    return {"language": "Python", "engine": "legacy", "pipeline": [
        {"id": "folds", "operator": "sklearn.model_selection.KFold", "params": {"n_splits": 2}},
        {"id": "learner", "operator": operator, "params": {"n_components": components, "blocks": blocks}},
    ]}


def westerhuis_reference(components=2, blocks=3):
    return reference("r_reference.CovarianceMBPLS",
                     {"n_components": components, "n_blocks": blocks, "standardized": False})


def standardized_reference(components=2, blocks=3):
    return reference("r_reference.StandardizedMBPLS",
                     {"n_components": components, "n_blocks": blocks, "standardized": True})


def test_mbpls_libraries_take_their_block_widths_from_the_sdk_baseline_and_the_profile_scaling():
    westerhuis_native, standardized_native = sdk_baseline("n4m.roles.MBPLS", [21, 21, 22]), sdk_baseline(
        "n4m.roles.MBPLSStandardizedSIMPLS", [21, 21, 22])
    blocks = [21, 21, 22]
    assert r_learner(WESTERHUIS, westerhuis_reference(), 1, MULTIBLOCK, westerhuis_native) == (
        "multiblock::mbpls", {"ncomp": 2, "blocks": blocks, "scale": False, "blockScale": "sqrtnvar", "method": "kernelpls"})
    assert r_learner(STANDARDIZED, standardized_reference(), 1, MULTIBLOCK, standardized_native) == (
        "multiblock::mbpls", {"ncomp": 2, "blocks": blocks, "scale": True, "blockScale": "sqrtnvar", "method": "simpls"})
    assert r_learner(WESTERHUIS, westerhuis_reference(), 1, MBANALYSIS, westerhuis_native) == (
        "MBAnalysis::MBPLS", {"ncomp": 2, "blocks": blocks, "scale": False, "scale_block": False, "scale_y": False})
    assert r_learner(STANDARDIZED, standardized_reference(), 1, MBANALYSIS, standardized_native)[1] == {
        "ncomp": 2, "blocks": blocks, "scale": True, "scale_block": True, "scale_y": False}
    assert r_learner(WESTERHUIS, westerhuis_reference(), 1, ADE4, westerhuis_native) == (
        "ade4::mbpls", {"ncomp": 2, "blocks": blocks, "scale": False, "option": "uniform"})
    assert r_learner(STANDARDIZED, standardized_reference(), 1, ADE4, standardized_native)[1]["scale"] is True


@pytest.mark.parametrize("method, recipe, native, responses", [
    # PLS2 scores depend on every response.
    (WESTERHUIS, westerhuis_reference(), sdk_baseline("n4m.roles.MBPLS", [21, 21, 22]), 2),
    # The reference alone states no block widths.
    (WESTERHUIS, westerhuis_reference(), None, 1),
    # The SDK baseline of the other operation does not declare the widths of this one.
    (WESTERHUIS, westerhuis_reference(), sdk_baseline("n4m.roles.MBPLSStandardizedSIMPLS", [21, 21, 22]), 1),
    (WESTERHUIS, westerhuis_reference(), sdk_baseline("n4m.roles.MBPLS", [21, 21]), 1),
    (WESTERHUIS, westerhuis_reference(), sdk_baseline("n4m.roles.MBPLS", [21, 21, 22], components=3), 1),
    (WESTERHUIS, westerhuis_reference(), sdk_baseline("n4m.roles.MBPLS", [21, 0, 22]), 1),
    (WESTERHUIS, standardized_reference(), sdk_baseline("n4m.roles.MBPLS", [21, 21, 22]), 1),
    (STANDARDIZED, westerhuis_reference(), sdk_baseline("n4m.roles.MBPLSStandardizedSIMPLS", [21, 21, 22]), 1),
    ("models.pls.pls_regression", westerhuis_reference(), sdk_baseline("n4m.roles.MBPLS", [21, 21, 22]), 1),
])
def test_mbpls_libraries_refuse_references_without_an_exact_counterpart(method, recipe, native, responses):
    for library in (MULTIBLOCK, MBANALYSIS, ADE4):
        with pytest.raises(ValueError):
            r_learner(method, recipe, responses, library, native)


def test_mbpls_references_have_no_pls_or_mixomics_counterpart():
    native = sdk_baseline("n4m.roles.MBPLS", [21, 21, 22])
    for library in (PLS_LIBRARY, MIXOMICS):
        with pytest.raises(ValueError):
            r_learner(WESTERHUIS, westerhuis_reference(), 1, library, native)


def test_westerhuis_variants_state_their_measured_status():
    assert set(WESTERHUIS_VARIANTS) == {"MBAnalysis", "ade4"}
    assert all("measured external variant" in warning for warning in WESTERHUIS_VARIANTS.values())


def test_mbpls_library_rows_name_the_call_and_the_ade4_inertia_option():
    runtime = {"library": "ade4", "library_version": "1.7.24", "sdk_version": "0.8.0",
               "language_version": "4.3.3", "response_pipelines": 1}
    comparison = {"metric": "rmse_rel", "value": 0.03, "tolerance": 1e-8, "status": "fail"}
    ade4 = {"run": {"runtime": runtime}, "recipe": {"language": "R", "pipeline": [{"id": "input"}, {
        "id": "learner", "call": "ade4::mbpls", "params": {"ncomp": 2, "option": "uniform"}}]}}
    row = _library_row(ade4, {**comparison, "external_warning": WESTERHUIS_VARIANTS["ade4"]})
    assert (row["symbol"], row["referenceCheck"], row["externalWarning"], row["referenceDelta"]["value"]) == (
        "ade4::mbpls (uniform)", "informational", True, 0.03)
    mbanalysis = {"run": {"runtime": {**runtime, "library": "MBAnalysis"}}, "recipe": {"language": "R", "pipeline": [
        {"id": "input"}, {"id": "learner", "call": "MBAnalysis::MBPLS", "params": {"ncomp": 2}}]}}
    assert _library_row(mbanalysis, comparison)["symbol"] == "MBAnalysis::MBPLS"


def sealed_archive(tmp_path, monkeypatch, outputs):
    """A stand-in sealed library archive read through Core and an R driver answering ``outputs``."""
    import hashlib
    import json
    import zipfile
    from types import SimpleNamespace

    from benchmarks.cross_binding import run_r_matched_libraries as runner

    dataset = {"fit": {"x": [[1.0]], "y": [0.1]}, "evaluate": {"x": [[2.0]]}}
    raw = json.dumps(dataset).encode()
    archives = tmp_path / "archives"
    (archives / "m" / "case").mkdir(parents=True)
    with zipfile.ZipFile(archives / "m" / "case" / f"{runner.RUN_ID}.n4a", "w") as bundle:
        bundle.writestr("dataset.json", raw)
    record = {
        "run": {"method": "m", "scenario": "case", "role": "third_party", "mode": "in-n4a",
                "runtime": {"library_version": "2.8.5", "effective_input_sha256": runner.effective_digests(dataset)}},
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


def test_cold_replay_ignores_the_driver_digests_and_recomputes_the_estimator_inputs(tmp_path, monkeypatch):
    runner, args, _ = sealed_archive(tmp_path, monkeypatch, {"p": [1.0]})
    # The multiblock driver reports raw row-major digests under the key the runner fills with Methods digests.
    monkeypatch.setattr(runner, "run_r", lambda *_: [{"outputs": {"p": [1.0]}, "runtime": {
        "library_version": "2.8.5", "effective_input_sha256": {"x_train": "driver"}}}])
    assert runner.cold_replay(args) == 0
    assert json.loads(args.out.read_text())["exact"] == 1


def test_the_direct_control_records_the_same_estimator_digests_as_the_sdk_run(monkeypatch):
    from types import SimpleNamespace

    from benchmarks.cross_binding import run_r_matched_libraries as runner

    arrays = {"x_train": np.zeros((2, 2)), "y_train": np.zeros((2, 1)), "x_eval": np.zeros((1, 2))}
    raw = {key: runner.sha(np.ascontiguousarray(values).tobytes()) for key, values in arrays.items()}
    effective = {key: runner.sha(runner.encode_array(values)) for key, values in arrays.items()}
    recipe = {"language": "R", "pipeline": [{"id": "learner"}]}
    outputs = [{"name": "prediction", "sample_ids": ["a"], "values": [[1.0]]}]

    def observe(mode):
        runtime = {"library": "multiblock", "library_version": "0.8.10", "language_version": runner.R_VERSION,
                   "native_sha256": "n", "sdk_source_sha256": "s", "sdk_revision": "r",
                   "input_raw_f64le_sha256": raw, "response_pipelines": 1,
                   # What the multiblock driver reports: raw row-major digests under the Methods name.
                   "effective_input_sha256": {"x_train": "driver"}}
        return {"id": "x", "role": "third_party", "mode": mode, "recipe": recipe, "outputs": outputs,
                "runtime": runtime | ({"sdk_version": "0.8.0"} if mode == "in-n4a" else {})}

    monkeypatch.setattr(runner, "run_r", lambda *_, **__: [observe("in-n4a"), observe("out-n4a")])
    args = SimpleNamespace(rscript="Rscript", native_sha="n", sdk_hash="s", r_sdk_revision="r", r_sdk_version="0.8.0",
                           driver_sha="d")
    plan = {"library": runner.MULTIBLOCK, "method": WESTERHUIS, "case": "case", "recipe": recipe, "r_inputs": {},
            "arrays": arrays, "effective": effective, "reference_id": "reference", "reference_sha256": "a" * 64,
            "reference": {"datasetSha256": "b" * 64, "result": {"outputs": outputs}}, "data": {}}
    case = runner.measured_case(args, {}, plan)
    sdk, direct = case["runs"]
    assert sdk["runtime"]["effective_input_sha256"] == direct["runtime"]["effective_input_sha256"] == effective
