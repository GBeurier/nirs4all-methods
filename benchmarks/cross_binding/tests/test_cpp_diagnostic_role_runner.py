"""Check the C++ role runner requests and runtime evidence without a native build."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nirs4all")
pytest.importorskip("n4m")

from benchmarks.cross_binding import cpp_pipeline_diagnostics as diagnostics
from benchmarks.cross_binding import run_diagnostic_qualification as qualification
from benchmarks.cross_binding import run_standalone_originals
from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements

REVISION = "e" * 40
HDBSCAN_PARAMS = {"min_cluster_size": 5, "min_samples": 3, "selection_method": "eom", "allow_single_cluster": False}
HDBSCAN_SHAPES = {"labels": [4], "membership": [4], "outlier_scores": [4], "persistence": [1], "tree_parent": [3],
                  "tree_size": [3], "tree_label": [3], "tree_lambda_birth": [3], "tree_lambda_death": [3],
                  "tree_stability": [3]}
HDBSCAN_RESULT = {"labels": [0, 0, -1, 1], "membership": [1.0, 0.5, 0.0, 0.75], "outlier_scores": [0.0, 0.1, 0.9, 0.2],
                  "persistence": [0.25], "tree_parent": [-1, 0, 0], "tree_size": [4, 2, 2], "tree_label": [0, 1, 2],
                  "tree_lambda_birth": [0.0, 1.0, 1.0], "tree_lambda_death": [2.0, 3.0, 3.0],
                  "tree_stability": [1.5, 0.5, 0.25]}


def runner_config(shapes, **change):
    return {"route": "role_runner", "executable": "runner", "library": "libn4m.so", "revision": REVISION,
            "version": "1.6.0", "shapes": shapes, **change}


class Requests(list):
    """Role requests the fake runner received and the result it answers with."""

    result = None


@pytest.fixture
def requests(monkeypatch):
    seen = Requests()

    def run(runner, request, **kwargs):
        seen.append((runner, request))
        return seen.result

    monkeypatch.setattr(run_standalone_originals, "run_role_request", run)
    return seen


def test_the_probe_does_not_implement_the_runner_diagnostics():
    assert qualification.supports_runner_diagnostic(supplements.HDBSCAN)
    assert qualification.supports_runner_diagnostic(supplements.COX)
    assert not qualification.supports_runner_diagnostic("diagnostics.permanova")
    assert not qualification.supports_native_diagnostic(supplements.HDBSCAN, HDBSCAN_PARAMS)
    assert not qualification.supports_native_diagnostic(supplements.COX, {})
    with pytest.raises(ValueError, match="given a role_runner configuration"):
        qualification.native_diagnostic(runner_config({}), supplements.HDBSCAN, {}, HDBSCAN_PARAMS)


def test_a_runner_is_required_for_exactly_the_diagnostics_it_implements():
    runner = Path("runner")
    for entry in (supplements.HDBSCAN, supplements.COX):
        assert not diagnostics.implemented(entry, {}, None)
        assert diagnostics.implemented(entry, {}, runner)
    # A runner never widens what the probe implements.
    assert diagnostics.implemented("diagnostics.permanova", {}, None)
    assert not diagnostics.implemented("diagnostics.unknown", {}, runner)
    assert diagnostics.implemented(next(iter(qualification.REF_GENERATORS)), {}, None)


def test_spectral_probe_receives_the_matched_target_and_background(monkeypatch):
    from benchmarks.cross_binding import (
        sdk_diagnostic_profiles,
        spectral_estimator_probe,
    )

    profile = next(profile for profile in sdk_diagnostic_profiles.profiles().values()
                   if profile.method == "diagnostics.explain.linear_shap")
    arrays = profile.inputs
    expected = sdk_diagnostic_profiles.evaluate(profile, arrays, False)
    packed = np.concatenate([np.asarray(field).ravel() for field in expected.values()])

    def probe(*args, **kwargs):
        assert args[4:6] == (profile.method, profile.parameters)
        assert args[6] is arrays["X"]
        assert args[8] is arrays["target"]
        assert kwargs["target_domain"] is arrays["target_domain"]
        return packed, 0.0

    monkeypatch.setattr(spectral_estimator_probe, "probe_transform", probe)
    operation = runner_config({}, route="spectral_probe")
    actual = qualification.spectral_diagnostic(operation, profile, arrays, profile.parameters)
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_hdbscan_calls_the_public_entry_point_with_the_archived_matrix_and_arguments(requests):
    x = np.array([[0.1, 0.2], [0.3, 0.4], [5.0, 5.5], [9.0, 1.0]])
    requests.result = HDBSCAN_RESULT
    output = qualification.runner_diagnostic(runner_config(HDBSCAN_SHAPES), supplements.HDBSCAN, {"X": x}, HDBSCAN_PARAMS)
    ((runner, request),) = requests
    assert runner == {"executable": "runner", "library": "libn4m.so", "revision": REVISION, "version": "1.6.0"}
    assert request["op"] == "hdbscan" and request["method_id"] == supplements.HDBSCAN
    assert request["inputs"] == {"X": {"rows": 4, "cols": 2, "data": x.ravel().tolist()}}
    assert request["params"] == HDBSCAN_PARAMS
    assert output["labels"].dtype == np.int64 and output["labels"].tolist() == [0, 0, -1, 1]
    assert output["tree_stability"].dtype == np.float64 and output["persistence"].shape == (1,)


def test_hdbscan_refuses_arguments_that_differ_from_the_c_abi(requests):
    missing = {key: value for key, value in HDBSCAN_PARAMS.items() if key != "min_samples"}
    for params in ({**HDBSCAN_PARAMS, "extra": 1}, missing, {**missing, "min_samples_": 3}):
        with pytest.raises(ValueError, match="parameters differ from the C ABI arguments"):
            qualification.runner_diagnostic(runner_config(HDBSCAN_SHAPES), supplements.HDBSCAN, {"X": np.zeros((4, 2))}, params)
    assert not requests


def test_the_runner_refuses_other_routes_and_other_diagnostics(requests):
    arrays = {"X": np.zeros((4, 2))}
    with pytest.raises(ValueError, match="no standalone role runner adapter"):
        qualification.runner_diagnostic(runner_config({}, route="probe"), supplements.HDBSCAN, arrays, HDBSCAN_PARAMS)
    with pytest.raises(ValueError, match="no standalone role runner adapter"):
        qualification.runner_diagnostic(runner_config({}), "diagnostics.permanova", arrays, {})
    assert not requests


def test_a_runner_field_set_that_differs_from_the_declared_result_is_refused(requests):
    requests.result = {**HDBSCAN_RESULT}
    shapes = {key: value for key, value in HDBSCAN_SHAPES.items() if key != "persistence"}
    with pytest.raises(ValueError, match="fields differ from the declared result"):
        qualification.runner_diagnostic(runner_config(shapes), supplements.HDBSCAN, {"X": np.zeros((4, 2))}, HDBSCAN_PARAMS)


def test_cox_fits_on_the_calibration_rows_and_predicts_the_held_out_linear_risk(requests):
    arrays = {"X": np.arange(12.0).reshape(4, 3), "Y": np.array([[1.0, 1.0], [2.0, 0.0], [3.0, 1.0], [4.0, 1.0]]),
              "evaluate_X": np.arange(6.0).reshape(2, 3) + 0.5}
    requests.result = {"predict": {"rows": 2, "cols": 1, "data": [0.25, -0.75]}}
    params = {"n_components": 2}
    output = qualification.runner_diagnostic(runner_config({"linear_risk": [2, 1]}), supplements.COX, arrays, params)
    ((_, request),) = requests
    assert request["op"] == "fit" and request["method_id"] == supplements.COX and request["roles"] == ["predict"]
    assert request["params"] == params
    assert request["inputs"]["X"]["data"] == arrays["X"].ravel().tolist()
    assert request["inputs"]["Y"]["data"] == arrays["Y"].ravel().tolist()
    assert request["eval"]["X"]["data"] == arrays["evaluate_X"].ravel().tolist()
    assert output["linear_risk"].shape == (2, 1) and output["linear_risk"].tolist() == [[0.25], [-0.75]]


def test_raw_procedure_preserves_named_outputs_and_typed_shapes(requests):
    request_x = np.array([[1.0, 3.0], [2.0, 4.0]])
    params = {"probabilities": [0.5]}
    shapes = {"quantiles": [1, 2], "finite_counts": [2]}
    requests.result = {"result": {
        "quantiles": {"kind": "double_matrix", "value": {"rows": 1, "cols": 2, "data": [1.5, 3.5]}},
        "finite_counts": {"kind": "int64_vector", "value": [2, 2]},
    }}
    values = qualification.runner_diagnostic(runner_config(shapes), supplements.QUANTILES, {"X": request_x}, params)

    ((_, request),) = requests
    assert request["op"] == "procedure" and request["params"] == params
    assert request["inputs"]["X"] == {"rows": 2, "cols": 2, "data": [1.0, 3.0, 2.0, 4.0]}
    assert values["quantiles"].tolist() == [[1.5, 3.5]]
    assert values["finite_counts"].dtype.kind == "i"

    requests.result["result"]["quantiles"]["value"].update(rows=2, cols=1)
    with pytest.raises(ValueError, match="native field quantiles has shape"):
        qualification.runner_diagnostic(runner_config(shapes), supplements.QUANTILES, {"X": request_x}, params)


def test_aom_scores_uses_the_archived_fold_assignment_and_counts_fitted_elements(requests):
    arrays = {"X": np.ones((3, 2)), "Y": np.arange(3.0), "fold_ids": np.array([2, 0, 1])}
    params = {"cv": 3, "ridge_lambdas": [0.125]}
    shapes = {"candidate_indices": [1, 3], "ridge_lambdas": [1], "cv_rmse": [1],
              "score_only": [], "fitted_elements": []}
    empty = {"kind": "double_matrix", "value": {"rows": 0, "cols": 0, "data": []}}
    requests.result = {"result": {
        "candidate_scores": {"kind": "double_matrix", "value": {
            "rows": 1, "cols": 5, "data": [0, 1, 0, 0.125, 0.3],
        }},
        "score_only": {"kind": "scalar", "value": 1},
        **dict.fromkeys(supplements.AOM_FITTED_FIELDS, empty),
    }}
    result = qualification.runner_diagnostic(runner_config(shapes), supplements.AOM_SCORES, arrays, params)
    ((_, request),) = requests
    assert request["inputs"]["fold_ids"] == [2, 0, 1]
    assert request["params"] == params and request["op"] == "procedure"
    assert result["candidate_indices"].tolist() == [[0, 1, 0]]
    assert result["score_only"].item() == 1 and result["fitted_elements"].item() == 0
    with pytest.raises(ValueError, match="explicit fold IDs"):
        qualification.runner_diagnostic(runner_config(shapes), supplements.AOM_SCORES, {"X": arrays["X"]}, params)


def sealed_identity(tmp_path, runner_bytes=b"runner"):
    build = tmp_path / "build"
    library = build / "dev-release/cpp/src/libn4m.so"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"library")
    runner = tmp_path / "n4m_standalone_role_runner"
    runner.write_bytes(runner_bytes)
    return build, library, runner


def patch_environment(monkeypatch, library, loaded=None, revision=REVISION):
    monkeypatch.setattr(diagnostics, "linked_libraries", lambda *_: (loaded or library, None))
    monkeypatch.setattr(diagnostics, "library_path", lambda: str(loaded or library))
    monkeypatch.setattr(diagnostics, "runtime", lambda: {
        "methods_revision": revision, "methods_version": "1.6.0+abi.2.26.0",
        "methods_optional_backends": {"N4M_WITH_RFR": False, "N4M_WITH_MIXEFF": False}})


def test_a_runner_identity_binds_the_runner_bytes_and_the_library_the_sdk_loaded(tmp_path, monkeypatch):
    build, library, runner = sealed_identity(tmp_path)
    patch_environment(monkeypatch, library)
    identity = diagnostics.identify(build, REVISION, supplements.HDBSCAN, runner)
    assert identity["native_probe_sha256"] == hashlib.sha256(b"runner").hexdigest()
    assert identity["build_profile"] == "dev-release" and identity["library_revision"] == REVISION
    assert identity["probe"] == {"route": "role_runner", "executable": str(runner.resolve()), "library": str(library.resolve()),
                                 "revision": REVISION, "version": "1.6.0+abi.2.26.0"}
    with pytest.raises(ValueError, match="supply it"):
        diagnostics.identify(build, REVISION, supplements.COX, None)


def test_a_runner_linked_to_another_library_than_the_sdk_loaded_is_refused(tmp_path, monkeypatch):
    build, library, runner = sealed_identity(tmp_path)
    other = tmp_path / "other/libn4m.so"
    other.parent.mkdir()
    other.write_bytes(b"other")
    patch_environment(monkeypatch, library, loaded=other)
    with pytest.raises(ValueError, match="must load the same libn4m"):
        diagnostics.identify(build, REVISION, supplements.HDBSCAN, runner)


def test_a_runner_for_another_library_revision_is_refused(tmp_path, monkeypatch):
    build, library, runner = sealed_identity(tmp_path, b"revision runner")
    patch_environment(monkeypatch, library, revision="f" * 40)
    with pytest.raises(ValueError, match="libn4m revision differs"):
        diagnostics.identify(build, REVISION, supplements.HDBSCAN, runner)


def archived(runtime):
    return {"sha256": "a" * 64, "datasetSha256": "b" * 64, "dataset": {}, "result": {"outputs": [{"fields": {}}]},
            "recipe": {"pipeline": [{"entry": supplements.HDBSCAN, "implementation": qualification.BINDING}]},
            "run": {"runtime": runtime, "method": supplements.HDBSCAN, "scenario": "hdbscan-x"}}


def fake_identity(**change):
    return {key: "same" for key in (*diagnostics.HOST_IDENTITY, "methods_revision", "methods_version",
                                    "methods_library_sha256", "methods_build_info", "native_probe_sha256", "build_profile")
            } | {"probe": {"route": "role_runner"}} | change


def test_a_measurement_refuses_another_sdk_or_library_than_the_archived_binding(monkeypatch):
    monkeypatch.setattr(diagnostics, "identify", lambda *_: fake_identity())
    monkeypatch.setattr(diagnostics, "execute", lambda *_: pytest.fail("no execution"))
    runtime = {key: "same" for key in fake_identity() if key not in {"probe", "native_probe_sha256", "build_profile"}}
    runtime["methods_library_sha256"] = "different"
    with pytest.raises(ValueError, match="different SDK or libn4m"):
        diagnostics.measure(supplements.HDBSCAN, {"id": "hdbscan-x"}, archived(runtime), Path("build"), REVISION, Path("runner"))


def test_a_measurement_seals_the_runner_identity_symbol_and_source(monkeypatch):
    identity = fake_identity()
    monkeypatch.setattr(diagnostics, "identify", lambda *_: identity)
    monkeypatch.setattr(diagnostics, "execute", lambda *_: ({"fields": {}}, "legacy", 0.0))
    runtime = {key: "same" for key in identity if key not in {"probe", "native_probe_sha256", "build_profile"}}
    runtime["route"] = "legacy"
    primary = archived(runtime)
    run = diagnostics.measure(supplements.HDBSCAN, {"id": "hdbscan-x"}, primary, Path("build"), REVISION, Path("runner"))
    assert run["runtime"]["symbol"] == "n4m_cluster_hdbscan" and run["runtime"]["source_archive_sha256"] == "a" * 64
    assert run["runtime"]["native_probe_sha256"] == "same" and "probe" not in run["runtime"]
    [step] = run["recipe"]["pipeline"]
    assert step["implementation"] == "Methods C++" and step["method"] == supplements.HDBSCAN
    assert primary["recipe"]["pipeline"][0]["implementation"] == qualification.BINDING


def test_a_cold_replay_refuses_a_changed_runner_and_a_changed_result(monkeypatch):
    sealed = {key: "same" for key in fake_identity() if key != "probe"} | {"route": "legacy"}
    record = archived(sealed)
    record["recipe"] = {"pipeline": [{"entry": supplements.HDBSCAN}]}
    record["result"] = {"outputs": [{"fields": {"labels": 1}}]}
    monkeypatch.setattr(diagnostics, "identify", lambda *_: fake_identity())
    monkeypatch.setattr(diagnostics, "execute", lambda *_: ({"fields": {"labels": 1}}, "legacy", 0.0))
    diagnostics.verify_replay(record, Path("build"), REVISION, Path("runner"))
    monkeypatch.setattr(diagnostics, "identify", lambda *_: fake_identity(native_probe_sha256="other"))
    with pytest.raises(ValueError, match="runtime differs from the sealed run"):
        diagnostics.verify_replay(record, Path("build"), REVISION, Path("runner"))
    monkeypatch.setattr(diagnostics, "identify", lambda *_: fake_identity())
    monkeypatch.setattr(diagnostics, "execute", lambda *_: ({"fields": {"labels": 2}}, "legacy", 0.0))
    with pytest.raises(ValueError, match="failed exact replay"):
        diagnostics.verify_replay(record, Path("build"), REVISION, Path("runner"))
