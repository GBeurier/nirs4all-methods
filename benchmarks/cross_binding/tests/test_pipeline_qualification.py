"""Check recipe identity and the state-free SDK archive inventory."""

import json
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import pytest

from benchmarks.cross_binding.pipeline_qualification import (
    archive_members,
    compare_diagnostic_outputs,
    is_cpp_pipeline_reference,
    recipe_alternatives,
    verify_case,
)
from benchmarks.cross_binding.stage_spectral_sdk_preview import (
    library_rows_match,
    verify_prediction_pair,
    verify_prediction_variants,
    verify_preview_results,
)


def test_library_rows_verify_archive_timings_and_allow_later_measurements():
    archived = {"name": "TensorLy", "referenceCheck": "informational"}
    timed = {
        **archived,
        "milliseconds": 2.5,
        "samples": 1,
        "statistic": "single run",
        "timingScope": "SDK refit and prediction",
        "timingComparable": False,
    }

    assert library_rows_match([timed], [timed])
    assert library_rows_match([archived], [timed])
    assert not library_rows_match([timed], [{**timed, "milliseconds": 3.5}])
    assert not library_rows_match([timed], [archived])
    assert not library_rows_match([archived], [{**timed, "referenceCheck": "pass"}])
    assert not library_rows_match([archived], [archived, timed])


def recipe():
    return {
        "language": "R",
        "pipeline": [
            {"id": "spectra", "kind": "input"},
            {"id": "fit", "kind": "model", "inputs": ["spectra"], "call": "pls::plsr"},
        ],
    }


def test_staged_prediction_verdict_is_replayed_from_core_results(tmp_path, monkeypatch):
    def read_prediction(path, *_args):
        native = path.name == "native.n4a"
        return {
            "run": {"method": "model", "scenario": "case", "role": "binding" if native else "reference",
                    "runtime": {"methods_version": "1.6.0", "scikit_learn": "1.9.1"}},
            "recipe": {"language": "Python", "pipeline": [{"operator": "n4m.roles.Ridge" if native else "sklearn.linear_model.Ridge"}]},
            "datasetSha256": "same dataset",
            "dataset": {"evaluate": {"sample_ids": ["sample"], "y": [3.0]}},
            "result": {"outputs": [{"name": "prediction", "sample_ids": ["sample"],
                                    "values": [2.0 if native else 3.0]}]},
        }

    reads = []
    monkeypatch.setattr("benchmarks.cross_binding.stage_spectral_sdk_preview.read_archives",
                        lambda paths, *_: reads.append([path.name for path in paths]) or [read_prediction(path) for path in paths])
    case = {"id": "case", "native": "model/case/native.n4a", "reference": "model/case/reference.n4a",
            "tolerance": 0.1, "comparison": {"metric": "max_abs", "tolerance": 0.1,
                                              "value": 1.0, "max_absolute_difference": 1.0, "status": "fail"}}
    scenario = {"native": {"referenceCheck": "fail", "referenceDelta": {"value": 1.0, "tolerance": 0.1, "metric": "Wrong"}},
                "reference": {"name": "Wrong"}}
    verify_prediction_pair(tmp_path, "model", case, scenario, tmp_path, "node")
    assert reads == [["native.n4a", "reference.n4a"]]  # the pair is one Core process, not two
    assert scenario["reference"]["name"] == "scikit-learn"
    assert scenario["reference"]["version"] == "1.9.1"
    assert scenario["native"]["referenceDelta"]["metric"] == "Maximum absolute error"
    scenario["native"]["referenceCheck"] = "pass"
    with pytest.raises(ValueError, match="verdict or measurements do not match"):
        verify_prediction_pair(tmp_path, "model", case, scenario, tmp_path, "node")


def test_cpu_diagnostic_comparison_keeps_exact_integer_fields_and_missing_values():
    from benchmarks.cross_binding.sdk_cpu_build_evidence import (
        compare_diagnostic_builds,
    )

    def run(score, label):
        return {
            "name": "diagnostic", "kind": "diagnostic_fields", "operation": "fixture",
            "fields": {
                "scores": {"dtype": "float64", "shape": [2], "values": [score, None]},
                "labels": {"dtype": "int64", "shape": [1], "values": [label]},
            },
        }

    portable = run(1.0, 2**60)
    nearby = compare_diagnostic_builds(run(1.0 + 1e-14, 2**60), portable)
    assert nearby["status"] == "pass"
    assert nearby["fields"]["scores"]["max_abs_error"] > 0
    changed = compare_diagnostic_builds(run(1.0, 2**60 + 1), portable)
    assert changed["status"] == "fail"
    assert changed["fields"]["labels"] == {"max_abs_error": 1, "passed": False}


def test_cpu_fold_comparison_distinguishes_membership_from_order():
    from benchmarks.cross_binding.sdk_cpu_build_evidence import compare_build_outputs

    baseline = {"name": "fold-0", "input_partition": "fit", "sample_ids": ["one", "two", "three"],
                "values": [1, 2, -1]}
    reordered = {**baseline, "values": [2, 1, -1]}
    assert compare_build_outputs("folds", [baseline], [baseline])["status"] == "pass"
    comparison = compare_build_outputs("folds", [reordered], [baseline])
    assert comparison["membership_differences"] == 0
    assert comparison["order_differences"] == 2
    assert comparison["status"] == "fail"


def test_cpu_selection_requires_ordered_projection_and_held_out_predictions():
    from benchmarks.cross_binding.sdk_cpu_build_evidence import compare_selector_outputs

    projection = {"name": "selected-spectra", "sample_ids": ["one"], "selected_columns": [1, 2],
                  "selection_order": [1, 2], "values": [[10.0, 20.0]]}
    prediction = {"name": "prediction", "sample_ids": ["one"], "values": [30.0]}
    baseline = [projection, prediction]
    comparison = compare_selector_outputs([projection, {**prediction, "values": [30.0 + 1e-10]}], baseline)
    assert comparison["status"] == "pass"
    assert comparison["prediction_max_abs_error"] > 0

    comparison = compare_selector_outputs([{**projection, "selection_order": [2, 1]}, prediction], baseline)
    assert comparison["membership_differences"] == 0
    assert comparison["status"] == "fail"
    assert compare_selector_outputs([{**projection, "values": [[20.0, 10.0]]}, prediction], baseline)["status"] == "fail"
    assert compare_selector_outputs([projection, {**prediction, "values": [30.1]}], baseline)["status"] == "fail"
    with pytest.raises(ValueError, match="ordered held-out sample IDs"):
        compare_selector_outputs([projection, {**prediction, "sample_ids": ["other"]}], baseline)


def test_diagnostic_fields_reject_lossy_discrete_values():
    from benchmarks.cross_binding.pipeline_qualification import diagnostic_fields

    output = {"kind": "diagnostic_fields", "fields": {"labels": {"dtype": "int64", "shape": [1], "values": [1.1]}}}
    with pytest.raises(ValueError, match="exact JSON integers"):
        diagnostic_fields(output)
    output["fields"]["labels"]["values"] = [2**63]
    with pytest.raises(ValueError, match="exact JSON integers"):
        diagnostic_fields(output)


def test_cpu_and_cuda_sweep_keep_their_declared_input_roles():
    pytest.importorskip("n4m")
    pytest.importorskip("nirs4all.controllers")
    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic

    cpu = list(diagnostic.suite_cases("extended", {"utilities.sweep"}))
    cuda = list(diagnostic.suite_cases("cuda-sweep", {"utilities.sweep"}))
    assert {row[0] for row in cpu} == {"four-fold-grid", "single-score-only"}
    assert len(cuda) == 5
    for label, entry, _method, inputs, *_ in cpu:
        assert not diagnostic.is_cuda_sweep(entry, label)
        assert "y" not in diagnostic.archived_inputs(label, entry, label, inputs)["fit"]
    for label, entry, _method, inputs, *_ in cuda:
        assert diagnostic.is_cuda_sweep(entry, label)
        assert "y" in diagnostic.archived_inputs(label, entry, label, inputs)["fit"]


def test_optional_analysis_refusal_follows_the_loaded_library():
    pytest.importorskip("n4m")
    pytest.importorskip("nirs4all.controllers")
    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic

    available = {
        "fanova": diagnostic.lib.n4m_fanova_backend_available_v1(),
        "mixed": diagnostic.lib.n4m_mixed_effects_backend_available_v1(),
    }
    assert diagnostic.backend_refusal("tree_shap", {}, {}) is None
    for label, entry, method, arrays, params, *_ in diagnostic.suite_cases(
        "initial", {"fanova", "mixed"}
    ):
        refusal = diagnostic.backend_refusal(entry, arrays, params)
        if available[entry]:
            assert refusal is None, (method, label)
            continue
        flag, entry_point, _ = diagnostic.OPTIONAL_BACKENDS[entry]
        assert refusal == {
            "status": "unsupported",
            "code": f"{entry_point.rsplit('.', 1)[-1]}_backend_not_compiled",
            "entry_point": entry_point,
            "required_build_flag": flag,
        }


def test_r_catalog_uses_the_archived_scenario_id():
    from benchmarks.cross_binding.run_r_prediction_qualification import (
        prediction_preview,
    )

    method = "models.pls.pcr"
    preview = prediction_preview(method, [{
        "id": "tall-normal",
        "runs": [
            {"id": "r-reference", "role": "reference", "mode": "in-n4a", "metrics": {"rmse": 0.125}},
            {"id": "r-methods", "role": "methods", "mode": "in-n4a", "metrics": {"rmse": 0.125}},
        ],
        "comparisons": [{"id": "in-n4a", "max_absolute_difference": 0.0, "passed": True}],
    }])
    case, = preview["cases"]
    assert case["id"] == "r-tall-normal"
    assert case["archiveScenario"] == "tall-normal"
    assert case["native"] == f"{method}/tall-normal/r-methods.n4a"


def test_staged_stack_claim_must_match_archived_score_and_delta(tmp_path, monkeypatch):
    case = {"id": "single", "kind": "stack", "comparison": {"status": "pass", "value": 0.0}}
    native = {"score": {"value": 0.125}, "referenceDelta": {"value": 0.0}, "referenceCheck": "pass"}
    verified = {"id": case["id"], "status": "pass", "native": native, "reference": {}}
    scenario = deepcopy(verified)
    scenario["native"]["milliseconds"] = 1.0
    catalog = {"stack": {"cases": [case], "scenarios": [scenario]}}
    (tmp_path / "stack").mkdir()
    receipt = tmp_path / "stack" / "comparison-index.json"
    receipt.write_text(json.dumps({"cases": [{"id": case["id"]}]}))
    monkeypatch.setattr("benchmarks.cross_binding.stage_spectral_sdk_preview.stack_pair",
                        lambda *_: (verified, deepcopy(case)))
    with ThreadPoolExecutor(max_workers=1) as executor:
        verify_preview_results(tmp_path, catalog, tmp_path, "node", executor)
        for field in ("score", "referenceDelta"):
            scenario["native"][field]["value"] = 42.0
            with pytest.raises(ValueError, match="measurements differ from their archives"):
                verify_preview_results(tmp_path, catalog, tmp_path, "node", executor)
            scenario["native"][field] = deepcopy(native[field])


def test_staged_variant_verdict_and_link_are_replayed_from_core_results(tmp_path, monkeypatch):
    directory = Path("model/case")
    (tmp_path / directory).mkdir(parents=True)
    path = directory / "python-blas-omp.n4a"
    (tmp_path / path).touch()
    runtime = {
        "build_profile": "dev-release",
        "build_capabilities": {"schema_version": 1, "blas": False, "openmp": False, "cuda": False},
        "library_revision": "a" * 40,
        "native_library_sha256": "b" * 64,
        "qualification_source_sha256": "c" * 64,
        "input_archive_sha256": "d" * 64,
        "methods_version": "1.6.0",
        "abi_version": [2, 25, 0],
        "sdk_version": "2.0.0",
        "variant_tolerance": 1e-8,
    }
    portable = {
        "run": {"method": "model", "role": "binding", "scenario": "case", "runtime": runtime},
        "recipe": {},
        "datasetSha256": "e" * 64,
        "sha256": "9" * 64,
        "result": {"outputs": [{"name": "prediction", "sample_ids": ["one"], "values": [2.0]}]},
    }
    candidate = deepcopy(portable)
    candidate["sha256"] = "8" * 64
    candidate["run"]["runtime"].update(
        build_profile="blas-omp",
        build_capabilities={"schema_version": 1, "blas": True, "openmp": True, "cuda": False},
        native_library_sha256="f" * 64,
        auditor_sha256="1" * 64,
        backend_dispatch=[{"kind": "cblas", "symbol": "cblas_dgemm", "provider_sha256": "2" * 64}],
    )
    monkeypatch.setattr("benchmarks.cross_binding.stage_spectral_sdk_preview.read_archives",
                        lambda paths, *_: [candidate for _ in paths])
    label = "BLAS + OpenMP build · BLAS observed · cblas_dgemm"
    case = {"variantArchives": [{"label": f"{label} SDK archive", "path": path.as_posix()}]}
    row = {
        "name": label, "version": "aaaaaaaa", "implementationType": "build", "language": "Python",
        "status": "measured", "nativeCheck": "pass",
        "nativeDelta": {"metric": "Relative RMSE vs portable", "value": 0.0, "tolerance": 1e-8},
        "note": "Runtime dispatch observed from libn4m during the SDK recipe.",
    }
    scenario = {"variants": [row]}
    verify_prediction_variants(tmp_path, directory, portable, case, scenario, tmp_path, "node")
    row["nativeDelta"]["value"] = 42.0
    with pytest.raises(ValueError, match="disagree with the recorded runs"):
        verify_prediction_variants(tmp_path, directory, portable, case, scenario, tmp_path, "node")
    row["nativeDelta"]["value"] = 0.0
    case["variantArchives"][0]["path"] = "missing.n4a"
    with pytest.raises(ValueError, match="disagree with the recorded runs"):
        verify_prediction_variants(tmp_path, directory, portable, case, scenario, tmp_path, "node")
    candidate["run"]["runtime"]["build_capabilities"]["openmp"] = False
    with pytest.raises(ValueError, match="does not match the requested build"):
        verify_prediction_variants(tmp_path, directory, portable, case, scenario, tmp_path, "node")


def test_alternative_changes_only_the_tested_node():
    source = recipe()
    [run] = recipe_alternatives(source, "fit", [
        {"id": "n4m", "role": "binding", "implementation": {"call": "n4m:models.pls.pls_regression"}},
    ])
    assert run["recipe"]["pipeline"] == [
        source["pipeline"][0],
        {"id": "fit", "kind": "model", "inputs": ["spectra"], "call": "n4m:models.pls.pls_regression"},
    ]
    assert source["pipeline"][1]["call"] == "pls::plsr"
    with pytest.raises(ValueError, match="changes the tested node's inputs"):
        recipe_alternatives(source, "fit", [
            {"id": "n4m", "role": "binding", "implementation": {"inputs": ["different"]}},
        ])


def measured_run():
    return {
        "mode": "in-n4a", "role": "reference", "runtime": {"library_version": "2.8-5"},
        "recipe": recipe(),
        "outputs": [{"name": "prediction", "sample_ids": ["held-out"], "values": [2.4]}],
    }


def test_archive_keeps_observations_and_discards_fitted_state(tmp_path):
    run = {**measured_run(), "fitted_model": "unsaved"}
    directory = tmp_path / "members"
    archive_members(directory, "test-method", {"id": "test-case", "inputs": {}}, run, "R-reference")
    manifest = json.loads((directory / "manifest.json").read_bytes())
    assert {artifact["kind"] for artifact in manifest["artifacts"]} == {"dataset", "recipe", "run", "result"}
    assert manifest["entrypoints"] == []
    assert "unsaved" not in (directory / "run.json").read_text()


def test_evaluation_ids_cannot_overlap_the_fit_partition():
    case = {
        "id": "test-case",
        "inputs": {"evaluate": {"sample_ids": ["held-out"]}, "fit": {"sample_ids": ["held-out"]}},
        "runs": [measured_run()],
    }
    with pytest.raises(ValueError, match="fit/evaluation overlap"):
        verify_case(case, "fit")


def test_paired_spectra_require_the_same_axis():
    first = measured_run()
    second = measured_run()
    first["outputs"][0]["axis"] = [450, 490]
    second["outputs"][0]["axis"] = [450, 491]
    case = {
        "id": "test-case",
        "inputs": {"evaluate": {"sample_ids": ["held-out"]}, "fit": {"sample_ids": ["train"]}},
        "runs": [first, second],
    }
    with pytest.raises(ValueError, match="axes or axis units differ"):
        verify_case(case, "fit")


def test_languages_can_select_different_nodes_in_the_same_case():
    r_run = measured_run()
    javascript = measured_run()
    javascript["recipe"] = {"language": "JavaScript", "pipeline": [
        {"class": "n4m:standard_scale"}, {"class": "n4m:pls_regression"},
    ]}
    case = {
        "id": "test-case",
        "inputs": {"evaluate": {"sample_ids": ["held-out"]}, "fit": {"sample_ids": ["train"]}},
        "runs": [r_run, javascript],
    }
    verify_case(case, "fit", {"JavaScript": "1"})


def test_fold_output_identifies_fit_rows_and_rejects_retained_rows():
    fold = measured_run()
    fold["outputs"] = [
        {"name": "fold-0", "input_partition": "fit", "sample_ids": ["b", "a"], "values": [1, -1]},
    ]
    case = {
        "id": "test-fold",
        "inputs": {"evaluate": {"sample_ids": ["retained"]}, "fit": {"sample_ids": ["a", "b"]}},
        "runs": [fold],
    }
    verify_case(case, "fit")
    fold["outputs"][0]["sample_ids"][0] = "retained"
    with pytest.raises(ValueError, match="invalid 'fold-0' outputs"):
        verify_case(case, "fit")


def test_generated_calibration_rows_require_truthful_origin_and_target():
    run = measured_run()
    generated = {
        "name": "spectra", "sample_ids": ["sample:2"], "values": [[0.75]],
        "partition": "generated_calibration", "origin_ids": ["train"],
        "origin_sample_indices": [0], "y": [-1.25],
    }
    run["outputs"] = [generated]
    case = {
        "id": "test-calibration",
        "inputs": {
            "evaluate": {"sample_ids": ["held-out"]},
            "fit": {"sample_ids": ["train"], "y": [-1.25]},
        },
        "runs": [run],
    }
    verify_case(case, "fit")
    for field, corrupt in [
        ("sample_ids", ["held-out"]), ("origin_ids", ["held-out"]), ("y", [1.25]),
    ]:
        run["outputs"] = [{**generated, field: corrupt}]
        with pytest.raises(ValueError, match="invalid 'spectra' outputs"):
            verify_case(case, "fit")


def test_standalone_diagnostic_receipt_rejects_missing_reference_cases(tmp_path, monkeypatch):
    from benchmarks.cross_binding import diagnostics_live_evidence as diagnostics

    revision, portable = "a" * 40, "b" * 64
    build = {"library": {"sha256": portable}, "binary": {}}
    receipt = {"schema_version": 1, "release_sha": revision, "source_dirty": False, "source_sha256": {},
               "reference_versions": diagnostics.PINS, "native_builds": {"dev-release": build, "analysis-all": build},
               "cells": []}
    (tmp_path / diagnostics.ARTIFACT).write_text(json.dumps(receipt))
    monkeypatch.setattr(diagnostics, "source_hashes", dict)
    monkeypatch.setattr(diagnostics, "verify_artifact", lambda *_: tmp_path)

    checked, errors = diagnostics.verify(tmp_path, revision, portable, None)

    assert checked == {}
    assert errors == ["Unexpected diagnostics scenario inventory"]


def test_diagnostic_fields_keep_aggregate_shape_and_missing_values():
    left = {
        "name": "diagnostic", "kind": "diagnostic_fields", "operation": "repeatability",
        "fields": {"icc": {"dtype": "float64", "shape": [2], "values": [0.8, None]}},
    }
    run = {**measured_run(), "outputs": [left]}
    case = {"id": "test-diagnostic", "inputs": {"fit": {"sample_ids": ["one", "two", "three"]}},
            "runs": [run]}
    verify_case(case, "fit")
    right = json.loads(json.dumps(left))
    [comparison] = compare_diagnostic_outputs(left, right)
    assert comparison["status"] == "pass"
    right["fields"]["icc"]["values"][1] = 0.1
    [comparison] = compare_diagnostic_outputs(left, right)
    assert comparison["status"] == "divergence"
    right["fields"]["icc"]["shape"] = [1, 2]
    with pytest.raises(ValueError, match="different field types or dimensions"):
        compare_diagnostic_outputs(left, right)


def test_cox_risk_comparison_uses_the_same_held_out_ids():
    left = {
        "name": "diagnostic", "kind": "diagnostic_fields", "operation": "models.heads.pls_cox",
        "fields": {"linear_risk": {"dtype": "float64", "shape": [2], "values": [0.8, -0.5]}},
        "field_sample_ids": {"linear_risk": ["first", "second"]},
        "comparison_tolerance": {"risk_relative_rms": 1e-6},
    }
    right = json.loads(json.dumps(left))
    [comparison] = compare_diagnostic_outputs(left, right)
    assert comparison["metric"] == "relative_rms"
    assert comparison["measured_difference"] == 0
    right["field_sample_ids"]["linear_risk"].reverse()
    with pytest.raises(ValueError, match="different sample identities"):
        compare_diagnostic_outputs(left, right)


def test_cpp_pipeline_method_uses_the_unique_case_id():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import _verify_cpp

    method = "preprocessing.baselines.detrend"
    case = {"id": "normal-constant"}
    source = {"library_revision": "a", "native_library_sha256": "b"}
    receipt = {"sourceArchiveSha256": "source"}
    transform = {"id": "transform", "params": {"type": "constant"}, "operator": "n4m.roles.Detrend"}
    observer = {"id": "observer", "operator": "qualification_capture_spectra"}
    binding = {
        "recipe": {"language": "Python", "pipeline": [transform, observer]},
        "run": {"method": method, "scenario": "normal", "runtime": source},
        "sha256": "source", "datasetSha256": "dataset",
    }
    cpp = {
        "recipe": {"language": "Python", "pipeline": [
            {**transform, "method": method, "operator": "n4m_cpp.standalone_fit_transform"}, observer,
        ]},
        "run": {"method": method, "scenario": case["id"], "mode": "in-n4a", "role": "methods",
                "runtime": {**source, "evidence_basis": "native-cpp-pipeline-method", "implementation_language": "C++",
                            "build_profile": "dev-release", "native_probe_sha256": "c", "library_version": "1.6.0",
                            "source_archive_sha256": "source", "dataset_sha256": "dataset"}},
        "datasetSha256": "dataset",
    }

    assert _verify_cpp(method, case, binding, cpp, "a", receipt, False)["executionRoute"] == "native_c_abi"
    with pytest.raises(ValueError, match="different source, inputs or pipeline"):
        _verify_cpp(method, {"id": "normal-linear"}, binding, cpp, "a", receipt, False)



def test_cpp_selection_compares_order_and_predictions_even_with_zero_column_delta():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        external_comparisons,
    )

    recipe = {"language": "R", "pipeline": [
        {"id": "input", "kind": "input", "inputs": []},
        {"id": "model", "kind": "model", "inputs": ["input"]},
    ]}
    run = {"role": "methods", "mode": "in-n4a", "method": "selection.spa", "scenario": "test"}
    selection = {
        "name": "selected-spectra", "sample_ids": ["one"], "values": [[2.0, 3.0]],
        "selected_columns": [0, 1], "selected_feature_names": ["a", "b"],
        "selection_mask": [1, 1, 0], "selection_order": [0, 1],
    }
    prediction = {"name": "prediction", "sample_ids": ["one"], "values": [5.0]}
    binding = {
        "recipe": recipe, "run": run, "datasetSha256": "dataset",
        "dataset": {"evaluate": {"sample_ids": ["one"], "x": [[2.0, 3.0, 4.0]]}},
        "result": {"outputs": [selection, prediction]},
    }
    reference = {
        **binding, "run": {**run, "role": "reference"},
        "result": {"outputs": [{**selection, "selection_order": [1, 0]},
                               {**prediction, "values": [5.01]}]},
    }
    case = {"id": "test", "kind": "selection", "predictionTolerance": 1e-8}

    comparisons = external_comparisons(case, binding, binding, reference)
    external = comparisons["referenceComparison"]
    assert external["value"] == 0
    assert external["selectionOrderEqual"] is False
    assert external["predictionDifference"] == pytest.approx(0.01)
    assert external["status"] == "fail"
    assert comparisons["bindingComparison"]["status"] == "pass"


def test_cpp_fold_comparison_preserves_binding_order_and_reports_reference_order():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        external_comparisons,
    )

    recipe = {"language": "python", "pipeline": [
        {"id": "test", "kind": "splitter"},
        {"id": "observe", "kind": "fold_observer"},
    ]}
    run = {"role": "binding", "mode": "in-n4a", "method": "splitters.kennard_stone", "scenario": "test"}
    fold = {"name": "fold-0", "input_partition": "fit", "sample_ids": ["one", "two", "three"],
            "values": [1, 2, -1]}
    binding = {"recipe": recipe, "run": run, "datasetSha256": "dataset", "result": {"outputs": [fold]}}
    reference = {**binding, "run": {**run, "role": "reference"},
                 "result": {"outputs": [{**fold, "values": [2, 1, -1]}]}}
    case = {"id": "test", "kind": "folds"}

    comparison = external_comparisons(case, binding, binding, reference)
    assert comparison["referenceComparison"] == {"status": "pass", "value": 0, "orderDifferences": 2}
    assert comparison["bindingComparison"] == {"status": "pass", "value": 0, "orderDifferences": 0}
    assert external_comparisons(case, binding, reference, reference)["bindingComparison"] == {
        "status": "fail", "value": 0, "orderDifferences": 2,
    }


def test_cpp_spectral_comparison_checks_unrounded_axis():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        spectral_comparison,
    )

    output = {"name": "spectra", "sample_ids": ["one"], "values": [[2.0, 3.0]],
              "axis": [1000.0, 1001.0], "axis_unit": "nm"}
    binding = {**output, "raw_fitted_axis": [1000.0, 1001.0]}
    reference = {**output, "raw_fitted_axis": [1000.0, 1001.0 + 1e-12]}
    results = {"binding": {"outputs": [binding]}, "reference": {"outputs": [reference]}}
    rule = {"atol": 0.0, "rtol": 0.0}

    exact = spectral_comparison(results, "binding", "reference", "test", rule)
    assert exact["max_abs_error"] == 0
    assert exact["raw_axis_max_abs_error"] > 0
    assert exact["status"] == "fail"
    assert spectral_comparison(results, "binding", "reference", "test", rule, axis_rtol=2e-15)["status"] == "pass"


def test_cpp_prediction_pipeline_requires_attested_refit_inputs():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        _verify_cpp,
        external_comparisons,
    )

    method = "models.pls.pls_regression"
    case = {"id": "test", "kind": "prediction", "comparison": {"metric": "rmse_rel", "tolerance": 1e-8}}
    folds = {"id": "folds", "operator": "sklearn.model_selection.KFold", "params": {"n_splits": 2}}
    learner = {"id": "learner", "params": {"n_components": 1}}
    runtime = {"library_revision": "a", "native_library_sha256": "b",
               "effective_input_sha256": {"x_train": "x", "y_train": "y", "x_eval": "test"}}
    run = {"method": method, "scenario": "test", "mode": "in-n4a", "runtime": runtime}
    result = {"outputs": [{"name": "prediction", "sample_ids": ["one", "two"], "values": [[1.0], [2.0]]}]}
    binding = {
        "recipe": {"language": "Python", "pipeline": [folds, {**learner, "operator": "n4m.roles.PLSRegression"}]},
        "run": {**run, "role": "binding"}, "result": result, "sha256": "source", "datasetSha256": "dataset",
    }
    reference = {
        **binding, "run": {**run, "role": "reference"},
        "recipe": {"language": "Python", "pipeline": [folds, {
            **learner, "operator": "sklearn.cross_decomposition.PLSRegression"}]},
    }
    cpp = {
        **binding,
        "recipe": {"language": "Python", "pipeline": [folds, {
            **learner, "operator": "n4m_cpp.standalone_fit_predict", "method": method}]},
        "run": {**run, "role": "methods", "runtime": {
            **runtime, "evidence_basis": "native-cpp-pipeline-method", "implementation_language": "C++",
            "build_profile": "dev-release", "native_probe_sha256": "probe", "library_version": "1.6.0",
            "source_archive_sha256": "source", "dataset_sha256": "dataset",
        }},
    }
    receipt = {"sourceArchiveSha256": "source"}

    assert _verify_cpp(method, case, binding, cpp, "a", receipt, False)["executionRoute"] == "native_c_abi"
    comparisons = external_comparisons(case, binding, cpp, reference)
    assert comparisons["referenceComparison"]["value"] == comparisons["bindingComparison"]["value"] == 0
    cpp["run"]["runtime"]["effective_input_sha256"] = {"x_train": "another"}
    with pytest.raises(ValueError, match="different effective inputs"):
        _verify_cpp(method, case, binding, cpp, "a", receipt, False)

    cpp["run"]["runtime"]["effective_input_sha256"] = runtime.pop("effective_input_sha256")
    with pytest.raises(ValueError, match="different effective inputs"):
        _verify_cpp(method, case, binding, cpp, "a", receipt, False)
    cpp["run"]["runtime"]["input_replay"] = {"sourceArchiveSha256": receipt["sourceArchiveSha256"]}
    assert _verify_cpp(method, case, binding, cpp, "a", receipt, False)["executionRoute"] == "native_c_abi"



def test_standalone_cpp_pipeline_reference_requires_a_cpp_operator():
    method = "preprocessing.alignment.cow_align"
    recipe = {"language": "Python", "pipeline": [
        {"id": "transform", "operator": "n4m_cpp.standalone_fit_transform", "method": method},
        {"id": "capture", "operator": "qualification_capture_spectra"},
    ]}
    run = {"method": method, "mode": "in-n4a", "role": "reference", "runtime": {
        "evidence_basis": "native-cpp-pipeline-reference",
        "implementation_language": "C++",
        "build_profile": "dev-release",
        "native_probe_sha256": "a" * 64,
    }}

    assert is_cpp_pipeline_reference(recipe, run)
    recipe["pipeline"][0]["operator"] = "n4m.roles.preprocessing.alignment.cow_align"
    assert not is_cpp_pipeline_reference(recipe, run)


def test_original_fold_cpp_reference_checks_within_fold_order():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        native_comparison,
    )

    ordered = {"name": "fold-0", "input_partition": "fit", "sample_ids": ["one", "two", "three"],
               "values": [1, 2, -1]}
    changed = {**ordered, "values": [2, 1, -1]}
    case = {"kind": "folds"}
    check, _, delta = native_comparison(case, {"outputs": [ordered]}, {"outputs": [changed]})
    assert check["status"] == "fail"
    assert check["order_differences"] == 2
    assert delta == 0


def test_original_prediction_cpp_reference_measures_the_actual_error():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        native_comparison,
    )

    actual = {"name": "prediction", "sample_ids": ["holdout"], "values": [1.0]}
    expected = {**actual, "values": [1.125]}
    case = {"kind": "prediction", "comparison": {"metric": "rmse_rel"}}
    check, _, delta = native_comparison(case, {"outputs": [actual]}, {"outputs": [expected]})
    assert check["status"] == "fail"
    assert delta == pytest.approx(0.125)


def test_original_workflow_tolerance_is_scoped_to_native_scheduling_paths():
    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import native_comparison

    case = {"kind": "prediction", "comparison": {"metric": "max_abs"}}
    prediction = {"name": "prediction", "sample_ids": ["holdout"], "values": [1.0]}
    binding = {"outputs": [prediction]}
    rounded = {"outputs": [{**prediction, "values": [1.0 + 1e-14]}]}
    assert native_comparison(case, binding, rounded)[0]["status"] == "fail"
    assert native_comparison(case, binding, rounded, workflow="native-affine-compression")[0]["status"] == "fail"
    check, _, delta = native_comparison(case, binding, rounded, workflow="dag-ml-staged-selection")
    assert check["status"] == "pass" and 0 < delta <= 1e-12
    divergent = {"outputs": [{**prediction, "values": [1.0 + 1e-8]}]}
    assert native_comparison(case, binding, divergent, workflow="dag-ml-staged-selection")[0]["status"] == "fail"


def test_original_prediction_variant_keeps_its_verified_backend_tolerance():
    from benchmarks.cross_binding.pipeline_reference_checks import (
        _prediction_variant_rule,
    )

    case = {"kind": "prediction", "cppReference": {"archive": "native.n4a"}}
    rule = {"metric": "max_abs", "tolerance": 0.0}
    row = {"nativeDelta": {"metric": "Relative RMSE vs portable", "value": 2e-15, "tolerance": 1e-12}}
    assert _prediction_variant_rule(case, rule, row) == (
        {"metric": "rmse_rel", "tolerance": 1e-12}, "Relative RMSE",
    )
    assert _prediction_variant_rule({"kind": "prediction"}, rule, row) == (rule, None)


def test_r_spectral_rounding_requires_the_same_binary32_capture():
    from benchmarks.cross_binding.pipeline_reference_checks import (
        _at_archived_output_precision,
    )

    stored = {"status": "pass", "right_rounded_to_binary32": False}
    case = {"cppReference": {"sourceArchiveSha256": "source", "comparison": stored}, "spectralHostReceipt": "hosts.json"}
    runtime = {"engine": "nirs4all-r-sdk", "source_archive_sha256": "source", "input_archive_sha256": "source"}
    candidate = {"recipe": {"language": "R", "pipeline": []}, "run": {"role": "binding", "runtime": runtime}}
    row = {"nativeCheck": "pass"}
    reference, output = {}, {}
    assert _at_archived_output_precision(case, "r.n4a", candidate, row, reference, output, {"dtype": "float32"})
    assert not _at_archived_output_precision(case, "r.n4a", candidate, row, reference, output, {"dtype": "float64"})
    runtime["input_archive_sha256"] = "other"
    assert not _at_archived_output_precision(case, "r.n4a", candidate, row, reference, output, {"dtype": "float32"})


def test_encoder_host_reference_uses_the_verified_component_storage_precision():
    from benchmarks.cross_binding.pipeline_qualification import ENCODER_METHOD
    from benchmarks.cross_binding.pipeline_reference_checks import _at_archived_output_precision

    check = {"status": "pass", "right_rounded_to_binary32": False}
    case = {"cppNative": {"sourceArchiveSha256": "source", "referenceComparison": check, "bindingComparison": check},
            "spectralHostReceipt": "hosts.json", "outputKind": "component_scores"}
    runtime = {"input_archive_sha256": "source"}
    reference = {"datasetSha256": "data"}
    candidate = {**reference, "recipe": {"language": "R"},
                 "run": {"method": ENCODER_METHOD, "role": "binding", "runtime": runtime}}
    row = {"nativeCheck": "pass", "nativeDelta": {"value": 0.0}}
    output = {"name": "component_scores", "axis_unit": "component index"}
    expected = {**output, "dtype": "float32"}
    assert _at_archived_output_precision(case, "r.n4a", candidate, row, reference, output, expected)
    assert not _at_archived_output_precision(case, "r.n4a", candidate, row, reference, output,
                                             {**expected, "dtype": "float64"})
    assert not _at_archived_output_precision(case, "r.n4a", candidate,
                                             {**row, "nativeDelta": {"value": 1e-8}}, reference, output, expected)
    runtime["input_archive_sha256"] = "other"
    assert not _at_archived_output_precision(case, "r.n4a", candidate, row, reference, output, expected)


def test_press_boundary_requires_both_stock_fold_refusals():
    from benchmarks.cross_binding.diagnostic_external_boundaries import R_PRESS, difference

    message = "Invalid number of components, ncomp"
    output = {"fields": {"refused_calls": {"values": [1, 1]}}, "external_refusals": [message, message]}
    metric, value, _ = difference(R_PRESS, output, {})
    assert (metric, value) == ("External calls refused", 2)
    with pytest.raises(ValueError, match="declared input refusal"):
        difference(R_PRESS, {**output, "external_refusals": [message, "package unavailable"]}, {})
