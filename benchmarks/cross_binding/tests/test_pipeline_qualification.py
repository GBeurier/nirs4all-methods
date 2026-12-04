"""Check recipe identity and the state-free SDK archive inventory."""

import json

import pytest

from benchmarks.cross_binding.pipeline_qualification import (
    archive_members,
    compare_diagnostic_outputs,
    recipe_alternatives,
    verify_case,
)
from benchmarks.cross_binding.stage_spectral_sdk_preview import verify_prediction_pair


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

    monkeypatch.setattr("benchmarks.cross_binding.stage_spectral_sdk_preview.read_archive", read_prediction)
    case = {"id": "case", "native": "model/case/native.n4a", "reference": "model/case/reference.n4a",
            "tolerance": 0.1, "comparison": {"metric": "max_abs", "tolerance": 0.1,
                                              "value": 1.0, "max_absolute_difference": 1.0, "status": "fail"}}
    scenario = {"native": {"referenceCheck": "fail", "referenceDelta": {"value": 1.0, "tolerance": 0.1, "metric": "Wrong"}},
                "reference": {"name": "Wrong"}}
    verify_prediction_pair(tmp_path, "model", case, scenario, tmp_path, "node")
    assert scenario["reference"]["name"] == "scikit-learn"
    assert scenario["reference"]["version"] == "1.9.1"
    assert scenario["native"]["referenceDelta"]["metric"] == "Maximum absolute error"
    scenario["native"]["referenceCheck"] = "pass"
    with pytest.raises(ValueError, match="verdict or measurements do not match"):
        verify_prediction_pair(tmp_path, "model", case, scenario, tmp_path, "node")


def test_diagnostic_fields_reject_lossy_discrete_values():
    from benchmarks.cross_binding.pipeline_qualification import diagnostic_fields

    output = {"kind": "diagnostic_fields", "fields": {"labels": {"dtype": "int64", "shape": [1], "values": [1.1]}}}
    with pytest.raises(ValueError, match="exact JSON integers"):
        diagnostic_fields(output)
    output["fields"]["labels"]["values"] = [2**63]
    with pytest.raises(ValueError, match="exact JSON integers"):
        diagnostic_fields(output)


def test_alternative_changes_only_the_tested_node():
    source = recipe()
    [run] = recipe_alternatives(source, "fit", [
        {"id": "n4m", "role": "binding", "implementation": {"call": "nirs4all_pls"}},
    ])
    assert run["recipe"]["pipeline"] == [
        source["pipeline"][0],
        {"id": "fit", "kind": "model", "inputs": ["spectra"], "call": "nirs4all_pls"},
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
