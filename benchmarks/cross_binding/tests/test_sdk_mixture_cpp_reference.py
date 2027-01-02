"""Supervised Mixup staged against n4m C++ executed in the same SDK recipe.

Without an exact stock external implementation, the canonical reference of an SDK
``sample_augmentation`` mixture is the n4m C++ role runner executed inside the same
SDK recipe. The stager pairs the binding with that sealed run only when it is the
native mixture pipeline of the same source archive, dataset, parameters and SDK.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from benchmarks.cross_binding import stage_spectral_sdk_preview
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import _project
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    CPP_REFERENCE_BASIS,
    MIXED_CALIBRATION,
    SDK_MIXTURE_CAPTURE,
)

METHOD = "augmentation.mixup.local_mixup"
SCENARIO = "joint-neighbors-2-v1"
REVISION = "e1168a37a8b0132348b8abed5f3d3f75b1e36663"
LIBRARY = "22372cac"
SDK = {"sdk": "nirs4all", "sdk_version": "1.4.15", "sdk_git_commit": "c8c44647", "python": "3.11.15",
       "numpy": "2.4.6"}
PARAMS = {"alpha": 0.65, "seed": 1, "k_neighbors": 2}
FIT_IDS = ["cal-1", "cal-2", "cal-3"]


def inputs():
    axis = [1120.0, 1122.0]
    return {"fit": {"sample_ids": FIT_IDS, "x": [[1.0, 2.0], [3.0, 4.0], [5.0, 7.0]], "y": [1.0, 2.0, 4.0],
                    "axis": axis, "axis_unit": "nm"},
            "evaluate": {"sample_ids": ["held-1"], "x": [[0.0, 1.0]], "y": [0.5], "axis": axis, "axis_unit": "nm"}}


def mixture():
    data = inputs()["fit"]
    x, y = np.asarray(data["x"]), np.asarray(data["y"])
    partners, weights = [1, 0, 1], np.asarray([0.25, 0.5, 0.75])
    return {
        "name": "spectra", "partition": MIXED_CALIBRATION, "axis": data["axis"], "axis_unit": "nm",
        "sample_ids": [f"{SCENARIO}-mixture-{i + 1}" for i in range(3)], "shape": [3, 2],
        "values": (weights[:, None] * x + (1 - weights[:, None]) * x[partners]).astype(np.float32).astype(float).tolist(),
        "parent_ids": [[FIT_IDS[i], FIT_IDS[p]] for i, p in enumerate(partners)],
        "parent_weights": [[float(w), float(1 - w)] for w in weights],
        "y": (weights * y + (1 - weights) * y[partners]).tolist(),
    }


def recipe(operator):
    return {"language": "Python", "engine": "dag-ml", "compute_dtype": "float64", "pipeline": [
        {"id": "sample-control", "operator": "sample_augmentation",
         "params": {"count": 1, "selection": "all", "variation_scope": "batch"}},
        {"id": "augmenter", "operator": operator, "method": METHOD, "params": dict(PARAMS)},
        {"id": "observer", "operator": SDK_MIXTURE_CAPTURE},
    ]}


def records():
    shared = {"library_revision": REVISION, "native_library_sha256": LIBRARY, **SDK}
    binding = {
        "run": {"method": METHOD, "scenario": SCENARIO, "role": "binding", "mode": "in-n4a",
                "runtime": {**shared, "methods_version": "1.6.0+abi.2.26.0"}},
        "recipe": recipe("n4m.roles.LocalMixup"), "result": {"outputs": [mixture()]},
        "dataset": inputs(), "datasetSha256": "dataset", "sha256": "binding-archive",
    }
    cpp_recipe = recipe(CPP_AUGMENTATION_OPERATOR)
    cpp_recipe["pipeline"][1]["library_version"] = "1.6.0+abi.2.26.0"
    cpp = {
        "run": {"method": METHOD, "scenario": SCENARIO, "role": "reference", "mode": "in-n4a", "runtime": {
            **shared, "library_version": "1.6.0+abi.2.26.0", "evidence_basis": CPP_REFERENCE_BASIS,
            "implementation_language": "C++", "build_profile": "dev-release", "native_probe_sha256": "runner",
            "source_archive_sha256": "binding-archive", "dataset_sha256": "dataset"}},
        "recipe": cpp_recipe, "result": {"outputs": [mixture()]},
        "dataset": inputs(), "datasetSha256": "dataset", "sha256": "cpp-archive",
    }
    return binding, cpp


def receipt_case():
    comparison = {"left": "python-binding", "right": "cpp-sdk-reference", "atol": 0.0, "rtol": 0.0,
                  "max_abs_error": 0.0, "max_target_error": 0.0, "max_weight_error": 0.0, "status": "pass"}
    control = {**comparison, "right": "independent-equation", "atol": 5e-7}
    return {"id": SCENARIO, "comparisons": [comparison, control], "runs": [
        {"id": "python-binding", "mode": "in-n4a", "role": "binding"},
        {"id": "cpp-sdk-reference", "mode": "in-n4a", "role": "reference"},
        {"id": "independent-equation", "mode": "out-n4a", "role": "control"},
    ]}


def stage(tmp_path, binding, cpp):
    case = receipt_case()
    opened = {(tmp_path / SCENARIO / "python-binding.n4a").resolve(): binding,
              (tmp_path / SCENARIO / "cpp-sdk-reference.n4a").resolve(): cpp}
    return stage_spectral_sdk_preview.spectral_pair(tmp_path, METHOD, case, Path("core.js"), "node", opened)


def test_the_case_is_staged_against_the_cpp_run_of_the_same_sdk_recipe(tmp_path):
    scenario, item = stage(tmp_path, *records())
    folder = f"{METHOD}/{SCENARIO}"
    assert item["reference"] == f"{folder}/cpp-sdk-reference.n4a"
    assert item["partition"] == MIXED_CALIBRATION and item["comparison"]["status"] == "pass"
    assert scenario["reference"] == {"name": "n4m", "language": "C++", "executionHost": "Python", "symbol": METHOD,
                                     "version": "1.6.0+abi.2.26.0", "status": "measured",
                                     "executionRoute": "native_c_abi"}
    receipt = item["cppReference"]
    assert receipt["archive"] == item["reference"] and receipt["sourceArchiveSha256"] == "binding-archive"
    assert receipt["comparison"]["status"] == "pass" and receipt["comparison"]["max_abs_error"] == 0.0


def test_current_sdk_mixture_matches_the_independent_call_by_ordered_parents():
    from copy import deepcopy

    from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
        external_comparisons,
    )

    binding, cpp = records()
    reference = deepcopy(cpp)
    reference["recipe"] = recipe("scipy_reference.PCG64Mixup")
    reference["recipe"]["pipeline"][0] = {"id": "sample-control", "operator": "qualification_mix_calibration"}
    reference["recipe"]["pipeline"][-1]["operator"] = "qualification_capture_mixed_calibration"
    [output] = reference["result"]["outputs"]
    output["sample_ids"] = ["mixture-1", "mixture-2", "mixture-3"]
    case = {"id": SCENARIO, "kind": "spectra", "partition": MIXED_CALIBRATION, "tolerance": 5e-7}
    comparison = external_comparisons(case, binding, cpp, reference)["referenceComparison"]
    assert comparison["status"] == "pass" and comparison["max_abs_error"] == 0
    output["parent_ids"].reverse()
    with pytest.raises(ValueError, match="different parent_ids"):
        external_comparisons(case, binding, cpp, reference)


def _other_source(cpp):
    cpp["run"]["runtime"]["source_archive_sha256"] = "another-archive"


def _other_seed(cpp):
    cpp["recipe"]["pipeline"][1]["params"]["seed"] = 2


def _other_sdk(cpp):
    cpp["run"]["runtime"]["sdk_git_commit"] = "another-sdk"


def _other_dataset(cpp):
    cpp["datasetSha256"] = "another-dataset"


def _python_reference(cpp):
    cpp["recipe"]["pipeline"][1]["operator"] = "n4m.roles.LocalMixup"


def _other_build(cpp):
    cpp["run"]["runtime"]["native_library_sha256"] = "another-library"


@pytest.mark.parametrize("mutate", [_other_source, _other_seed, _other_sdk, _other_dataset, _python_reference,
                                    _other_build])
def test_a_cpp_run_of_another_source_recipe_sdk_or_build_is_refused(tmp_path, mutate):
    binding, cpp = records()
    mutate(cpp)
    with pytest.raises(ValueError, match="C\\+\\+ run|incompatible"):
        stage(tmp_path, binding, cpp)


def test_other_lineage_in_the_cpp_run_is_refused(tmp_path):
    binding, cpp = records()
    cpp["result"]["outputs"][0]["parent_ids"][0] = ["cal-1", "cal-3"]
    with pytest.raises(ValueError):
        stage(tmp_path, binding, cpp)


def test_only_a_supervised_mixture_may_name_a_cpp_sdk_reference(tmp_path):
    binding, cpp = records()
    for record in (binding, cpp):
        del record["result"]["outputs"][0]["partition"]
    with pytest.raises(ValueError, match="only supervised mixtures"):
        stage(tmp_path, binding, cpp)


def test_the_site_keeps_no_scientific_control_for_a_case_staged_with_its_cpp_reference(tmp_path):
    binding, cpp = records()
    scenario, item = stage(tmp_path, binding, cpp)
    case = copy.deepcopy(item)
    _project(METHOD, case, scenario, binding, cpp, REVISION)
    assert "scientificControl" not in case
    assert case["reference"] == item["cppReference"]["archive"]
    assert case["comparison"] == {"metric": "Max absolute spectral difference", "value": 0.0, "status": "pass"}


def test_the_runner_mixes_the_calibration_rows_of_the_sdk_run(monkeypatch):
    from benchmarks.cross_binding import sdk_mixture_route as route

    data = inputs()
    x = np.asarray(data["fit"]["x"], dtype=np.float64)
    y = np.asarray(data["fit"]["y"], dtype=np.float64)[:, None]
    partners, weights = np.asarray([1, 0, 1]), np.full((3, 1), 0.5)
    answer = {"X": (x + x[partners]) / 2, "Y": (y + y[partners]) / 2, "partner_indices": partners, "primary_weights": weights}
    seen = []

    def run(steps, dataset, *, engine, random_state):
        fold, model = steps
        assert fold == 0 and engine == "dag-ml" and random_state == 0
        fit = dataset["fit"]
        model.fit(np.array(fit["x"]), np.array(fit["y"]), sample_ids=fit["sample_ids"])
        return None, {"sdk_execution": {"entry_point": "nirs4all.run"}}, 0.0

    monkeypatch.setattr(route.python_sdk, "dataset", lambda name, arrays: arrays)
    monkeypatch.setattr(route.python_sdk, "one_fold", lambda dataset: 0)
    monkeypatch.setattr(route.python_sdk, "run", run)
    monkeypatch.setattr(route, "runner_lineage", lambda *args: seen.append(args) or answer)
    output, receipt, _, calls = route.sdk_mixture(SCENARIO, data, recipe(CPP_AUGMENTATION_OPERATOR), native_runner={"executable": "runner"})
    [(runner, method, params, rows, targets)] = seen
    assert (runner, method, params) == ({"executable": "runner"}, METHOD, PARAMS)
    assert np.array_equal(rows, x) and np.array_equal(targets, y)
    assert calls[0]["params"] == {**PARAMS, "return_lineage": True}
    assert output["parent_ids"] == [["cal-1", "cal-2"], ["cal-2", "cal-1"], ["cal-3", "cal-2"]]
    assert receipt["sdk_execution"]["entry_point"] == "nirs4all.run"
