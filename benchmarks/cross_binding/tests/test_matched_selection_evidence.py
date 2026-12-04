"""Check that matched selection cases are recomputed from their archives before projection."""

from copy import deepcopy
from hashlib import sha256

import pytest

from benchmarks.cross_binding import matched_route_evidence
from benchmarks.cross_binding.matched_selection_evidence import (
    project_selection_case,
    verify_selection_case,
)
from benchmarks.cross_binding.run_selection_pipeline_qualification import (
    DISCREPANCY,
    check_projection,
    compare_runs,
    selection_output,
)
from benchmarks.cross_binding.tests.test_matched_typed_evidence import sealed

METHOD, CASE = "selection.variable_select", "variable_select_vip-small"
NAMES = [f"feature-{i:03d}" for i in range(4)]
DATASET = {
    "fit": {"sample_ids": ["f0", "f1", "f2"], "feature_names": NAMES,
            "x": [[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 0.0, 1.0], [0.5, 0.5, 2.0, 3.0]], "y": [1.0, 2.0, 3.0]},
    "evaluate": {"sample_ids": ["e0", "e1"], "feature_names": NAMES,
                 "x": [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]], "y": [1.0, 0.0]},
}
R_RUNTIME = {"sdk_version": "0.7.4", "language_version": "4.3.3", "n4m": "1.6.0+abi.2.25.0",
             "native_sha256": "b" * 64, "pls": "2.8.5", "mdatools": "0.15.0"}
SELECTOR = {"class": f"n4m:{METHOD}", "params": {"n_components": 2, "top_k": 2, "rank_method": "vip"}}
PLS = {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}


@pytest.fixture
def archives(monkeypatch):
    stored = {}
    monkeypatch.setattr(matched_route_evidence, "read_archives",
                        lambda paths, sdk, node: [deepcopy(stored[path.stem]) for path in paths])
    return stored


def outputs(columns, order, predictions, **fields):
    evaluate = DATASET["evaluate"]
    values = [[row[c] for c in columns] for row in evaluate["x"]]
    selected = selection_output(evaluate["sample_ids"], values, columns, NAMES, selection_order=order, **fields)
    return [selected, {"name": "prediction", "sample_ids": evaluate["sample_ids"], "values": predictions}]


def policy(call, library):
    source = f"{call}()\n"
    return {"call": call, "params": {"n_components": 2, "top_k": 2}, "library": library,
            "library_version": R_RUNTIME[library], "r_source": source,
            "r_source_sha256": sha256(source.encode()).hexdigest()}


def model(**fields):
    return [{"id": "input", "kind": "input", "inputs": []}, {"id": "model", "kind": "model", **fields}]


def selection_case(stored, third_party=True, third_agrees=False):
    state = {"selector_state_sha256": "c" * 64}
    plls = {"call": "pls::plsr", "library": "pls"}
    runs = [
        sealed(stored, METHOD, CASE, "r-reference", "reference", "R",
               model(entrypoint="nirs4all_controller", steps=[policy("_VipSimpls", "mdatools"), plls]), R_RUNTIME,
               outputs([1, 3], [3, 1], [1.0, 2.0]), DATASET),
        sealed(stored, METHOD, CASE, "r-methods", "methods", "R",
               model(entrypoint="nirs4all_fit_role_recipe", steps=[SELECTOR, PLS]), R_RUNTIME,
               outputs([1, 3], [3, 1], [1.0, 2.0 + 1e-15], **state), DATASET),
        sealed(stored, METHOD, CASE, "octave-dag-mex", "binding", "Octave",
               [{"id": "model", "kind": "model", "steps": [
                   {"methodId": METHOD, "params": SELECTOR["params"]}, {"methodId": "models.pls.pls_regression"}]}],
               {"dag_version": "0.7.1", "native_library_sha256": "b" * 64},
               outputs([1, 3], [3, 1], [1.0, 2.0], fitted_feature_ids=["data:x/feature-001", "data:x/feature-003"],
                       **state), DATASET),
        sealed(stored, METHOD, CASE, "core-wasm", "binding", "JavaScript",
               [{"id": "model", "kind": "model", "steps": [SELECTOR, PLS]}],
               {"sdk_version": "0.5.0", "node": "v22.21.1", "methods_version": "1.6.0", "methodsWasmSha256": "e" * 64},
               outputs([1, 3], [3, 1], [1.0, 2.0], **state), DATASET),
    ]
    if third_party:
        third_output = outputs([1, 3], [3, 1], [1.0, 2.0]) if third_agrees else outputs([0, 3], [3, 0], [1.5, 2.0])
        runs.append(sealed(stored, METHOD, CASE, "r-third-party-pls-loading-weights", DISCREPANCY, "R",
                           model(entrypoint="nirs4all_controller", steps=[policy("_VipKernel", "pls"), plls]),
                           R_RUNTIME, third_output, DATASET))
    views = [{"id": run["id"], "role": run["role"], "outputs": stored[run["id"]]["result"]["outputs"]} for run in runs]
    comparisons = [check_projection(view, DATASET) for view in views]
    for index, left in enumerate(views[1:], start=1):
        for right in views[:index]:
            gate = DISCREPANCY if DISCREPANCY in (left["role"], right["role"]) else None
            rows = compare_runs(left, right, DATASET["evaluate"]["sample_ids"])
            comparisons += [{**row, "gate": gate} if gate else row for row in rows]
    return {"id": CASE, "runs": runs, "comparisons": comparisons}


def test_selection_case_projects_bindings_against_the_r_sdk_and_the_third_party_as_a_warning(tmp_path, archives):
    verified = verify_selection_case(tmp_path, METHOD, selection_case(archives), "sdk", "node")
    scenario, item = project_selection_case(verified, METHOD, CASE)

    assert scenario["native"]["name"] == "n4m (R SDK)" and scenario["native"]["referenceCheck"] == "pass"
    assert scenario["reference"]["name"] == "mdatools"
    assert [(row["bindingRoute"], row["nativeCheck"]) for row in scenario["variants"]] == [
        ("octave", "pass"), ("js_wasm", "pass")]
    (library,) = scenario["libraries"]
    assert library["externalWarning"] and library["referenceCheck"] == "informational"
    assert library["referenceDelta"]["value"] == 2 and "differs from the reference" in library["note"]
    assert item["kind"] == "selection" and item["comparison"]["value"] == 0 and item["selectionOrderEqual"]
    assert item["predictionDifference"] == pytest.approx(1e-15)
    assert item["libraryArchives"][0]["path"].endswith("/r-third-party-pls-loading-weights.n4a")


def test_third_party_is_green_when_its_outputs_agree(tmp_path, archives):
    verified = verify_selection_case(tmp_path, METHOD, selection_case(archives, third_agrees=True), "sdk", "node")
    scenario, _ = project_selection_case(verified, METHOD, CASE)
    (library,) = scenario["libraries"]
    assert library["referenceCheck"] == "pass" and not library["externalWarning"]


def test_selection_case_rejects_a_mask_that_does_not_match_the_selected_columns(tmp_path, archives):
    case = selection_case(archives, third_party=False)
    archives["core-wasm"]["result"]["outputs"][0]["selection_mask"] = [0, 1, 1, 1]
    with pytest.raises(ValueError, match="mask or order disagree"):
        verify_selection_case(tmp_path, METHOD, case, "sdk", "node")


def test_selection_case_rejects_a_recorded_prediction_difference_the_archives_do_not_reproduce(tmp_path, archives):
    case = selection_case(archives, third_party=False)
    (row,) = (row for row in case["comparisons"] if row["id"] == "prediction:r-methods-vs-r-reference")
    row["max_absolute_difference"] = 0.0
    with pytest.raises(ValueError, match="recorded comparisons differ"):
        verify_selection_case(tmp_path, METHOD, case, "sdk", "node")


def test_selection_case_rejects_an_r_policy_whose_source_digest_differs(tmp_path, archives):
    case = selection_case(archives, third_party=False)
    archives["r-reference"]["recipe"]["pipeline"][1]["steps"][0]["r_source"] += "# edited\n"
    with pytest.raises(ValueError, match="R policy source"):
        verify_selection_case(tmp_path, METHOD, case, "sdk", "node")
