"""Check that typed matched cohorts are recomputed from their archives before projection."""

from copy import deepcopy
from hashlib import sha256
from struct import pack

import pytest

from benchmarks.cross_binding import (
    matched_route_evidence,
    matched_typed_evidence,
    stage_spectral_sdk_preview,
)
from benchmarks.cross_binding.matched_typed_evidence import (
    FOLD_PROFILE,
    compare,
    dag_audit,
    dag_output,
    fit_scope_audit,
    fold_comparison,
    is_generated_control,
    matched_comparison,
    project_fold_case,
    project_generated_case,
    verify_fold_case,
    verify_generated_case,
)

DATASET = "d" * 64
IDS = ["s1", "s2", "s3", "s4"]
PYTHON = {"sdk": "nirs4all", "sdk_version": "1.4.15", "engine": "legacy", "python": "3.11.15",
          "methods_version": "1.6.0", "native_library_sha256": "a" * 64, "numpy": "2.4.6"}
R = {"sdk_version": "0.9.0", "R": "4.5.1", "n4m_r_version": "1.6.0", "native_sha256": "b" * 64}
R_WASM = {"sdk": "nirs4all-core-wasm", "sdk_version": "0.7.0", "node": "v22.21.1", "dag_ml_version": "0.7.1",
          "methods_version": "1.6.0+abi.2.26.0", "methodsWasmSha256": "c" * 64}


def test_weight_attestation_detects_a_changed_weight_order():
    primary = {"sha256": "a" * 64, "recipe": {"fit_influence": {"mode": "equal_sample_influence"}},
               "run": {"runtime": PYTHON}}
    digest = sha256(pack("<2d", 1.0, 0.5)).hexdigest()
    host = {"dataset": {"fit": {"sample_ids": ["s1", "s2"]}},
            "recipe": {"fit_inputs": {"sample_weight": [1.0, 0.5]}},
            "run": {"runtime": {
                "weight_refit_replay": {**PYTHON, "archive_sha256": primary["sha256"], "sample_weight_sha256": digest},
                "fit_input_raw_f64le_sha256": {"sample_weight": digest},
            }}}
    matched_route_evidence._verify_refit_weights("example", host, primary)
    host["recipe"]["fit_inputs"]["sample_weight"].reverse()
    with pytest.raises(ValueError, match="sealed weights differ"):
        matched_route_evidence._verify_refit_weights("example", host, primary)


@pytest.fixture
def archives(monkeypatch):
    stored = {}

    def read(paths, sdk, node, wires=None):
        return [deepcopy(stored[path.stem]) for path in paths]

    monkeypatch.setattr(matched_route_evidence, "read_archives", read)
    return stored


def sealed(stored, method, case_id, run_id, role, language, pipeline, runtime, outputs, dataset, **recipe):
    stored[run_id] = {
        "dataset": dataset, "datasetSha256": DATASET, "sha256": f"{run_id}-sha",
        "recipe": {"language": language, "pipeline": pipeline, **recipe},
        "run": {"method": method, "scenario": case_id, "mode": "in-n4a", "role": role, "runtime": runtime},
        "result": {"outputs": outputs},
    }
    return {"id": run_id, "mode": "in-n4a", "role": role, "runtime": runtime, "archive": f"{case_id}/{run_id}.n4a"}


# Fold membership


FOLD_METHOD, FOLD_CASE = "splitters.kennard_stone", "normal-4x2-train2"
OWNER_FOLD = [{"name": "fold_1", "input_partition": "fit", "sample_ids": IDS, "values": [1, -1, 2, -2]}]


def fold_case(stored):
    dataset = {"fit": {"sample_ids": IDS}}
    audit = {"leakage_audit": {"passed": True}}
    profile = {"profile": FOLD_PROFILE, "comparison_scope": "matched"}
    sorted_fold = [{**OWNER_FOLD[0], "values": [1, -1, 2, -2]}]
    reference_fold = [{**OWNER_FOLD[0], "values": [2, -2, 1, -1]}]
    runs = [
        sealed(stored, FOLD_METHOD, FOLD_CASE, "python-sdk-methods", "binding", "Python",
               [{"operator": "n4m.roles.KennardStone"}], {**PYTHON, **audit}, OWNER_FOLD, dataset, **profile),
        sealed(stored, FOLD_METHOD, FOLD_CASE, "python-sdk-reference", "reference", "Python",
               [{"operator": "prospectr.kenStone"}],
               {**PYTHON, **audit, "reference_kind": "third_party", "reference_profile": "prospectr-v1",
                "reference_versions": {"prospectr": "0.2.7"}}, reference_fold, dataset, **profile),
        sealed(stored, FOLD_METHOD, FOLD_CASE, "r-sdk-native-split", "binding", "R",
               [{"operator": "nirs4all::nirs4all_native_split", "workflow": "native_split"}],
               {**R, **audit, "observations": []}, OWNER_FOLD, dataset, **profile),
        sealed(stored, FOLD_METHOD, FOLD_CASE, "r-sdk-dag-cv", "binding", "R",
               [{"operator": "nirs4all::nirs4all_dag_cv_refit_predict", "workflow": "dag_cv_refit_predict"}],
               {**R, **audit, "observations": {"split_kind": "kfold", "fold_set_id": "fs-1"}},
               sorted_fold, dataset, **profile),
    ]
    by_id = {run["id"]: run for run in runs}
    comparisons = [fold_comparison(by_id[run_id], {"outputs": OWNER_FOLD},
                                   {"outputs": stored[run_id]["result"]["outputs"],
                                    "runtime": stored[run_id]["run"]["runtime"]})
                   for run_id in ("python-sdk-reference", "r-sdk-dag-cv", "r-sdk-native-split")]
    return {"id": FOLD_CASE, "runs": runs, "comparisons": comparisons}


def test_fold_case_is_recomputed_and_projected_with_membership_only_routes_last(tmp_path, archives):
    verified = verify_fold_case(tmp_path, FOLD_METHOD, fold_case(archives), "sdk", "node")
    scenario, item = project_fold_case(verified, FOLD_METHOD, FOLD_CASE)

    assert item["kind"] == "folds" and item["comparison"]["value"] == 0 and item["orderDifferences"] == 4
    assert scenario["reference"]["name"] == "prospectr" and scenario["native"]["referenceCheck"] == "pass"
    names = [row["name"] for row in scenario["variants"]]
    assert names == ["R SDK native split", "R SDK DAG-ML CV fold set"]
    native, dag = scenario["variants"]
    assert dag["nativeDelta"]["metric"] == "Different fold memberships vs Python SDK"
    assert "fs-1 (kfold)" in dag["note"] and "learner predictions are not compared" in dag["note"]
    assert native["nativeDelta"] == {"metric": "Different fold ranks vs Python SDK", "value": 0, "tolerance": 0}
    assert [link["path"] for link in item["variantArchives"]] == [
        f"{FOLD_METHOD}/{FOLD_CASE}/r-sdk-native-split.n4a", f"{FOLD_METHOD}/{FOLD_CASE}/r-sdk-dag-cv.n4a"]


def test_fold_case_rejects_a_recorded_count_that_the_archives_do_not_reproduce(tmp_path, archives):
    case = fold_case(archives)
    case["comparisons"][1]["order_differences"] = 1
    with pytest.raises(ValueError, match="recorded fold comparison differs"):
        verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node")


def test_fold_case_requires_the_membership_only_route_to_be_the_dag_workflow(tmp_path, archives):
    case = fold_case(archives)
    archives["r-sdk-native-split"]["recipe"]["pipeline"][0]["workflow"] = "dag_cv_refit_predict"
    with pytest.raises(ValueError, match="membership-only DAG route"):
        verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node")


# Generated calibration rows


AUG_METHOD, AUG_CASE = "augmentation.noise.gaussian_noise", "small-seed1"
AXIS = [1000.0, 1002.0]
GENERATED_DATASET = {
    "fit": {"sample_ids": IDS, "y": [1.0, 2.0, 3.0, 4.0], "axis": AXIS, "x": [[0.0, 1.0]] * 4},
    "evaluate": {"sample_ids": ["e1"], "axis": AXIS, "x": [[0.5, 0.5]]},
}
ROWS = [[0.25, 0.5], [0.125, 1.0], [1.5, 2.0], [0.75, 4.0]]


def generated(values):
    return {"name": "spectra", "partition": "generated_calibration", "axis": AXIS, "axis_unit": "nm",
            "sample_ids": [f"{sample}#0" for sample in IDS], "shape": [4, 2], "values": values,
            "origin_ids": IDS, "origin_sample_indices": [0, 1, 2, 3], "y": [1.0, 2.0, 3.0, 4.0]}


def generated_case(stored):
    owner, reference = generated(ROWS), generated([[value + 1e-9 for value in row] for row in ROWS])
    r_output = {"origin_ids": IDS, "y": owner["y"], "axis": AXIS, "values": ROWS}
    observations = {"fitted_augmentations": 1, "predict_ids": ["e1"], "predict_feature_names": ["1000", "1002"],
                    "predict_values": [[0.5, 0.5]]}
    r_runtime = {**R, "observations": observations, "fit_scope_audit": fit_scope_audit(
        GENERATED_DATASET, r_output, observations)}
    augmenter = [{"id": "augmenter", "operator": "n4m.roles.GaussianNoise"}]
    runs = [
        sealed(stored, AUG_METHOD, AUG_CASE, "python-sdk-methods", "binding", "Python", augmenter, PYTHON,
               [owner], GENERATED_DATASET),
        sealed(stored, AUG_METHOD, AUG_CASE, "python-sdk-reference", "reference", "Python",
               [{"id": "augmenter", "operator": "numpy.random.Generator.normal"}], PYTHON,
               [reference], GENERATED_DATASET),
        sealed(stored, AUG_METHOD, AUG_CASE, "r-sdk-fit", "binding", "r",
               [{"operator": "nirs4all::nirs4all_fit", "workflow": "fit_predict"}], r_runtime,
               [r_output], GENERATED_DATASET),
    ]
    comparisons = [
        compare(owner, reference, "Owner Python SDK vs NumPy reference", 5e-7, record_failure=True),
        {**matched_comparison(owner, r_output), "fit_scope_audit": True},
    ]
    return {"id": AUG_CASE, "runs": runs, "comparisons": comparisons}


def fold_scope_control(stored):
    node = {"workflow": "dag_cv_refit_predict", "operator": "nirs4all::nirs4all_dag_cv_refit_predict",
            "folds": 2, "r_kind": "gaussian_noise", "r_values": [0.1], "seed": 7}
    folds = [{"train_ids": IDS[2:], "validation_ids": IDS[:2], "dag_oof": [1.0, 2.0], "fold_local": [1.0, 2.0],
              "no_augmentation": [1.5, 2.0], "pre_split_augmentation": [1.0, 2.5]},
             {"train_ids": IDS[:2], "validation_ids": IDS[2:], "dag_oof": [3.0, 4.0], "fold_local": [3.0, 4.0],
              "no_augmentation": [3.0, 4.0], "pre_split_augmentation": [3.0, 4.0]}]
    observations = {"folds": folds, "oof_sample_ids": IDS, "fit_cv_result_count": 2,
                    "augmentation_wire": [{"kind": "model", "params": {"augmentations": [
                        {"kind": "gaussian_noise", "params": 0.1, "seed": 7}]}}]}
    audit = dag_audit(GENERATED_DATASET, node, observations)
    control_store = {}
    run = sealed(control_store, AUG_METHOD, AUG_CASE, "r-sdk-dag-cv", "binding", "r", [node],
                 {**R, "observations": observations, "fit_scope_audit": audit},
                 [dag_output(GENERATED_DATASET, observations)], GENERATED_DATASET)
    stored.update(control_store)
    row = {"name": "R SDK DAG-ML CV fold-scope control", "route": "r-sdk-dag-cv", "atol": 0.0, **audit,
           "status": "pass" if audit["passed"] else "fail"}
    return {"id": AUG_CASE, "runs": [run], "comparisons": [row]}


def test_generated_case_projects_host_rows_and_keeps_the_fold_scope_control_separate(tmp_path, archives):
    case, control = generated_case(archives), fold_scope_control(archives)
    assert not is_generated_control(case) and is_generated_control(control)
    verified = verify_generated_case(tmp_path, AUG_METHOD, case, "sdk", "node", ((tmp_path, control),))
    scenario, item = project_generated_case(verified, AUG_METHOD, AUG_CASE)

    assert item["kind"] == "spectra" and item["partition"] == "generated_calibration"
    assert item["comparison"]["value"] == pytest.approx(1e-9) and item["tolerance"] == 5e-7
    (row,) = scenario["variants"]
    assert row["name"] == "R SDK training-only augmentation" and row["nativeDelta"]["value"] == 0
    assert [operand["id"] for operand in item["directControls"]["operands"]] == ["r-sdk-dag-cv"]
    assert "fold-scope controls 1/1 pass" in scenario["native"]["note"]
    assert [link["path"] for link in item["variantArchives"]] == [f"{AUG_METHOD}/{AUG_CASE}/r-sdk-fit.n4a"]


def test_generated_case_rejects_a_control_whose_audit_was_not_recorded_from_its_observations(tmp_path, archives):
    case, control = generated_case(archives), fold_scope_control(archives)
    archives["r-sdk-dag-cv"]["run"]["runtime"]["observations"]["folds"][0]["fold_local"] = [1.0, 2.5]
    control["runs"][0]["runtime"] = archives["r-sdk-dag-cv"]["run"]["runtime"]
    with pytest.raises(ValueError, match="fold-scope control must be the archived DAG-ML CV output|audit differs"):
        verify_generated_case(tmp_path, AUG_METHOD, case, "sdk", "node", ((tmp_path, control),))


# Host attachment


def test_a_host_receipt_naming_another_recording_of_the_case_is_not_attached(tmp_path, monkeypatch):
    case = {"id": "c", "runs": [{"id": "wasm", "mode": "in-n4a", "archive": "c/wasm.n4a"},
                                {"id": "python", "mode": "in-n4a", "archive": "c/python.n4a"}]}
    monkeypatch.setattr(stage_spectral_sdk_preview, "_archive_sha", lambda path: f"{path.stem}-now")
    monkeypatch.setattr(stage_spectral_sdk_preview, "verify_matched_case",
                        lambda directory, method, case, sdk, node, hosts, replays: {"hosts": hosts})
    current = {"id": "c", "comparisons": [{"right_archive_sha256": "wasm-now"},
                                          {"left_archive_sha256": "python-now"}]}
    earlier = {"id": "c", "comparisons": [{"right_archive_sha256": "wasm-now"},
                                          {"left_archive_sha256": "python-before"}]}
    hosts = {"wasm-now": [(tmp_path / "a", "m", current), (tmp_path / "b", "m", earlier)],
             "python-now": [(tmp_path / "a", "m", current)]}
    source = stage_spectral_sdk_preview.verify_matched_source(
        (tmp_path, "m", case, None, "routes"), hosts, {}, "sdk", "node")

    assert source["hosts"] == [(tmp_path / "a", current)]
    assert source["other_recording_hosts"] == [f"{tmp_path / 'b'}#c"]


def test_core_wasm_routes_project_as_ordered_js_wasm_bindings(tmp_path, archives):
    case = fold_case(archives)
    wasm = {**R_WASM, "observations": {"split_kind": "precomputed", "fold_set_id": "folds:n4m:splitters.kennard_stone"}}
    case["runs"].append(sealed(archives, FOLD_METHOD, FOLD_CASE, "core-wasm-dag-holdout", "binding", "JavaScript",
                               [{"operator": "nirs4all.runBrowserHoldout", "workflow": "browser_holdout_refit_replay"}],
                               {**wasm, "leakage_audit": {"passed": True}}, OWNER_FOLD, {"fit": {"sample_ids": IDS}},
                               profile=FOLD_PROFILE, comparison_scope="matched"))
    run = {"id": "core-wasm-dag-holdout", "role": "binding"}
    row = fold_comparison(run, {"outputs": OWNER_FOLD}, {"outputs": OWNER_FOLD, "runtime": wasm})
    assert row["order_required"] and row["name"] == "Owner Methods vs Core JS/WASM SDK DAG-ML holdout" and row["passed"]
    case["comparisons"].append(row)

    scenario, item = project_fold_case(verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node"), FOLD_METHOD, FOLD_CASE)
    (variant,) = (variant for variant in scenario["variants"] if variant["bindingRoute"] == "js_wasm")
    assert (variant["language"], variant["name"], variant["nativeCheck"]) == ("JavaScript", "Core JS/WASM SDK DAG-ML holdout", "pass")
    assert variant["nativeDelta"] == {"metric": "Different fold ranks vs Python SDK", "value": 0, "tolerance": 0}
    assert "Methods WASM sha256 cccccccccccc" in variant["note"] and "folds:n4m:splitters.kennard_stone (precomputed)" in variant["note"]
    # The ordered Core route precedes the membership-only DAG-ML fold contract of the R SDK.
    assert [link["path"].rsplit("/", 1)[1] for link in item["variantArchives"]] == [
        "r-sdk-native-split.n4a", "core-wasm-dag-holdout.n4a", "r-sdk-dag-cv.n4a"]

    # A Core route that reorders the validated rows is a recorded failure, not a membership-only pass.
    reordered = [{**OWNER_FOLD[0], "values": [2, -2, 1, -1]}]
    row = fold_comparison(run, {"outputs": OWNER_FOLD}, {"outputs": reordered, "runtime": wasm})
    assert row["membership_differences"] == 0 and row["order_differences"] == 4 and not row["passed"]


def test_core_wasm_route_cannot_claim_the_membership_only_dag_workflow(tmp_path, archives):
    case = fold_case(archives)
    wasm = {**R_WASM, "leakage_audit": {"passed": True}}
    case["runs"].append(sealed(archives, FOLD_METHOD, FOLD_CASE, "core-wasm-dag-cv", "binding", "JavaScript",
                               [{"operator": "nirs4all.runBrowserPipeline", "workflow": "dag_cv_refit_predict"}], wasm,
                               OWNER_FOLD, {"fit": {"sample_ids": IDS}}, profile=FOLD_PROFILE, comparison_scope="matched"))
    case["comparisons"].append(fold_comparison({"id": "core-wasm-dag-cv", "role": "binding"}, {"outputs": OWNER_FOLD},
                                               {"outputs": OWNER_FOLD, "runtime": wasm}))
    with pytest.raises(ValueError, match="membership-only DAG route"):
        verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node")


# Core Rust and GNU Octave DAG-ML SDK fold routes (owner-wire archives audited by fold_host_evidence)


RUST_RUNTIME = {"sdk": "nirs4all-core-rust", "language": "Rust", "core_git_commit": "4" * 40, "methods_version": "1.6.0+abi.2.26.0",
                "native_library_sha256": "e" * 64, "harness_source_sha256": "f" * 64,
                "observations": {"fold_set_id": f"folds:n4m:{FOLD_METHOD}", "partition_mode": "partition"}}
OCTAVE_RUNTIME = {"sdk": "dag-ml-octave", "language": "GNU Octave", "octave_version": "GNU Octave, version 10.3.0",
                  "dag_cli_version": "dag-ml-cli 0.7.1", "dag_source_commit": "5" * 40, "methods_version": "1.6.0+abi.2.26.0",
                  "native_library_sha256": "e" * 64, "procedure_mex_sha256": "9" * 64,
                  "observations": {"fold_set_id": f"folds:n4m:{FOLD_METHOD}", "split_kind": "precomputed"}}
SDK_ROUTES = (("rust-core-linked-fold-sdk", "Rust", "core_rust_methods_split_pipeline", "linked", "nirs4all-core.sdk-fold-qualification"),
              ("rust-core-dynamic-fold-sdk", "Rust", "core_rust_methods_split_pipeline", "dynamic", "nirs4all-core.sdk-fold-qualification"),
              ("octave-dag-fold-sdk", "Octave", "dag_cv_refit_predict", None, "dag-ml.host-fold-qualification"))


def add_sdk_routes(stored, case, outputs=None, only=None):
    """Seal the three SDK fold routes under their owner wires and add them, with their recorded comparisons, to a case."""
    audit = {"leakage_audit": {"passed": True}}
    for route, language, workflow, linkage, wire in SDK_ROUTES:
        if only and route not in only:
            continue
        base = OCTAVE_RUNTIME if language == "Octave" else RUST_RUNTIME
        runtime = {**base, **audit, **({"methods_runtime_linkage": linkage} if linkage else {})}
        node = {"operator": "dagml octave_methods_fold_set -> n4m.procedure" if linkage is None
                else "nirs4all::methods_split::run", "workflow": workflow,
                **({"methods_runtime_linkage": linkage} if linkage else {})}
        row = sealed(stored, FOLD_METHOD, FOLD_CASE, route, "binding", language, [node], runtime, outputs or OWNER_FOLD,
                     {"fit": {"sample_ids": IDS}}, profile=FOLD_PROFILE, comparison_scope="matched")
        stored[route]["wire"] = row["wire"] = wire
        case["runs"].append(row)
        case["comparisons"].append(fold_comparison({"id": route, "role": "binding"}, {"outputs": OWNER_FOLD},
                                                   {"outputs": outputs or OWNER_FOLD, "runtime": runtime}))


@pytest.fixture
def audited(monkeypatch):
    """The host audit itself is covered by test_fold_host_evidence; here the case-level wiring is under test."""
    seen = []
    monkeypatch.setattr(matched_typed_evidence, "verify_fold_host",
                        lambda label, host, run, record, owner, method: seen.append(host.route))
    return seen


def test_core_rust_and_octave_sdk_routes_are_audited_compared_in_order_and_projected_by_binding(tmp_path, archives, audited):
    case = fold_case(archives)
    add_sdk_routes(archives, case)
    assert all(row["order_required"] and row["passed"] for row in case["comparisons"] if row["route"].endswith("-fold-sdk"))
    scenario, item = project_fold_case(verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node"), FOLD_METHOD, FOLD_CASE)

    assert audited == [route[0] for route in SDK_ROUTES]
    names = {row["bindingRoute"]: row for row in scenario["variants"]}
    assert set(names) == {"r", "js_wasm", "rust_linked", "rust_dynamic", "octave"} - {"js_wasm"}
    assert names["rust_linked"]["name"] == "Core Rust SDK DAG-ML fold set (linked)"
    assert names["rust_dynamic"]["name"] == "Core Rust SDK DAG-ML fold set (dynamic)"
    assert names["octave"]["name"] == "GNU Octave DAG-ML SDK CV fold set"
    for route in ("rust_linked", "rust_dynamic", "octave"):
        assert names[route]["nativeCheck"] == "pass"
        assert names[route]["nativeDelta"] == {"metric": "Different fold ranks vs Python SDK", "value": 0, "tolerance": 0}
        assert f"folds:n4m:{FOLD_METHOD}" in names[route]["note"]
    assert "Core Rust" not in names["octave"]["note"] and "GNU Octave" in names["octave"]["note"]
    # The membership-only R DAG-ML contract stays last; the ordered routes keep the receipt order before it.
    assert [link["path"].rsplit("/", 1)[1] for link in item["variantArchives"]] == [
        "r-sdk-native-split.n4a", "rust-core-linked-fold-sdk.n4a", "rust-core-dynamic-fold-sdk.n4a",
        "octave-dag-fold-sdk.n4a", "r-sdk-dag-cv.n4a"]


def test_octave_dag_cv_is_compared_in_order_and_only_the_r_route_is_membership_only(tmp_path, archives, audited):
    reordered = [{**OWNER_FOLD[0], "values": [2, -2, 1, -1]}]
    case = fold_case(archives)
    add_sdk_routes(archives, case, outputs=reordered, only={"octave-dag-fold-sdk"})
    octave = case["comparisons"][-1]
    assert octave["order_required"] and octave["membership_differences"] == 0 and octave["order_differences"] == 4
    assert not octave["passed"]
    # The R DAG-ML CV route with the same workflow name keeps its membership-only comparison.
    (r_dag,) = (row for row in case["comparisons"] if row["route"] == "r-sdk-dag-cv")
    assert not r_dag["order_required"] and r_dag["passed"]
    assert verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node")


def test_a_non_r_route_cannot_use_the_membership_only_dag_workflow_and_unregistered_sdk_routes_are_refused(
        tmp_path, archives, audited):
    case = fold_case(archives)
    add_sdk_routes(archives, case, only={"rust-core-linked-fold-sdk"})
    archives["rust-core-linked-fold-sdk"]["recipe"]["pipeline"][0]["workflow"] = "dag_cv_refit_predict"
    with pytest.raises(ValueError, match="membership-only DAG route"):
        verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node")

    case = fold_case(archives)
    add_sdk_routes(archives, case, only={"rust-core-linked-fold-sdk"})
    archives["rust-core-linked-fold-sdk"]["recipe"]["pipeline"][0]["workflow"] = "core_rust_methods_split_pipeline"
    other = next(run for run in case["runs"] if run["id"] == "rust-core-linked-fold-sdk")
    other["id"], other["archive"] = "rust-unregistered", f"{FOLD_CASE}/rust-unregistered.n4a"
    case["comparisons"][-1]["route"] = "rust-unregistered"
    archives["rust-unregistered"] = archives.pop("rust-core-linked-fold-sdk")
    with pytest.raises(ValueError, match="registered SDK host route"):
        verify_fold_case(tmp_path, FOLD_METHOD, case, "sdk", "node")
