"""Check the Core JS/WASM fold routes without a Core process: planning, sealing records and refusals."""

import json
import subprocess
from pathlib import Path

import pytest

from benchmarks.cross_binding import run_splitter_cohort
from benchmarks.cross_binding import run_wasm_fold_routes as routes

IDS = ["s1", "s2", "s3", "s4"]
IDENTITY = {**{key: f"{index:064x}" for index, key in enumerate(routes.IDENTITY_KEYS)},
            "dag_ml_version": "0.7.1", "methods_version": "1.6.0+abi.2.26.0", "abi_version": [2, 26, 0],
            "node": "v22.21.1", "sdk_version": "0.7.0"}
SETTINGS = {"core_revision": "c" * 40, "methods_revision": "m" * 40}
OWNER = {
    "dataset": {"fit": {"sample_ids": IDS, "groups": ["a", "a", "b", "b"]}},
    "recipe": {"pipeline": [{"params": {"n_splits": 2, "seed": 7}, "adapter": "y", "group_by": "cv_group"}]},
}
MEASURED = {"folds": [{"train": ["s3", "s4"], "test": ["s1", "s2"]}, {"train": ["s1", "s2"], "test": ["s3", "s4"]}],
            "elapsed_ms": 12.5, "observations": {"profile": "cv_refit_replay", "split_kind": "precomputed",
                                                 "fold_set_id": "folds:n4m:splitters.binned_strat_group_kfold"},
            "held_out": {"selection_metric": "rmse", "reports": []}}


@pytest.fixture(autouse=True)
def harness(monkeypatch):
    monkeypatch.setattr(routes, "harness_revision",
                        lambda: {"qualification_git_commit": "h" * 40, "qualification_source_dirty": False})


def test_the_profile_follows_the_owner_fold_design_and_each_has_its_own_route():
    assert routes.profile_of([{}]) == "holdout" and routes.profile_of([{}, {}]) == "cv"
    assert {spec["id"] for spec in routes.ROUTES.values()} == routes.ROUTE_IDS
    # DAG-ML ranks candidates by CV; the one-fold bank scores exactly one fixed candidate.
    assert len(routes.PIPELINES["cv"]["candidates"]) > 1
    assert len(routes.PIPELINES["holdout"]["candidates"]) == 1


def test_the_control_moves_one_fold_defining_parameter_and_leaves_the_case_untouched():
    params = {"n_splits": 3, "seed": 1}
    assert routes.perturbed(params) == {"n_splits": 4, "seed": 1} and params == {"n_splits": 3, "seed": 1}
    assert routes.perturbed({"test_size": 0.825})["test_size"] == pytest.approx(0.725)
    assert routes.perturbed({"test_size": 0.25, "seed": 3})["test_size"] == pytest.approx(0.35)
    with pytest.raises(ValueError, match="no fold-defining parameter"):
        routes.perturbed({"seed": 3})


def test_a_quantizing_splitter_gets_a_move_that_leaves_its_quantization_class():
    # Data Twinning rounds 1 / test_size to an integer r: +0.1 would turn 0.4 into 0.5 and keep r = 2 (an inert control).
    def quantized(size):
        return round(1 / size)

    for size in (0.25, 0.4):
        moved = routes.perturbed({"test_size": size, "seed": 0}, "splitters.split_splitter")["test_size"]
        assert quantized(moved) != quantized(size)
    assert quantized(routes.perturbed({"test_size": 0.4}, "splitters.spxy")["test_size"]) == quantized(0.5)


def test_a_sealed_run_records_the_signed_folds_recipe_seed_and_module_identity():
    run = routes.sealed_run(SETTINGS, "cv", "binned_strat_group_kfold", OWNER, MEASURED, IDENTITY)

    assert run["id"] == "core-wasm-dag-cv" and run["mode"] == "in-n4a" and run["role"] == "binding"
    assert [(row["name"], row["values"]) for row in run["outputs"]] == [
        ("fold-0", [-1, -2, 1, 2]), ("fold-1", [1, 2, -1, -2])]
    step = run["recipe"]["pipeline"][0]
    assert run["recipe"]["language"] == "JavaScript" and run["recipe"]["profile"] == run_splitter_cohort.PROFILE
    assert step["params"] == {"n_splits": 2, "seed": 7} and step["group_by"] == "cv_group"
    assert step["workflow"] == "browser_cv_refit_replay" and step["operator"] == "nirs4all.runBrowserPipeline"
    assert step["learner"] == {"pipeline": routes.PIPELINES["cv"], "seed": routes.SEED}
    runtime = run["runtime"]
    assert (runtime["sdk"], runtime["seed"], runtime["sdk_git_commit"]) == ("nirs4all-core-wasm", 91, "c" * 40)
    assert runtime["methods_revision"] == "m" * 40 and all(runtime[key] == IDENTITY[key] for key in routes.IDENTITY_KEYS)
    assert runtime["observations"] == MEASURED["observations"] and runtime["leakage_audit"]["passed"]
    assert run["metrics"] == {"elapsed_ms": 12.5, "held_out": MEASURED["held_out"]}


def test_a_group_crossing_fold_set_fails_its_audit_instead_of_being_corrected():
    crossing = {**MEASURED, "folds": [{"train": ["s2", "s4"], "test": ["s1", "s3"]},
                                      {"train": ["s1", "s3"], "test": ["s2", "s4"]}]}
    run = routes.sealed_run(SETTINGS, "cv", "binned_strat_group_kfold", OWNER, crossing, IDENTITY)
    assert run["runtime"]["leakage_audit"]["group_leaks"] > 0 and not run["runtime"]["leakage_audit"]["passed"]


def test_folds_that_do_not_partition_the_cohort_are_refused():
    short = {**MEASURED, "folds": [{"train": ["s3"], "test": ["s1", "s2"]}, MEASURED["folds"][1]]}
    with pytest.raises(ValueError, match="did not partition"):
        routes.sealed_run(SETTINGS, "cv", "binned_strat_group_kfold", OWNER, short, IDENTITY)


def fake_node(monkeypatch, payload, returncode=0):
    def run(argv, **kwargs):
        if payload is not None:
            Path(argv[-1]).write_text(json.dumps(payload))
        return subprocess.CompletedProcess(argv, returncode, "", "boom" if returncode else "")

    monkeypatch.setattr(routes.subprocess, "run", run)


def test_the_core_process_must_load_the_pinned_modules_and_return_the_cases_in_order(tmp_path, monkeypatch):
    cases = [routes.driver_case("splitters.spxy/a", "holdout", OWNER["dataset"], "spxy", {"test_size": 0.2})]
    settings = {"wasm_node": "node", "timeout": 5, "runtime": {}, "expect": {"coreWasmSha256": IDENTITY["coreWasmSha256"]}}
    payload = {"runtime": IDENTITY, "cases": [{"id": "splitters.spxy/a", "status": "ok"}]}

    fake_node(monkeypatch, payload)
    assert routes.run_driver(settings, tmp_path, "ok", cases, routes.PIPELINES)["cases"][0]["status"] == "ok"
    request = json.loads((tmp_path / "ok.request.json").read_text())
    assert request["seed"] == 91 and request["cases"][0]["splitter"] == {"method_id": "splitters.spxy", "params": {"test_size": 0.2}}

    fake_node(monkeypatch, {**payload, "runtime": {**IDENTITY, "coreWasmSha256": "0" * 64}})
    with pytest.raises(ValueError, match="not the pinned one"):
        routes.run_driver(settings, tmp_path, "identity", cases, routes.PIPELINES)
    fake_node(monkeypatch, {**payload, "cases": [{"id": "splitters.spxy/other", "status": "ok"}]})
    with pytest.raises(ValueError, match="different cases"):
        routes.run_driver(settings, tmp_path, "order", cases, routes.PIPELINES)
    fake_node(monkeypatch, None, returncode=1)
    with pytest.raises(RuntimeError, match="boom"):
        routes.run_driver(settings, tmp_path, "crash", cases, routes.PIPELINES)


def test_a_route_is_attached_to_a_staged_case_only_once(tmp_path, monkeypatch):
    def seal(results, tested_node, output, sdk, node):
        (output / "case").mkdir(parents=True)
        (output / "case" / "core-wasm-dag-cv.n4a").write_bytes(b"sealed")

    monkeypatch.setattr(run_splitter_cohort, "collect", seal)
    receipt = tmp_path / "splitters.x" / "case" / "matched-receipt.json"
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps({"type": "folds", "case": {"id": "case", "comparisons": [], "runs": [{"id": "core-wasm-dag-cv"}]}}))
    case = {"id": "case", "matchedReceipt": "splitters.x/case/matched-receipt.json"}
    run = {"id": "core-wasm-dag-cv", "mode": "in-n4a", "role": "binding", "runtime": {}}
    with pytest.raises(ValueError, match="already attached"):
        run_splitter_cohort.attach_fold_run(tmp_path, "splitters.x", case, {}, run, {}, {}, tmp_path, Path("sdk"), "node")
    assert not (receipt.parent / "core-wasm-dag-cv.n4a").exists()
