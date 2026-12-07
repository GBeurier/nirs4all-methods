"""Verify that stack evidence preserves the published validation cohorts."""

import json
from copy import deepcopy
from zipfile import ZipFile

import numpy as np
import pytest

from benchmarks.cross_binding import run_archived_stack_dag
from benchmarks.cross_binding.run_archived_stack_wasm import plan_for
from benchmarks.cross_binding.stack_host_evidence import (
    LINEAR,
    MOMENT,
    check_campaigns,
    stack_delta,
    stack_recordings,
)


def plan(calibration, prediction):
    a, b = calibration
    return {
        "prediction_sample_ids": prediction,
        "response_names": ["y"],
        "request": {
            "outer_folds": {
                "sample_ids": calibration,
                "folds": [
                    {"train_sample_ids": [a], "validation_sample_ids": [b]},
                    {"train_sample_ids": [b], "validation_sample_ids": [a]},
                ],
            }
        },
    }


def record():
    return {
        "dataset": {
            "fit": {"sample_ids": ["one", "two"]},
            "evaluate": {"sample_ids": ["three"]},
        },
        "recipe": {"dag_campaigns": [plan(["one", "two"], ["three"])]},
        "result": {
            "outputs": [
                {"name": "prediction", "sample_ids": ["three"], "values": [[2.0]]}
            ]
        },
    }


def test_campaign_rejects_held_out_rows_in_a_calibration_fold():
    evidence = record()
    check_campaigns(evidence)
    evidence["recipe"]["dag_campaigns"][0]["request"]["outer_folds"]["folds"][0][
        "train_sample_ids"
    ].append("three")
    with pytest.raises(ValueError, match="do not partition calibration"):
        check_campaigns(evidence)


def test_stack_delta_requires_the_same_sample_ids():
    original = record()
    alternative = deepcopy(original)
    alternative["result"]["outputs"][0]["values"] = [[2.25]]
    assert stack_delta(alternative, original) == 0.25
    alternative["result"]["outputs"][0]["sample_ids"] = ["other"]
    with pytest.raises(ValueError, match="coordinates differ"):
        stack_delta(alternative, original)


def test_same_stack_case_id_resolves_to_each_methods_schedule(tmp_path):
    case = "default-single-response-sdk-v1"
    expected = {}
    for method, folder in (
        (MOMENT, tmp_path / case),
        (LINEAR, tmp_path / LINEAR / case),
    ):
        folder = folder / case
        folder.mkdir(parents=True)
        path = folder / "dag-stack-octave.n4a"
        with ZipFile(path, "w") as archive:
            archive.writestr(
                "run.json", json.dumps({"method": method, "scenario": case})
            )
        expected[method] = path
    schedules = stack_recordings([tmp_path])
    assert plan_for(schedules, MOMENT, case) == expected[MOMENT]
    assert plan_for(schedules, LINEAR, case) == expected[LINEAR]


def test_sealing_creates_a_directory_per_method(tmp_path, monkeypatch):
    def collect(bundle, node, output, sdk, node_binary):
        assert output.parent.is_dir()
        output.mkdir()

    monkeypatch.setattr(run_archived_stack_dag, "collect", collect)
    monkeypatch.setattr(
        run_archived_stack_dag, "read_archives", lambda paths, *_: paths
    )
    run = {"id": "dag-stack-octave", "recipe": {"pipeline": [{"id": "learner"}]}}
    row = {"id": "shared-case", "runs": [run]}
    archives = run_archived_stack_dag.seal_stack_rows(
        [(LINEAR, row), (MOMENT, row)], tmp_path / "ready", "", "node"
    )
    assert len(set(archives)) == 2
    assert all(archive.parent.parent.is_dir() for archive in archives)


def test_ridge_stack_replays_validation_predictions_as_well_as_refit(
    tmp_path, monkeypatch
):
    evidence = record()
    evidence["run"] = {"method": LINEAR}
    evidence["recipe"]["pipeline"] = [
        {"operator": "sklearn.model_selection.KFold", "params": {"n_splits": 2}},
        {"operator": "n4m.ensemble.LinearRidgeStackRegressor", "params": {}},
    ]
    evidence["dataset"]["fit"].update(x=[[1.0], [3.0]], y=[[1.0], [3.0]])
    evidence["dataset"]["evaluate"].update(x=[[2.0]])
    evidence["result"]["outputs"].insert(
        0,
        {
            "name": "oof_prediction",
            "input_partition": "fit",
            "sample_ids": ["one", "two"],
            "values": [[1.0], [3.0]],
        },
    )
    training = []

    def run_stack(
        cli,
        dag,
        adapter,
        branch,
        folder,
        x,
        y,
        ids,
        query,
        target_names,
        method,
        params,
    ):
        training.append(ids)
        return np.zeros((len(ids), 1)), np.asarray(query), {}

    monkeypatch.setattr(run_archived_stack_dag, "execute_stack", run_stack)
    outputs, schedules, deltas = run_archived_stack_dag.evaluate(
        None, None, None, None, tmp_path, evidence, 0
    )
    assert outputs == evidence["result"]["outputs"]
    assert training == [["two"], ["one"], ["one", "two"]]
    assert [schedule["prediction_sample_ids"] for schedule in schedules] == [
        ["one"],
        ["two"],
        ["three"],
    ]
    assert deltas == {"oof_prediction": 0.0, "prediction": 0.0}
