"""Verify that stack evidence preserves the published validation cohorts."""

from copy import deepcopy

import pytest

from benchmarks.cross_binding.stack_host_evidence import check_campaigns, stack_delta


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
