"""Check the matched selection cohort's inputs, profiles and route comparisons."""

import copy

import numpy as np
import pytest

from benchmarks.cross_binding import run_selection_pipeline_qualification as cohort
from benchmarks.cross_binding.qualify_registry_selectors import cases


def test_correlated_calibration_rows_are_the_registry_selector_rows():
    registry = {case.seed: case.inputs for case in cases()}
    for label, seed, rows, features, held_out, kind in cohort.DESIGNS:
        if kind != "correlated":
            continue
        dataset = cohort.materialize(label, seed, rows, features, held_out, kind)
        assert np.array_equal(dataset["fit"]["x"], registry[seed]["X"])
        assert np.array_equal(dataset["fit"]["y"], registry[seed]["Y"].ravel())
        assert len(dataset["evaluate"]["x"]) == held_out
        assert not set(dataset["fit"]["sample_ids"]) & set(
            dataset["evaluate"]["sample_ids"]
        )


def test_profiles_are_deterministic_with_contiguous_validation_folds():
    for name in cohort.DETERMINISTIC:
        method, params, policy, source = cohort.selector_profile(name)
        assert method.startswith("selection.") and "selected <-" in source
        assert (
            params["n_components"]
            == policy["params"]["n_components"]
            == cohort.COMPONENTS
        )
        uses_folds = "candidate_sse" in source or "test_sets" in source
        assert ("cv" in params) == uses_folds, name
    with pytest.raises(ValueError, match="external draws"):
        cohort.selector_profile("ga_select")


def route(identifier, columns, order, predictions, state="a" * 64):
    features = [f"feature-{i:03d}" for i in range(6)]
    ids = ["s1", "s2"]
    values = [[float(10 * row + column) for column in columns] for row in range(2)]
    selection = cohort.selection_output(
        ids,
        values,
        columns,
        features,
        selection_order=order,
        selector_state_sha256=state,
    )
    return {
        "id": identifier,
        "outputs": [
            selection,
            {"name": "prediction", "sample_ids": ids, "values": predictions},
        ],
    }


def verdicts(left, right):
    return {
        row["kind"]: row["passed"]
        for row in cohort.compare_runs(left, right, ["s1", "s2"])
    }


def test_route_comparison_separates_membership_order_state_and_prediction():
    base = route("a", [1, 3, 4], [3, 1, 4], [0.5, -0.25])
    assert all(verdicts(route("b", [1, 3, 4], [3, 1, 4], [0.5, -0.25]), base).values())
    reordered = verdicts(route("b", [1, 3, 4], [1, 3, 4], [0.5, -0.25]), base)
    assert reordered["selection"] and not reordered["selection_order"]
    changed = verdicts(route("b", [1, 3, 5], [3, 1, 5], [0.5, -0.25], "b" * 64), base)
    assert not changed["selection"] and not changed["n4me_state"]
    shifted = verdicts(route("b", [1, 3, 4], [3, 1, 4], [0.5, -0.25 + 2e-8]), base)
    assert shifted["selection"] and not shifted["prediction"]


def test_projection_must_copy_the_selected_held_out_columns():
    dataset = {
        "evaluate": {
            "sample_ids": ["s1", "s2"],
            "x": [
                [float(10 * row + column) for column in range(6)] for row in range(2)
            ],
        }
    }
    run = route("a", [1, 3, 4], [3, 1, 4], [0.5, -0.25])
    assert cohort.check_projection(run, dataset)["passed"]
    tampered = copy.deepcopy(run)
    tampered["outputs"][0]["values"][1][2] = np.nextafter(14.0, 15.0)
    assert not cohort.check_projection(tampered, dataset)["passed"]
    unordered = copy.deepcopy(run)
    unordered["outputs"][0]["selected_columns"] = [3, 1, 4]
    assert not cohort.check_projection(unordered, dataset)["passed"]
