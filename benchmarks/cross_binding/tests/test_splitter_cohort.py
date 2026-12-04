"""Check the matched splitter cohort protocol without running SDK hosts."""

import numpy as np
import pytest

from benchmarks.cross_binding.run_splitter_cohort import (
    METHODS,
    R_CODES,
    cohort_cases,
    leakage_audit,
    plan_routes,
)


def test_kennard_stone_test_fraction_keeps_the_fixture_training_count():
    for case, fixture in zip(
        cohort_cases("kennard_stone"),
        [3, 38] * 3 + [3, 18] * 3 + [3, 7] * 3,
        strict=True,
    ):
        rows = len(case.x)
        assert rows - int(np.ceil(case.params["test_size"] * rows)) == fixture


def test_native_split_routes_accept_two_targets_and_the_dag_learner_uses_one():
    cases = list(cohort_cases("spxy_g_fold"))
    two = [case for case in cases if case.y.shape[1] == 2]
    one = [case for case in cases if case.label.endswith("-target0")]
    assert len(two) == len(one) == 6
    assert [route["id"] for route in plan_routes("spxy_g_fold", two[0])] == [
        "python-sdk-methods",
        "python-sdk-reference",
        "r-sdk-native-split",
    ]
    assert [route["id"] for route in plan_routes("spxy_g_fold", one[0])] == [
        "python-sdk-methods",
        "python-sdk-reference",
        "r-sdk-native-split",
        "r-sdk-dag-cv",
    ]
    np.testing.assert_array_equal(one[0].y, two[0].y[:, :1])


@pytest.mark.parametrize(
    "method", ["spxy_g_fold", "binned_strat_group_kfold", "kbins_stratified"]
)
def test_r_enum_codes_follow_the_catalog_choice_order(method):
    choices = METHODS[method]._enum_choices
    for name, codes in R_CODES.items():
        if name in choices:
            assert [codes[choice] for choice in choices[name]] == list(
                range(len(choices[name]))
            )


def test_leakage_audit_rejects_group_crossing_and_incomplete_validation():
    ids = ["a", "b", "c", "d"]
    inputs = {"fit": {"sample_ids": ids, "groups": [1, 1, 2, 2]}}

    def fold(values):
        return {"sample_ids": ids, "values": values}

    clean = [fold([1, 2, -1, -2]), fold([-1, -2, 1, 2])]
    assert leakage_audit("binned_strat_group_kfold", inputs, clean)["passed"]
    crossing = [fold([1, -1, 2, -2]), fold([-1, 1, -2, 2])]
    audit = leakage_audit("binned_strat_group_kfold", inputs, crossing)
    assert audit["group_leaks"] == 4 and not audit["passed"]
    assert not leakage_audit("binned_strat_group_kfold", inputs, clean[:1])["passed"]
