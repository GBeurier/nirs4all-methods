"""Check the matched splitter cohort protocol without running SDK hosts."""

import json
from dataclasses import replace

import numpy as np
import pytest
from sklearn.model_selection import StratifiedShuffleSplit

from benchmarks.cross_binding.qualify_registry_splitters import sklearn_kbins
from benchmarks.cross_binding.run_splitter_cohort import (
    METHODS,
    R_CODES,
    attach_fold_rows,
    cohort_cases,
    leakage_audit,
    plan_routes,
)
from benchmarks.cross_binding.run_splitter_qualification import (
    has_external_reference,
    twinning_holdout,
    twinning_reference_supported,
)


def test_kbins_reference_preserves_linear_quantile_strata():
    x = np.arange(34).reshape(-1, 2)
    y = np.exp(np.arange(len(x)) / 5).reshape(-1, 1)
    boundaries = np.quantile(y[:, 0], [1 / 3, 2 / 3], method="linear")
    strata = np.searchsorted(boundaries, y[:, 0], side="right")
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=73)
    expected = next(splitter.split(x, strata))
    actual = sklearn_kbins(x, y, "quantile", 73, quantile_method="linear")
    for partition, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(partition, reference)


def test_twinning_is_the_reference_only_for_the_holdouts_it_supports():
    x = np.arange(48.0).reshape(-1, 1)
    # ceil(0.25 * 48) = 12 rows is twin(r = 4); 15 rows (test_size 0.3) is no ceil(48 / r).
    assert twinning_reference_supported(x, 0.25)
    assert not twinning_reference_supported(x, 0.3)
    assert not twinning_reference_supported(np.ones((48, 2)), 0.25)
    with pytest.raises(ValueError, match="no reference"):
        twinning_holdout(x, 0.3, start=0)
    case = next(cohort_cases("split_splitter"))
    unsupported = replace(case, params={**case.params, "test_size": 0.3})
    assert not has_external_reference("split_splitter", unsupported)
    roles = [route["role"] for route in plan_routes("split_splitter", unsupported, r=False)]
    assert roles == ["binding"]
    assert has_external_reference("split_splitter", case)
    assert "reference" in [route["role"] for route in plan_routes("split_splitter", case, r=False)]


def test_refused_fold_host_leaves_the_staged_case_unchanged(tmp_path, monkeypatch):
    method = "splitters.kennard_stone"
    receipt = tmp_path / method / "case" / "matched-receipt.json"
    original = {"type": "folds", "case": {"id": "case", "runs": [], "comparisons": []}}
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(original))
    archive = tmp_path / "host.n4a"
    archive.write_bytes(b"staged host archive")
    case = {"id": "case", "matchedReceipt": str(receipt.relative_to(tmp_path))}
    scenario = {"variants": []}

    def refuse(*_args):
        assert (receipt.parent / "host.n4a").is_file()
        raise ValueError("the DAG-ML source is not an exact clean commit")

    monkeypatch.setattr("benchmarks.cross_binding.run_splitter_cohort.verify_fold_case", refuse)
    with pytest.raises(ValueError, match="the DAG-ML source is not an exact clean commit"):
        attach_fold_rows(
            tmp_path, method, case, scenario,
            [({"id": "host", "archive": "case/host.n4a"}, {}, archive)], tmp_path, "node",
        )
    assert list(receipt.parent.iterdir()) == [receipt]
    assert json.loads(receipt.read_text()) == original
    assert "variantArchives" not in case
    assert scenario == {"variants": []}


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


def test_cpp_splitter_passes_sdk_targets_and_recoded_groups(monkeypatch):
    from benchmarks.cross_binding import run_splitter_qualification as qualification

    x = np.arange(6).reshape(3, 2)
    y = np.array([[1.0], [4.0], [2.0]])
    verified = [30, -10, 30]
    sdk_groups = np.array([0, 1, 0])
    splitter = qualification.CppMethodsSplitter(
        "splitters.spxy_g_fold", {}, {}, qualification.splitter_input_sha256(x),
        qualification.splitter_input_sha256(y), qualification.splitter_group_sha256(verified),
    )

    def run(_runner, request):
        assert request["inputs"]["groups"] == sdk_groups.tolist()
        assert request["inputs"]["Y"] == qualification.mat(y)
        return {"folds": [[[2, 0], [1]]]}

    monkeypatch.setattr(qualification, "run_role_request", run)
    (train, test), = splitter.split(x, y, sdk_groups)
    assert train.tolist() == [2, 0]
    assert test.tolist() == [1]
    with pytest.raises(ValueError, match="different calibration group IDs"):
        list(splitter.split(x, y, np.array([0, 1, 1])))
    with pytest.raises(ValueError, match="different calibration inputs"):
        list(splitter.split(x, y[::-1], sdk_groups))
