"""Precision of the stock reference when the two archives use different dtypes."""

import pytest

from benchmarks.cross_binding import reference_adoption as contract

TOLERANCE = 5e-7
VALUES = [[0.5, 1.25], [2.0, 0.0625]]  # exact in binary32


def output(values, dtype):
    return {"name": "spectra", "dtype": dtype, "axis": [4000.0, 4100.0], "axis_unit": "cm-1", "sample_ids": ["a", "b"],
            "shape": [2, 2], "values": values}


def test_a_dtype_pair_with_no_rounding_rule_is_refused():
    one = {"outputs": [output(VALUES, "float64")]}
    two = {"outputs": [output(VALUES, "float32")]}
    with pytest.raises(ValueError, match="no rounding rule"):
        contract.difference(one, two)
    assert contract.difference(two, two)["right_rounded_to_binary32"] is False
    assert contract.difference(two, one)["right_rounded_to_binary32"] is True


def test_binary64_rows_are_compared_at_the_binary32_storage_and_nothing_wider():
    stored = [[0.30000001192092896, 1.0]]
    exact = {"outputs": [{**output(stored, "float32"), "shape": [1, 2], "sample_ids": ["a"]}]}
    nearby = {"outputs": [{**output([[0.3, 1.0]], "float64"), "shape": [1, 2], "sample_ids": ["a"]}]}
    measured = contract.difference(exact, nearby)
    assert measured["max_abs_difference"] == 0.0 and measured["max_abs_difference_binary64"] == pytest.approx(1.19e-8, rel=1e-2)
    far = {"outputs": [{**output([[0.3 + 1e-6, 1.0]], "float64"), "shape": [1, 2], "sample_ids": ["a"]}]}
    assert contract.difference(exact, far)["max_abs_difference"] > TOLERANCE
