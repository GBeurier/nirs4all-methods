# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify splitter timing receipt details that protect method comparisons."""

import pytest

from benchmarks.cross_binding.remeasure_splitter_timings import (
    canonical_folds,
    group_partition,
    kennard_stone_compute_clock,
)


def test_kennard_stone_subtracts_forced_gc_per_observation():
    stock = {"warmup_ms": [20, 40, 60], "samples_ms": [100, 204, 301]}
    source = {
        "clock_samples": {"reference": stock},
        "reference_ms": 204,
        "reference_forced_gc_warmup_ms": [17, 38, 59],
        "reference_forced_gc_ms": [90, 177, 299],
    }

    measured = kennard_stone_compute_clock(source)

    assert measured["reference_ms"] == 10
    assert measured["clock_samples"]["reference"] == {
        "warmup_ms": [3, 2, 1],
        "samples_ms": [10, 27, 2],
    }
    assert measured["reference_stock_call"] == {**stock, "median_ms": 204}


def test_fold_capture_checks_complete_membership_and_order():
    ids = ["a", "b", "c", "d"]
    [result] = canonical_folds([([3, 1], [2, 0])], ids)
    assert result["values"] == [-2, 2, -1, 1]
    with pytest.raises(ValueError, match="does not partition"):
        canonical_folds([([3, 1], [1, 0])], ids)


def test_sdk_group_check_accepts_only_equivalent_partitions():
    expected = group_partition([100, 127, 100, 162])
    assert group_partition([0, 1, 0, 2]) == expected
    assert group_partition([0, 0, 1, 2]) != expected
