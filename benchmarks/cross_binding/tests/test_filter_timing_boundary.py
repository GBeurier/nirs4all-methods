# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify the frozen column filter reference and its clock boundary."""

import numpy as np
import pytest

pytest.importorskip("n4m")
pytest.importorskip("nirs4all")

from benchmarks.cross_binding.remeasure_filter_timings import (
    operator_clock,
    sample_receipt,
)
from benchmarks.cross_binding.run_selector_qualification import column_filter_support


def test_column_support_ignores_constant_columns_and_retains_input_order():
    x = np.array([[4, 1, 0], [4, 2, 1], [4, 3, 0], [4, 4, 1]], dtype=np.float64)
    target = np.arange(1, 5, dtype=np.float64)[:, None]
    np.testing.assert_array_equal(
        column_filter_support("filters.correlation", x, target, 0.9),
        [False, True, False],
    )
    np.testing.assert_array_equal(
        column_filter_support("filters.variance", x, target, 0.1),
        [False, True, True],
    )


def test_reference_clock_rejects_an_unaligned_target():
    from benchmarks.cross_binding import run_selector_qualification as selection

    fit = {"x": [[0, 7], [1, 7], [2, 7]], "y": [[2], [3], [4]]}
    x = np.asarray(fit["x"], dtype=np.float64)
    y = np.asarray(fit["y"], dtype=np.float64)
    with operator_clock("filters.correlation", "reference", fit) as durations:
        selection.column_filter_support("filters.correlation", x, y, 0.5)
    assert len(durations) == 1
    with (
        pytest.raises(ValueError, match="different effective SDK inputs"),
        operator_clock("filters.correlation", "reference", fit),
    ):
        selection.column_filter_support("filters.correlation", x, y[::-1], 0.5)


def test_sample_receipt_keeps_warmups_outside_the_median():
    trials = {
        "native": [(None, value) for value in (90, 80, 70, 2, 7, 3)],
        "reference": [(None, value) for value in (900, 800, 700, 20, 70, 30)],
    }
    receipt = sample_receipt(trials, "Same prepared work")
    assert receipt["samples"] == 3
    assert receipt["native_ms"] == 3 and receipt["reference_ms"] == 30
    assert receipt["clock_samples"]["native"]["warmup_ms"] == [90, 80, 70]
