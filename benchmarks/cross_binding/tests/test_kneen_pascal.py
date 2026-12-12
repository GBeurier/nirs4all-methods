# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published and corrected Kneen–Annegarn Pascal listings."""

import numpy as np
import pytest

from benchmarks.cross_binding.model_references.common import SkipCell, run_case
from benchmarks.cross_binding.model_references.kneen_pascal import (
    cases,
    run_pascal,
    spectrum,
)


@pytest.mark.parametrize("corrected", [False, True])
def test_printed_width_formula_hits_an_empty_window(corrected):
    try:
        result = run_pascal(spectrum(), corrected=corrected, clamp_width=False)
    except SkipCell as error:
        pytest.skip(str(error))
    assert result.returncode == 207
    assert "Runtime error 207" in result.stderr


def test_printed_comparisons_leave_zero_background():
    try:
        result = run_pascal(spectrum(), corrected=False, clamp_width=True)
    except SkipCell as error:
        pytest.skip(str(error))
    result.check_returncode()
    np.testing.assert_array_equal(np.fromstring(result.stdout, sep=" "), np.zeros(1024))


def test_corrected_pascal_matches_native():
    cell = run_case(next(cases()))
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "within", cell
