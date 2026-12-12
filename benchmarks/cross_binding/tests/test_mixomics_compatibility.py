# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Held-out mixOmics predictions with exhaustion and missing responses."""

import pytest

from benchmarks.cross_binding.model_references.common import run_case
from benchmarks.cross_binding.model_references.missing_nipals import (
    mixomics_compatibility_case,
)


@pytest.mark.parametrize(
    "case",
    [
        mixomics_compatibility_case(2, 2, True, short=True),
        mixomics_compatibility_case(1, 2, True, missing_y=True),
        mixomics_compatibility_case(2, 3, False, missing_y=True),
    ],
    ids=lambda case: case.id,
)
def test_mixomics_compatibility(case):
    cell = run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "within", cell
