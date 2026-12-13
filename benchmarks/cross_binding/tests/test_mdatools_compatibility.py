# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published mdatools limits, output conventions and interval searches."""

import pytest

from benchmarks.cross_binding.model_references.common import run_case
from benchmarks.cross_binding.model_references.diagnostics import (
    pls_diagnostics_cases,
    pls_monitoring_cases,
)


@pytest.mark.parametrize(
    "case",
    [*pls_diagnostics_cases(), *pls_monitoring_cases()],
    ids=lambda case: case.id,
)
def test_mdatools_diagnostics_and_monitoring(case):
    cell = run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "within", cell
    assert cell["reference_versions"]["mdatools"] == "0.15.0"
