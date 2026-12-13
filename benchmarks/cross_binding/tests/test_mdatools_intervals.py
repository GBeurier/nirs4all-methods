# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Exercise full paths and early stopping through the stock mdatools selector."""

import pytest

from benchmarks.cross_binding.model_references.common import run_case
from benchmarks.cross_binding.selector_references.mdatools_ipls import cases


@pytest.mark.parametrize(
    "case",
    [case for case in cases() if case.scenario.startswith("seed100-40x30-")],
    ids=lambda case: case.id,
)
def test_mdatools_interval_search(case, monkeypatch):
    from benchmarks.cross_binding.selector_references.mdatools_ipls import lane

    monkeypatch.setattr(lane, "TIME_REPEATS", 0)
    cell = run_case(case)
    if cell["status"] == "skipped":
        pytest.skip(cell["reason"])
    assert cell["status"] == "within", cell
