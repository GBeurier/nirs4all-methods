# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live qualification of SPA against both stock outputs of the authors' spa.m."""

import pytest

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.selector_references import spa


def spa_cases():
    for cell in spa.cases(lane):
        if (cell.data_seed, cell.shape) == (100, (40, 30)) and cell.deterministic:
            yield pytest.param(cell, id=cell.id)


@pytest.mark.parametrize("cell", list(spa_cases()))
def test_spa_primary(cell, monkeypatch):
    if lane.shutil.which(lane.OCTAVE) is None:
        pytest.skip(f"Octave executable absent: {lane.OCTAVE}")
    monkeypatch.syspath_prepend(str(lane.REPO / "bindings/python/src"))
    monkeypatch.setenv(
        "N4M_LIB_PATH",
        lane.os.environ.get("N4M_LIB_PATH")
        or str(lane.REPO / "build/dev-release/cpp/src/libn4m.so"),
    )
    result = lane.run_case(cell)
    if result["status"] == "skipped":
        pytest.skip(result["reason"])
    assert result["status"] == "pass", result
    assert result["outputs"]["reference"].keys() == {
        "selected",
        *(name for name, _ in cell.traces),
    }
