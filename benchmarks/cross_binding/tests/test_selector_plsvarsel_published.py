# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live qualification of shaving, T2-PLS and thresholded WVC against R plsVarSel."""

import pytest

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.selector_references import plsvarsel_selectors


def plsvarsel_cases():
    for cell in plsvarsel_selectors.cases(lane):
        if (cell.data_seed, cell.shape) == (100, (40, 30)):
            yield pytest.param(cell, id=cell.id)


@pytest.mark.parametrize("cell", list(plsvarsel_cases()))
def test_plsvarsel_primary(cell, monkeypatch):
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
    # The random CV segments and the T2 split are replayed; given fold_ids
    # and thresholded WVC draw nothing.
    random = cell.method == "selection.t2" or "fold_ids" not in cell.params
    random &= cell.method != "selection.wvc_threshold"
    assert (result["n_draw_records"] > 0) == random
