# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live qualification of Interval Random Frog against libPLS 1.95 irf.m."""

import pytest

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.selector_references import libpls_irf


def irf_cases():
    for cell in libpls_irf.cases(lane):
        if (cell.data_seed, cell.shape) == (100, (40, 30)):
            yield pytest.param(cell, id=cell.id)


def test_profiles_keep_ten_windows():
    assert libpls_irf.profile(libpls_irf.PROFILES[1], 13)["window_size"] == 4
    assert libpls_irf.profile(libpls_irf.PROFILES[0], 6) is None


@pytest.mark.parametrize("cell", list(irf_cases()))
def test_irf_primary(cell, monkeypatch):
    if lane.shutil.which(lane.OCTAVE) is None:
        pytest.skip(f"Octave executable absent: {lane.OCTAVE}")
    monkeypatch.syspath_prepend(str(lane.REPO / "bindings/python/src"))
    monkeypatch.setenv(
        "N4M_LIB_PATH",
        lane.os.environ.get("N4M_LIB_PATH")
        or str(lane.REPO / "build/dev-release/cpp/src/libn4m.so"),
    )
    result = lane.run_case(cell)
    assert result["status"] == "pass", result
    assert result["outputs"]["reference"].keys() == {
        "selected",
        *(native for _, native in cell.traces),
    }
    # randperm(p), then randn and rand per iteration (and randperm(k) on growth).
    assert result["n_draw_records"] >= 1 + 2 * cell.params["n_iterations"]
