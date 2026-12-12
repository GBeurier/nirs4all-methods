# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live qualification of biPLS, iPLS and siPLS against the authors' iToolbox."""

import pytest

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding.selector_references import itoolbox


def itoolbox_cases():
    for cell in itoolbox.cases(lane):
        if (cell.data_seed, cell.shape) == (100, (40, 30)) and cell.deterministic:
            yield pytest.param(cell, id=cell.id)


@pytest.mark.parametrize("cell", list(itoolbox_cases()))
def test_itoolbox_primary(cell, monkeypatch):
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


def test_equal_intervals_follow_the_itoolbox_partition():
    # 20 columns in 6 intervals: N = 3 and two left over, given to the first two.
    assert itoolbox.equal_intervals(20, 6) == [
        (0, 4),
        (4, 4),
        (8, 3),
        (11, 3),
        (14, 3),
        (17, 3),
    ]
    assert itoolbox.equal_intervals(12, 4) == [(0, 3), (3, 3), (6, 3), (9, 3)]


def test_pinned_sources_cover_every_called_file():
    assert set(itoolbox.PINNED) == {
        "ipls.m",
        "bipls.m",
        "sipls.m",
        "sub_iplsreverse.m",
        "sub_pls_val.m",
        "sub_pls.m",
        "sub_pls_pre.m",
    }
