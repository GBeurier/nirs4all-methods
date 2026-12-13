# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live stock-package qualification of the deterministic selector primaries."""

import pytest

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding import selector_published_campaign as campaign
from benchmarks.cross_binding.selector_references.deterministic import cases


def stock_cases():
    for cell in cases(lane):
        if (cell.data_seed, cell.shape) == (100, (40, 30)):
            yield pytest.param(cell, id=cell.id)


@pytest.mark.parametrize("cell", list(stock_cases()))
def test_deterministic_published_primary(cell, monkeypatch):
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
    assert result["n_draw_records"] == 0
    assert result["outputs"]["reference"].keys() == {
        "selected",
        *(name for name, _ in cell.traces),
    }


def test_deterministic_campaign_keeps_measured_current_references(monkeypatch):
    primary = {"id": "published", "implementation": "Published WVC", "language": "R"}
    monkeypatch.setattr(
        campaign.reference_model,
        "declaration",
        lambda method: {
            "primary": primary,
            "secondaries": [],
        },
    )
    cell = {
        "id": "deterministic",
        "method": "selection.wvc",
        "reference": "plsVarSel::WVC_pls",
        "reference_id": primary["id"],
        "deterministic": True,
        "uses_draws": False,
        "data": {"seed": 100, "shape": [40, 30]},
        "parameters": {"top_k": 2},
        "status": "pass",
        "outputs": {"native": {"selected": [1, 3]}, "reference": {"selected": [1, 3]}},
        "timing": {"native_ms": [0.1, 0.3, 0.2], "reference_ms": [1.0, 3.0, 2.0]},
    }
    artifact = {
        "cells": [cell],
        "source_revision": "0" * 40,
        "host": {},
        "native_version": "test",
        "time_repeats": 3,
        "tolerance": {"atol": lane.ATOL, "rtol": lane.RTOL},
    }
    [(key, group)] = campaign.scopes(artifact).items()
    case = campaign.case(key, group, artifact)
    native, reference = case["runs"]["cli"]
    assert native["elapsed_ms"] == 0.2
    assert reference["elapsed_ms"] == 2.0
    assert "random stream" not in native["timing_scope"]
    assert reference["reference_id"] == primary["id"]
    assert case["comparisons"][0]["status"] == "pass"

    for status in ("error", "skipped"):
        assert not campaign.scopes({**artifact, "cells": [{**cell, "status": status}]})
    failed = {**cell, "status": "fail",
              "outputs": {**cell["outputs"], "reference": {"selected": [2, 4]}}}
    [(key, group)] = campaign.scopes({**artifact, "cells": [failed]}).items()
    assert campaign.case(key, group, artifact)["comparisons"][0]["status"] == "fail"
    assert not campaign.scopes(
        {**artifact, "cells": [{**cell, "reference_id": "unqualified"}]}
    )
