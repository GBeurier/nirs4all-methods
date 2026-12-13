import numpy as np
import pytest

from benchmarks.cross_binding import qualify_selector_published as lane
from benchmarks.cross_binding import reference_model


@pytest.mark.parametrize(
    ("method", "field", "status"),
    [
        ("selection.cars", None, "pass"),
        ("selection.variable_select", None, "pass"),
        ("selection.wvc", None, "fail"),
        ("selection.ga", "variable_order", "fail"),
        ("selection.irf", "interval_rank", "fail"),
    ],
)
def test_only_scientific_rankings_require_order(monkeypatch, method, field, status):
    monkeypatch.setattr(lane, "TIME_REPEATS", 0)
    monkeypatch.setattr(lane, "native_fit", lambda *_: (np.array([1, 2]), {field: [1, 2]}))
    case = lane.Case(
        method, "test callable", "test role", {}, {},
        lambda *_: {"result": {"selected": [2, 1], "rank": [2, 1]}},
        traces=[("rank", field)] if field else [],
    )
    result = lane.run_case(case)
    assert result["status"] == status
    if status == "fail":
        assert not result["checks"]["ordered_ranking"]["equal"]


def test_every_selector_declares_which_outputs_are_scientific():
    for method, entry in reference_model.load()["methods"].items():
        if method.startswith("selection."):
            assert entry["selection_outputs"]
