import json

import pytest
from large_data import ratio, speed_table


def row(native, reference, note=""):
    arms = {
        name: {"status": status, "cpu_s": seconds}
        for name, (status, seconds) in {"native": native, "reference": reference}.items()
    }
    arms["reference"] |= {"package": "pls", "version": "2.8"}
    return {"n": 5000, "p": 200, "note": note, **arms}


@pytest.mark.parametrize(
    ("native", "reference", "expected"),
    [
        (("ok", 0.0042), ("ok", 0.0126), "×3"),
        (("ok", 2.0), ("ok", 1.0), "×0.5"),
        (("ok", 1.0), ("ok", 1.26), "×1.3"),
        (("ok", 0.01), ("ok", 15.0), "×2,000"),
        (("ok", 0.001), ("ok", 0.004), "both too short to compare"),
        (("ok", 1.0), ("timeout", None), "more than ×20"),
        (("timeout", None), ("ok", 1.0), "less than ×0.05"),
        (("timeout", None), ("timeout", None), None),
        (("ok", 1.0), ("unavailable", None), None),
    ],
)
def test_ratio(native, reference, expected):
    assert ratio(row(native, reference), 20) == expected


def test_speed_table_gives_no_time(tmp_path):
    path = tmp_path / "large.json"
    assert speed_table("a", path) == ""
    path = tmp_path / "results.json"
    measured = {"5000x200": row(("ok", 1.25), ("ok", 2.5), "Three folds.")}
    unmatched = {"5000x200": row(("ok", 1.0), ("unavailable", None))}
    data = {"schema": "nirs4all-methods.large-data.v1", "limit_s": 20, "methods": {"a": measured, "b": unmatched}}
    path.write_text(json.dumps(data))
    table = speed_table("a", path)
    assert "| 5,000 samples × 200 variables | pls 2.8 | ×2 | Three folds. |" in table
    assert "1.25" not in table
    assert speed_table("b", path) == ""
