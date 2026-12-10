"""Check parity summary construction and refusal of missing measurements."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
RESULTS = REPO / "benchmarks" / "cross_binding" / "results"


@pytest.fixture
def summary(monkeypatch, tmp_path) -> dict:
    from parity.comparator import run
    import build_landing

    methods = {
        "pcr": {"reference": {"exact": 2}, "binding": {"exact": 5}, "divergence": 0},
        "pls": {"reference": {"exact": 4}, "binding": {"exact": 7}, "divergence": 0},
    }
    monkeypatch.setattr(build_landing, "build_payload", lambda _: {
        "payload": {"generated_at": None, "method_scores": methods},
    })
    return run.build_summary(tmp_path)


def test_summary_shape(summary):
    assert "methods" in summary and "totals" in summary
    t = summary["totals"]
    assert {"methods", "reference", "binding"} <= set(t)
    assert t["methods"] == len(summary["methods"])
    for sc in summary["methods"].values():
        assert {"reference", "binding", "divergence"} <= set(sc)


def test_totals_match_per_method(summary):
    ref, bind = Counter(), Counter()
    for sc in summary["methods"].values():
        ref.update(sc["reference"])
        bind.update(sc["binding"])
    # totals are only the all-methods rollup when the summary isn't filtered
    if summary["totals"]["methods"] == len(summary["methods"]):
        assert dict(ref) == summary["totals"]["reference"]
        assert dict(bind) == summary["totals"]["binding"]


def test_generator_runs_if_csvs_present():
    if not (RESULTS / "full_matrix.csv").exists():
        pytest.skip("result CSVs not present")
    sys.path.insert(0, str(REPO / "parity" / "comparator"))
    sys.path.insert(0, str(REPO / "docs" / "_extras"))
    import run as comparator  # parity/comparator/run.py
    s = comparator.build_summary(RESULTS)
    assert s["totals"]["methods"] == len(s["methods"]) > 0
    assert "reference" in s["totals"] and "binding" in s["totals"]


def test_strict_missing_inputs_preserves_snapshot(tmp_path):
    import subprocess

    output = tmp_path / "existing.json"
    output.write_text('{"valid": true}\n')
    result = subprocess.run(
        [sys.executable, str(REPO / "parity/comparator/run.py"), "--strict",
         "--results", str(tmp_path), "--out", str(output)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 1
    assert "no parity evidence" in result.stderr
    assert output.read_text() == '{"valid": true}\n'


def test_filter_recomputes_totals(monkeypatch, tmp_path):
    from parity.comparator import run

    methods = {
        "pls": {"reference": {"exact": 1}, "binding": {"exact": 1}},
        "pcr": {"reference": {"divergent": 1}, "binding": {"error": 1}},
    }
    out = tmp_path / "filtered.json"
    monkeypatch.setattr(run, "build_summary", lambda _: {
        "methods": methods, "totals": run.totals(methods),
    })
    assert run.main(["--strict", "--method", "pls", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["totals"] == {
        "methods": 1, "reference": {"exact": 1}, "binding": {"exact": 1},
    }
