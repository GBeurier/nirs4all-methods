"""Integrity checks for the exact bytes that back the published numerical claims."""
import hashlib
from pathlib import Path

import pytest

from comparison_site import _stage_arrays


def test_referenced_array_digest_and_path(tmp_path: Path):
    run, site = tmp_path / "run", tmp_path / "site"
    (run / "arrays").mkdir(parents=True)
    site.mkdir()
    raw = b"frozen input"
    sha = hashlib.sha256(raw).hexdigest()
    item = {"sha256": sha, "shape": [1], "path": f"arrays/{sha}.npy"}
    evidence = {"cells": [{"scenario": {"inputs": {"train": item}}, "operands": {}}]}
    src = run / item["path"]
    src.write_bytes(raw)
    _stage_arrays(evidence, run, site)
    assert (site / item["path"]).read_bytes() == raw
    src.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        _stage_arrays(evidence, run, site)
    item["path"] = "../sample"
    with pytest.raises(ValueError, match="Invalid content-addressed"):
        _stage_arrays(evidence, run, site)


def test_sibling_receipts_must_match_revision(tmp_path: Path):
    import json
    from comparison_site import load_qualification

    base = {"release_sha": "a" * 40, "source_dirty": False}
    predict = tmp_path / "predict-evidence-v1.json"
    predict.write_text(json.dumps(base))
    (tmp_path / "family-evidence-v1.json").write_text(json.dumps(dict(base, release_sha="b" * 40)))
    with pytest.raises(ValueError, match="different source provenance"):
        load_qualification(predict)


def test_scientific_replay_keeps_axis_separate():
    from comparison_families import add_family_evidence
    view = {"methods": [{"id": "test", "scenarios": []}], "scenarioCount": 0}
    compare = {"rtol": 1e-8, "atol": 0, "max_absolute_delta": 0.0, "status": "pass"}
    cell = {"method": "test", "scenario": {"id": "case", "inputs": {"X": {"shape": [2, 5]}}},
            "operands": {"frozen_external": {"symbol": "photobiology::A2T", "versions": {"photobiology": ["1.0"]}},
                         "python_roles": {"version": "2.0"}}, "status": "fail",
            "comparisons": [compare, dict(compare, output="axis", status="divergence", max_absolute_delta=0.1)]}
    add_family_evidence(view, {"schema_version": 1, "cells": [cell]})
    case = view["methods"][0]["scenarios"][0]
    assert case["reference"]["version"] == "1.0"
    assert [r["referenceDelta"]["value"] for r in case["variants"]] == [0, 0.1]
    assert [r["status"] for r in case["variants"]] == ["pass", "divergence"]
    assert "native" not in case
