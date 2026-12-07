"""Check that the measured witnesses retain per-case numeric results and failures."""

import json
from xml.etree import ElementTree

import pytest

from benchmarks.cross_binding.family_evidence import (
    _witness_cases,
    append_live_spectral_supplements,
)


def test_pytest_metadata_is_retained_and_does_not_make_a_case_fail(tmp_path):
    xml = tmp_path / "receipt.xml"
    suite = ElementTree.Element("testsuite")
    for value, name in [(0.01, "ok"), (0.25, "divergent")]:
        case = ElementTree.SubElement(
            suite, "testcase", file="test_example.py", name=f"test_reference[{name}]"
        )
        properties = ElementTree.SubElement(case, "properties")
        ElementTree.SubElement(properties, "property", name="n4m_case", value=json.dumps({
            "label": name, "seed": 1, "shape": [4, 6],
            "reference": {"name": "example", "language": "Python", "version": "1.0"},
            "metrics": [{"name": "Absolute error", "value": value, "tolerance": 0.1}],
        }))
    case = ElementTree.SubElement(suite, "testcase", file="test_example.py", name="test_reference[skipped]")
    ElementTree.SubElement(case, "skipped", message="no suitable reference")
    ElementTree.ElementTree(suite).write(xml)

    results = _witness_cases(xml)["test_example.py:test_reference"]
    assert [r["status"] for r in results] == ["pass", "fail", "missing_or_failed"]
    assert results[1]["measurements"][0]["metrics"][0]["value"] == 0.25
    assert results[2]["reason"] == "no suitable reference"


def test_spectral_supplement_preserves_cells_and_requires_same_build(tmp_path):
    native = {"native_library_sha256": "native", "diagnostic_reference_sources": {}}
    measured = {"scenario": {"id": "spectral-base"}, "status": "pass"}
    transfer = {"scenario": {"id": "calibration-transfer"}, "status": "pass"}
    base = tmp_path / "live-spectral-v1.json"
    base.write_text(json.dumps({**native, "cells": [measured]}))
    supplement = tmp_path / "transfer"
    supplement.mkdir()
    arrays = supplement / "arrays"
    arrays.mkdir()
    (arrays / "transfer.npy").write_bytes(b"recorded transfer array")
    extra = supplement / base.name
    extra.write_text(json.dumps({**native, "cells": [transfer]}))

    append_live_spectral_supplements(base, [supplement])

    assembled = base.read_bytes()
    assert json.loads(assembled)["cells"] == [measured, transfer]
    assert (tmp_path / "arrays/transfer.npy").read_bytes() == b"recorded transfer array"
    with pytest.raises(ValueError, match="repeated scenario"):
        append_live_spectral_supplements(base, [supplement])
    extra.write_text(json.dumps({**native, "native_library_sha256": "another build", "cells": [transfer]}))
    with pytest.raises(ValueError, match="native build differs"):
        append_live_spectral_supplements(base, [supplement])
    assert base.read_bytes() == assembled
