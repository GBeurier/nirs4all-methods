"""Check that the measured witnesses retain per-case numeric results and failures."""

import json
from xml.etree import ElementTree

from benchmarks.cross_binding.family_evidence import _witness_cases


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
