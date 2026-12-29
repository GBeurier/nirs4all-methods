"""PR receipt checks for shared adapter witnesses."""

from pathlib import Path
from xml.etree import ElementTree

import pytest


@pytest.mark.parametrize("outcome", ["skipped", "failure", "error"])
def test_adapter_requires_every_case_of_each_declared_method(monkeypatch, outcome):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from check_profile_execution import passed

    name = "test_adapter_matches_its_declared_status"
    key = f"test_model_references::{name}"

    def case(method, fixture):
        return ElementTree.Element(
            "testcase", classname="test_model_references", name=f"{name}[{method}/ref/{fixture}]"
        )

    rows = [case("model", "a"), case("model.other", "a")]
    ElementTree.SubElement(rows[1], "skipped")
    assert passed("pytest", key, rows, {"model"})
    assert not passed("pytest", key, rows, {"model", "model.other"})
    assert not passed("pytest", key, rows, {"model", "missing"})
    assert not passed("pytest", key, rows[1:], {"model"})
    rows.append(case("model", "b"))
    ElementTree.SubElement(rows[-1], outcome)
    assert not passed("pytest", key, rows, {"model"})
