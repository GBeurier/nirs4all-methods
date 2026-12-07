"""Contract checks for the public catalog in builds without evidence receipts."""
import json
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[3] / "docs"
sys.path.insert(0, str(DOCS / "_extras"))

from comparison_data import build_catalog_comparison


def test_catalog_without_receipts_keeps_every_documented_method():
    index = json.loads((DOCS / "methods/comparison-index.json").read_text())
    payload = build_catalog_comparison(DOCS)
    methods = {method["id"]: method for method in payload["methods"]}

    assert len(methods) == payload["catalogCount"] == len(index)
    assert payload["date"] is None
    assert payload["scenarioCount"] == 0
    assert set(methods) == {entry["id"] for entry in index}
    for entry in index:
        method = methods[entry["id"]]
        expected = {
            "id": entry["id"],
            "name": entry["name"],
            "family": entry["family"],
            "seedParameters": entry.get("seedParameters", []),
            "documentation": f"methods/{entry['page']}.html",
            "scenarios": [],
        }
        if entry["id"] == "models.ensembles.moment_stack":
            expected["validation"] = {"category": "original", "status": "pending"}
        assert method == expected
        assert (DOCS / "methods" / f"{entry['page']}.md").is_file()
