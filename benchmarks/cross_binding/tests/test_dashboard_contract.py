"""Contract checks for the public catalog in builds without evidence receipts."""

import json
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[3] / "docs"
sys.path.insert(0, str(DOCS / "_extras"))

from comparison_data import build_catalog_comparison

# The catalog groups adaptive operators by origin. The dashboard groups them by use.
# Keep these expectations independent of the dashboard's estimator-role projection.
ADAPTIVE_FAMILIES = {
    "aom_pop.aom_chain_fixed_fit": "models",
    "aom_pop.aom_chain_ridge_pls": "models",
    "aom_pop.aom_chain_scores": "utilities",
    "aom_pop.aom_chain_screen_refit": "models",
    "aom_pop.aom_chain_sweep": "models",
    "aom_pop.aom_pls": "models",
    "aom_pop.aom_pls_da": "models",
    "aom_pop.aom_pls_superblock": "models",
    "aom_pop.aom_preprocessing": "preprocessing",
    "aom_pop.aom_ridge_classifier": "models",
    "aom_pop.aom_ridge_pls_superblock": "models",
    "aom_pop.aom_staged_chain_campaign": "models",
    "aom_pop.aom_sweep": "models",
    "aom_pop.calibration": "models",
    "aom_pop.linear_ridge_grid": "utilities",
    "aom_pop.linear_ridge_stack": "models",
    "aom_pop.linear_stack_compress": "utilities",
    "aom_pop.operator_pls_stack": "models",
    "aom_pop.pop_pls": "models",
    "aom_pop.ridge_active_superblock": "models",
    "aom_pop.ridge_blender": "models",
    "aom_pop.ridge_global": "models",
    "aom_pop.ridge_mkl_superblock": "models",
    "aom_pop.ridge_superblock": "models",
    "aom_pop.robust_hpo": "models",
}


def test_catalog_without_receipts_keeps_every_documented_method() -> None:
    index = json.loads((DOCS / "methods/comparison-index.json").read_text())
    payload = build_catalog_comparison(DOCS)
    methods = {method["id"]: method for method in payload["methods"]}

    assert (
        len(payload["methods"]) == len(methods) == payload["catalogCount"] == len(index)
    )
    assert payload["date"] is None
    assert payload["scenarioCount"] == 0
    assert set(methods) == {entry["id"] for entry in index}
    assert set(ADAPTIVE_FAMILIES) == {
        entry["id"] for entry in index if entry["family"] == "aom_pop"
    }
    for entry in index:
        method = methods[entry["id"]]
        expected = {
            "id": entry["id"],
            "name": entry["name"],
            "family": ADAPTIVE_FAMILIES.get(entry["id"], entry["family"]),
            "seedParameters": entry.get("seedParameters", []),
            "documentation": f"methods/{entry['page']}.html",
            "scenarios": [],
        }
        if entry["id"] == "models.ensembles.moment_stack":
            expected["validation"] = {"category": "original", "status": "pending"}
        assert method == expected
        assert (DOCS / "methods" / f"{entry['page']}.md").is_file()
