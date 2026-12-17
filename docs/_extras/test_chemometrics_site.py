"""Regressions for the analytical catalogue and scientific comparison view."""

from pathlib import Path

from build_methods import parse_methods_catalog
from chemometrics_site import TASKS, analytical_task
from comparison_data import comparison_index
from method_page_layout import layout_method
from validation_panels import reference_results, validation_panel

DOCS = Path(__file__).resolve().parents[1]
CATALOG = DOCS.parent / "catalog" / "methods"


def test_catalogue_families_use_analytical_tasks():
    families = {entry["id"]: entry["family"] for entry in comparison_index(DOCS)}
    groups = {
        analytical_task(method["family"], families[method["method_id"]])
        for method in parse_methods_catalog(CATALOG)
    }
    assert groups == {task for task, *_ in TASKS}
    assert analytical_task("models.transfer") == "transfer"
    assert analytical_task("filters.feature") == "selection"
    assert analytical_task("diagnostics.preflight") == "diagnostics"


def test_method_page_moves_existing_science_before_api():
    method = next(
        m
        for m in parse_methods_catalog(CATALOG)
        if m["method_id"] == "preprocessing.baselines.modpoly"
    )
    source = (DOCS / "methods/pp_modpoly.md").read_text(encoding="utf-8")
    entry = {"name": "ModPoly", "page": "pp_modpoly"}
    page, missing = layout_method(source, entry, method, {}, [])
    assert not missing
    ordered = [
        "# ModPoly",
        "## When to use",
        "## Principle",
        "## Parameters",
        "## References and implementations",
        "## Code examples",
        "## Validation",
        "<!-- method-validation -->",
        "## Developer details",
    ]
    assert sorted(ordered, key=page.index) == ordered
    assert (
        "Subtracting smooth fluorescence from spectra containing mostly positive, relatively narrow peaks."
        in page
    )
    assert '`stop_rule` | `enum` | `"paper"`' in page
    assert "fluorescence" in page.split("## Parameters")[0]


def test_reference_chart_preserves_the_primary_verdict_and_hides_sdk_results():
    native = {"role": "native", "implementation": "portable"}
    first = {"role": "reference", "implementation": "First", "version": "1.0"}
    second = {"role": "reference", "implementation": "Second", "version": "2.0"}
    primary = {
        "mode": "cli",
        "fixture": "a",
        "relation": "primary",
        "left": native,
        "right": first,
        "status": "pass",
        "metric": "Maximum absolute error",
        "validation": {"max_abs_diff": 1e-8, "max_rel_diff": 2e-6},
    }
    pair = {
        **primary,
        "relation": "reference-pair",
        "left": first,
        "right": second,
        "status": "measured",
        "equivalence": "outside",
    }
    sdk = {
        **primary,
        "mode": "sdk",
        "status": "fail",
        "validation": {"max_abs_diff": 10.0},
    }
    comparisons = reference_results([primary, sdk], [pair])
    assert [row["status"] for row in comparisons] == ["pass", "outside"]
    assert comparisons[0]["max_abs"] == 1e-8
    assert comparisons[0]["max_rel"] == 2e-6
    sdk_rows = reference_results([primary, sdk], [], mode="sdk")
    assert sdk_rows[0]["max_abs"] == 10.0
    detail = {
        "reference_results": comparisons,
        "method": {
            "id": "example",
            "name": "Example",
            "details": "results.html?method=example",
        },
    }
    assert "<iframe" not in validation_panel(detail)
    panel = validation_panel(
        {**detail, "hosts": ["native"], "sdk_reference_results": sdk_rows}
    )
    assert panel.count("<iframe") == 1
    assert "results.html?method=example&amp;embedded=1" in panel
    assert "Open full results" in panel
    assert "Reference vs" not in panel
