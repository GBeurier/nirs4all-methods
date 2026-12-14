"""Regression tests for the five-host catalogue and same-language comparisons."""

from pathlib import Path

import pytest
from build_methods import parse_methods_catalog
from method_page_layout import layout_method
from sdk_campaign import SDK_NAMES, load_companions, sdk_clocks

DOCS = Path(__file__).resolve().parents[1]


def test_campaign_hosts_and_declarations():
    cohort, problems = load_companions(
        DOCS / "benchmarks/mf1/anchored-campaign.json.gz"
    )
    assert cohort.keys() == problems["methods"].keys()
    for evidence in cohort.values():
        assert {host["sdk"] for host in evidence["hosts"]} == set(SDK_NAMES.values())
    rolling = cohort["preprocessing.baselines.rolling_ball"]["comparators"]
    assert sum(ref["sdk"] == "cli-only" for ref in rolling) == 2
    assert {r["sdk"] for r in rolling if r["role"] == "primary"} == {"r"}


def test_clock_scope_is_bound_to_the_declared_sdk():
    scope = {
        "method": "test",
        "scenario": "sample",
        "fixture_sha256": "a" * 64,
        "sdk": "r",
        "runs": [
            {"role": "native", "id": "sdk-r", "language": "r"},
            {
                "role": "reference",
                "id": "sdk-reference",
                "reference_id": "ref",
                "implementation": "stock",
            },
        ],
        "timings_ns": {
            "native": {"operator": 2, "pipeline": 8},
            "reference": {"operator": 6, "pipeline": 10},
        },
    }
    refs = [{"reference_id": "ref", "sdk": "r"}]
    [pair] = sdk_clocks([scope], refs)
    assert pair["operator"]["ratio"] == 3
    assert pair["ratio"] == 1.25
    assert pair["reference_ms"] == 1e-5
    refs[0]["sdk"] = "rust"
    with pytest.raises(ValueError, match="SDK mismatch"):
        sdk_clocks([scope], refs)


def test_preset_rules_render_from_the_catalogue():
    for method in parse_methods_catalog(DOCS.parent / "catalog/methods"):
        presets = (method.get("estimator") or {}).get("presets", [])
        if presets:
            page, _ = layout_method("# Test", {"name": "Test"}, method, {}, [])
            assert "Defaults follow the paper" in page
            for preset in presets:
                assert preset["reference"] in page
                for field in ("fixed", "defaults"):
                    assert preset[field].strip("[]") in page
