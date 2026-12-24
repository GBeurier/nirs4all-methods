"""Regression tests for the five-host catalogue and same-language comparisons."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest
from anchored_campaign import reference_place
from build_methods import parse_methods_catalog
from import_campaign import CAMPAIGN, FILES, problems
from method_page_layout import layout_method
from sdk_campaign import (
    SDK_NAMES,
    campaign_totals,
    hosted_row,
    load_companions,
    sdk_clocks,
)

DOCS = Path(__file__).resolve().parents[1]


def test_campaign_hosts_and_declarations():
    cohort, problems = load_companions(
        DOCS / "benchmarks/mf1/anchored-campaign.json.gz"
    )
    assert cohort.keys() == problems["methods"].keys()
    for evidence in cohort.values():
        assert {host["sdk"] for host in evidence["hosts"]} == set(SDK_NAMES.values())
    rolling = cohort["preprocessing.baselines.rolling_ball"]["comparators"]
    assert sum(ref["sdk"] == "cli-only" for ref in rolling) == 1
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


def test_the_page_says_where_the_references_ran():
    def rows(*places):
        return [
            {
                "mode": "sdk",
                "fixture_sha256": str(index),
                "left": {"id": "sdk-python", "role": "native", "executed_in": "sdk"},
                "right": {"id": "sdk-reference", "role": "reference", **place},
            }
            for index, place in enumerate(places)
        ]

    direct, pipeline = {"executed_in": "direct"}, {"executed_in": "sdk"}
    assert reference_place(rows({}, {})) is None
    assert "called directly, as in your own script" in reference_place(rows(direct, direct))
    assert "inside a nirs4all pipeline, as n4m did" in reference_place(rows(pipeline))
    mixed = reference_place(rows(direct, direct, pipeline))
    assert "directly in 2 runs and inside a nirs4all pipeline in 1" in mixed


def test_hosted_reference_rows_keep_the_two_questions_apart():
    def row(judgement, **errors):
        pair = {"sdk": "r", "reference_id": "stock", "errors": errors, "judgement": judgement}
        return hosted_row(pair)

    same = {"max_abs": 0.0, "within": True}
    arms = {"n4m direct = pipeline": same, "reference direct = pipeline": same}
    transform = row({**arms, "n4m = reference, pipeline": {"max_abs": 3.6e-11, "within": False},
                     "n4m = reference, spectra": {"max_abs": 2.9e-12, "within": True}})
    assert transform["sdk"] == "R"
    assert transform["reference"] == transform["n4m"] == "Identical"
    assert transform["agreement"] == "Δ 2.9e-12, within budget"
    assert "ridge after them differ by 3.6e-11" in transform["detail"]
    model = row({"n4m direct = pipeline": {"max_abs": 0.5, "within": False},
                 "n4m = reference, pipeline": {"max_abs": 0.5, "within": False}})
    assert model["n4m"] == "Differs by 0.5"
    assert model["reference"] == "Not measured"
    assert model["agreement"] == "Δ 0.5, outside budget"
    unscored = row({**arms, "n4m = reference": {"unscored": "no draws"}})
    assert (unscored["agreement"], unscored["detail"]) == ("Not measured", "no draws")
    assert row({}, pipeline="refused")["detail"] == "refused"


def test_protocol_numbers_come_from_the_campaign():
    totals = campaign_totals(DOCS / "benchmarks/mf1/anchored-campaign.json.gz")
    count = {key: int(value.replace(",", "")) for key, value in totals.items() if key != "campaign_revisions"}
    verdicts = ("pass", "deviates", "faulty", "original")
    assert count["campaign_methods"] == sum(count[f"campaign_{key}"] for key in verdicts)
    assert 0 < count["campaign_native_comparisons"] < count["campaign_comparisons"]


def test_import_refuses_results_of_another_reference_model(tmp_path):
    parity, out = tmp_path / "parity", tmp_path / "out"
    parity.mkdir()
    out.mkdir()
    digest = {}
    for key, name in (("reference_model_sha256", "reference_model.json"), ("register_sha256", "discrepancy_register.json")):
        (parity / name).write_text("{}")
        digest[key] = hashlib.sha256(b"{}").hexdigest()

    def write(**fields):
        for name in FILES:
            data = {**digest, "complete": True, "scopes": [], **fields} if name == CAMPAIGN else {}
            (out / name).write_bytes(gzip.compress(json.dumps(data).encode()))
        sums = [f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n" for name in FILES]
        (out / "SHA256SUMS").write_text("".join(sums))
        return problems(out, tmp_path)

    assert write() == []
    assert "not complete" in write(complete=False)[0]
    (parity / "reference_model.json").write_text("[]")
    assert "reference_model.json changed" in write()[0]
    (out / FILES[1]).write_bytes(b"")
    assert "differ from SHA256SUMS" in problems(out, tmp_path)[0]
