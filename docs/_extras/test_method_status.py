"""Check the thin site reader against the verdicts published by the owner."""

from pathlib import Path

from method_status import LABELS, apply_statuses, drop_timings, mode_breakdown
from sdk_campaign import load_companions


def test_published_cards_and_secondary_flags_follow_the_owner():
    _, problems = load_companions(
        Path(__file__).resolve().parents[1] / "benchmarks/mf1/anchored-campaign.json.gz"
    )
    cards = [{"id": name} for name in problems["methods"]]
    apply_statuses(cards, problems)
    refs = {(r["method"], r["reference_id"]): r for r in problems["references"]}
    for card in cards:
        owner = problems["methods"][card["id"]]
        assert card["status"] == owner["status"]
        assert card["status_label"] == LABELS[owner["status"]]
        assert card["original"] == (owner["status"] == "original")
        if card["status"] not in {"pass", "original"}:
            assert card["status_note"] == owner["note"] and owner["note"]
        for check in card["reference_checks"]:
            assert check["state"] == refs[card["id"], check["id"]]["state"]
    assert refs["models.pls.pls_regression", "js-ml-pls-pls-regression"]["state"] == "faulty"
    assert problems["methods"]["models.pls.pls_regression"]["status"] == "pass"


def test_secondary_differences_do_not_change_the_primary_verdict():
    cards = [{"id": "m"}]
    owner = dict(status="pass", coverage_status="pass", note=None, largest={})
    ref = dict(
        method="m",
        reference_id="secondary",
        language="JavaScript",
        role="secondary",
        state="warning",
        note="The final digit differs.",
        comparisons=2,
        largest=2e-12,
        metric="scores",
    )
    apply_statuses(cards, dict(methods={"m": owner}, references=[ref]))
    assert cards[0]["status"] == "pass"
    assert cards[0]["reference_checks"][0]["state"] == "warning"
    assert cards[0]["reference_languages"] == ["javascript"]


def test_method_added_after_campaign_shows_unmeasured():
    cards = [{"id": "future-method"}]
    apply_statuses(cards, {"methods": {}, "references": []})
    card, = cards
    assert card["status"] == card["campaign_status"] == "unmeasured"
    assert card["status_label"] == "Not measured"
    assert card["reference_checks"] == []
    assert all(check["state"] == "unmeasured" for check in card["sdk_checks"])


def test_published_records_carry_no_timing():
    details = {"m": {"cli_timing_pairs": [], "rows": [{"left": {"elapsed_ms": 1.0, "id": "a"}}],
                     "method": {"scores": {"cli": {"speed_display": "2×", "delta_display": "0"}}},
                     "fixture_settings": {"f": {"timed": True}}}}
    drop_timings(details)
    assert details == {"m": {"rows": [{"left": {"id": "a"}}], "method": {"scores": {"cli": {"delta_display": "0"}}},
                             "fixture_settings": {"f": {"timed": True}}}}


def _row(reference, value, mode="cli", relation="primary"):
    return {"relation": relation, "mode": mode, "left": {"role": "native"},
            "right": {"role": "reference", "reference_id": reference},
            "validation": {"rule": "absolute-relative", "max_abs_diff": value}}


def test_a_flagged_reference_deviation_is_never_shown_as_an_n4m_difference():
    owner = dict(status="faulty", coverage_status="pass", note="The package is wrong.", explained=["e"],
                 largest={"cli": {"value": 2.0, "comparisons": 3}})
    refs = [
        dict(method="m", reference_id="bad", role="primary", state="faulty", note="Bad.", comparisons=1,
             largest=2.0, metric="values", explained=["e"], language="R"),
        dict(method="m", reference_id="good", role="secondary", state="pass", note=None, comparisons=2,
             largest=4e-15, metric="values", explained=[], language="Python"),
        dict(method="m", reference_id="variant", role="secondary", state="deviates", note="Convention.",
             comparisons=1, largest=0.5, metric="values", explained=["v"], language="Python"),
    ]
    problems = dict(methods={"m": owner}, references=refs,
                    preset_proofs=[{"method": "m", "reference_id": "variant", "delta": 3e-15}])
    cards = [{"id": "m"}]
    apply_statuses(cards, problems)
    rows = [_row("bad", 2.0), _row("good", 4e-15, relation="secondary"), _row("variant", 0.5, relation="secondary")]
    mode_breakdown(cards, {"m": {"rows": rows}}, problems)
    largest = cards[0]["largest"]["cli"]
    assert largest["agreement"] == 4e-15
    assert [(flag["id"], flag["display"], flag["after_preset"]) for flag in largest["flags"]] == [
        ("bad", "2", None), ("variant", "0.5", "3e-15")]
