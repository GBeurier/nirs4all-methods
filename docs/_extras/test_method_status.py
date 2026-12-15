"""Check the thin site reader against the verdicts published by the owner."""

from pathlib import Path

from method_status import LABELS, apply_statuses, drop_timings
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


def test_published_records_carry_no_timing():
    details = {"m": {"cli_timing_pairs": [], "rows": [{"left": {"elapsed_ms": 1.0, "id": "a"}}],
                     "method": {"scores": {"cli": {"speed_display": "2×", "delta_display": "0"}}},
                     "fixture_settings": {"f": {"timed": True}}}}
    drop_timings(details)
    assert details == {"m": {"rows": [{"left": {"id": "a"}}], "method": {"scores": {"cli": {"delta_display": "0"}}},
                             "fixture_settings": {"f": {"timed": True}}}}
