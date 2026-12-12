"""The site reads the campaign in the reference model: only the primary reference decides."""

import gzip
import json
from pathlib import Path

import pytest
from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.report_anchored_campaign import VERSION

from anchored_campaign import PUBLIC_DATA, build_catalog
from comparison_site import presentation

DOCS = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def methods():
    return presentation(DOCS, None, "catalog")["methods"]


@pytest.fixture(scope="module")
def published(methods):
    return build_catalog(DOCS, methods, {})


def test_secondary_references_are_measured_without_a_verdict(published):
    cards, details = published
    card = next(card for card in cards if card["id"] == "models.pls.pls_regression")
    secondaries = {item["display"]["library"]: item for item in card["references"]["secondaries"]}
    assert secondaries["mixOmics"]["status"] == "equivalent"
    assert secondaries["mixOmics"]["measured"]["contradicted"] == 0
    assert secondaries["sklearn"]["status"] == "equivalent-on-domain"
    rows = details[card["id"]]["rows"]
    assert {row["status"] for row in rows if row["relation"] == "secondary"} == {"measured"}
    assert not any(row["relation"] == "third_party" for row in rows)
    agreement = details[card["id"]]["reference_agreement"]["cli"]
    assert [node["role"] for node in agreement["nodes"]][:2] == ["native", "primary"]
    assert {node["role"] for node in agreement["nodes"]} == {"native", "primary", "secondary"}


def test_justified_reference_warnings_keep_their_verdict(published):
    cards, _ = published
    status = {card["id"]: card["status"] for card in cards}
    assert status["preprocessing.baselines.beads"] == "warning"
    # airPLS: Methods 1.7.0 anchors it on the authors' airPLS.m. Its justified Warning is recorded in the reference
    # model and benchmarks/cross_binding/tests/test_published_references_baselines.py; the recorded campaign has no
    # row for the new primary yet, so its card waits for the next campaign run.


def test_a_pending_mode_has_no_verdict_and_no_coverage_gap(tmp_path, monkeypatch, methods):
    data = json.loads(gzip.decompress((DOCS / "benchmarks" / PUBLIC_DATA).read_bytes()))
    scopes = []
    for scope in data["scopes"]:
        scope = reference_model.upgrade_scope(scope)
        scope["runs"] = [run for run in scope["runs"] if run["mode"] == "cli"]
        scope["comparisons"] = [row for row in scope["comparisons"] if row["mode"] == "cli"]
        scopes.append(scope)
    campaign = tmp_path / "campaign.json.gz"
    campaign.write_bytes(gzip.compress(json.dumps({
        "schema": VERSION, "validation_policy": data["validation_policy"],
        "pending_modes": {"sdk": "SDK update"}, "scopes": scopes,
    }).encode()))
    monkeypatch.setenv("N4M_ANCHORED_CAMPAIGN", str(campaign))
    cards, details = build_catalog(DOCS, methods, {})
    card = next(card for card in cards if card["id"] == "models.pls.pls_regression")
    assert card["scores"]["sdk"]["pending"] == card["pending"]["sdk"] == "Pending: SDK update"
    assert "sdk" not in card["matrix"]
    assert not any("n4a" in str(gap.get("profile", "")) for gap in details[card["id"]]["gaps"])
