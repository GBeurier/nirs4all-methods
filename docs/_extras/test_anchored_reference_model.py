"""The site reads the campaign in the reference model: only the primary reference decides."""

import gzip
import json
from pathlib import Path

import pytest
from anchored_campaign import (
    PUBLIC_DATA,
    _cli_timing_pairs,
    _coverage_gaps,
    _sdk_timing_pairs,
    build_catalog,
    campaign_summary,
    catalog_families,
    matrix_columns,
)
from comparison_site import presentation
from jinja2 import Environment, FileSystemLoader

from benchmarks.cross_binding import fixture_domain, method_verdict, reference_model
from benchmarks.cross_binding.conditioning_budget import QUALIFIER
from benchmarks.cross_binding.report_anchored_campaign import VERSION

DOCS = Path(__file__).resolve().parents[1]


def test_planned_matrix_coverage_reports_only_missing_cells():
    matrix = {
        "schema": "nirs4all-methods.cli-host-matrix.v1",
        "missing": [],
        "not_applicable": {"js-wasm/emscripten": "The optional fANOVA backend is disabled."},
    }
    method = "model_selection.fanova"
    case = {"scenario": "optional-backend", "fixture_sha256": "a" * 64, "host_matrix": matrix}
    refusal = {
        "scenario": "archived-refusal", "fixture_sha256": "b" * 64,
        "archived_parameter_contract": {"outcome": "expected-refusal"},
    }
    assert list(_coverage_gaps([], [case, refusal], True, method, {"sdk"})) == []
    matrix["missing"] = ["r/analysis-all"]
    assert list(_coverage_gaps([], [case, refusal], True, method, {"sdk"})) == [
        {"fixture": "optional-backend", "profile": "CLI", "reason": "Awaiting comparison for r/analysis-all."}
    ]


@pytest.fixture(scope="module")
def methods():
    return presentation(DOCS, None, "catalog")["methods"]


@pytest.fixture(scope="module")
def published(methods):
    return build_catalog(DOCS, methods, {})


def test_secondary_references_are_measured_without_a_verdict(published):
    cards, details = published
    card = next(card for card in cards if card["id"] == "models.pls.pls_regression")
    secondaries = {item["id"]: item for item in card["references"]["secondaries"]}
    mixomics = secondaries["r-mixomics-pls"]
    assert mixomics["status"] == "equivalent"
    assert mixomics["display"]["callable"] == "MixOmicsPLS"
    assert mixomics["measured"]["contradicted"] == 0
    assert secondaries["python-sklearn-cross-decomposition-plsregression"]["status"] == "equivalent-on-domain"
    rows = details[card["id"]]["rows"]
    assert {row["status"] for row in rows if row["relation"] == "secondary"} == {"measured"}
    # The archived scikit-learn run predates the pinned secondary version.
    assert any(row["status"] == "pending-requalification" for row in rows)
    assert not any(row["relation"] == reference_model.LEGACY_SECONDARY_ROLE for row in rows)
    agreement = details[card["id"]]["reference_agreement"]["cli"]
    assert [node["role"] for node in agreement["nodes"]][:2] == ["native", "primary"]
    assert {node["role"] for node in agreement["nodes"]} == {"native", "primary", "secondary", "unqualified"}


def test_justified_warnings_require_the_executed_primary(published):
    cards, _ = published
    status = {card["id"]: card["status"] for card in cards}
    assert status["preprocessing.baselines.beads"] == "pending-requalification"
    assert status["preprocessing.baselines.airpls"] == "pending-requalification"
    card = next(card for card in cards if card["id"] == "preprocessing.baselines.airpls")
    assert card["references"]["primary"]["display"] is None
    assert card["references"]["primary"]["id"] == "octave-authors-airpls-m"


def test_pascal_rolling_ball_has_one_applicable_mode(published):
    _, details = published
    methods = details["preprocessing.baselines.rolling_ball"]["reference_agreement"]
    for mode, availability in (("cli", "unmeasured"), ("sdk", "not-applicable")):
        [cell] = [
            item for item in methods[mode]["cells"]
            if item["right"] == "pascal-kneen-annegarn-fitback"
        ]
        assert cell["availability"] == availability and cell["fixtures"] == 0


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


def test_scaled_tolerance_has_a_plain_pass_and_reaches_run_details(
    tmp_path, monkeypatch, methods
):
    identifier = "preprocessing.baselines.asls"
    data = json.loads(gzip.decompress((DOCS / "benchmarks" / PUBLIC_DATA).read_bytes()))
    scopes = [
        reference_model.upgrade_scope(scope)
        for scope in data["scopes"]
        if scope["method"] == identifier
    ]
    edge = next(row for row in scopes[0]["comparisons"] if row["relation"] == "primary")
    edge["validation"].update(
        qualifier=QUALIFIER, max_abs_diff=4.27e-10, tol_cond=7.189e-8
    )
    campaign = tmp_path / "campaign.json"
    campaign.write_text(json.dumps({"schema": VERSION, "scopes": scopes}))
    monkeypatch.setenv("N4M_ANCHORED_CAMPAIGN", str(campaign))
    # Without a declared realistic NIRS fixture the method cannot pass.
    cards, _ = build_catalog(DOCS, methods, {})
    card = next(card for card in cards if card["id"] == identifier)
    assert card["status"] == method_verdict.INSUFFICIENT
    assert card["evidence"]["realistic_fixtures"] == 0
    assert "Insufficient evidence" in campaign_summary(card)
    for scope in scopes:
        scope["fixture_domain"] = fixture_domain.NIRS
    campaign.write_text(json.dumps({"schema": VERSION, "scopes": scopes}))
    cards, details = build_catalog(DOCS, methods, {})
    card = next(card for card in cards if card["id"] == identifier)
    assert card["evidence"]["scored_fixtures"] >= method_verdict.MIN_FIXTURES
    assert card["status"] == "pass"
    assert "verdict_summary" not in card
    plain_pass = '<span aria-hidden="true">✓</span> Pass</span>'
    assert plain_pass in campaign_summary(card)
    templates = Environment(
        loader=FileSystemLoader(DOCS / "_templates"), autoescape=True
    )
    for template in ("anchored_catalog.html", "anchored_matrix.html"):
        html = templates.get_template(template).render(
            anchored_catalog=[card],
            anchored_families=catalog_families([card]),
            anchored_columns=matrix_columns([card]),
            pathto=lambda path, *_: path,
        )
        assert plain_pass in html
        assert "limited by conditioning" not in html
    [scaled] = [
        row
        for row in details[identifier]["rows"]
        if row.get("validation", {}).get("qualifier") == QUALIFIER
    ]
    assert scaled["verdict"] == "Pass"
    assert scaled["validation"]["max_abs_diff"] == 4.27e-10
    assert scaled["validation"]["tol_cond"] == 7.189e-8
    assert (
        "limited by conditioning"
        not in card["matrix"][scaled["mode"]]["primary"]["description"]
    )


def test_retired_reference_timing_does_not_pair_with_a_new_reference():
    method = "models.pls.kernel"
    case = {
        "scenario": "legacy-kernel",
        "fixture_sha256": "a" * 64,
        "runs": [],
        "retired_reference_operands": ["old-reference"],
    }
    key = method, case["scenario"], case["fixture_sha256"]
    sdk = {key: [{"reference": "old-reference", "binding": "binding"}]}
    cli = {method: [{
        "fixture": key[1], "fixture_sha256": key[2],
        "native": "native", "reference": "old-reference",
    }]}
    assert _sdk_timing_pairs(method, [case], None, sdk) == []
    assert _cli_timing_pairs(method, [], cli, cases=[case]) == {}
    with pytest.raises(KeyError, match="old-reference"):
        _sdk_timing_pairs(method, [{**case, "retired_reference_operands": []}], None, sdk)
    with pytest.raises(ValueError, match="No unique reference comparison"):
        _cli_timing_pairs(method, [], cli)

def test_per_method_host_proof_retains_refusals():
    evidence = {"missing_hosts": ["wasm"], "unmeasured": ["matlab-wden"], "required_gaps": []}
    cases = [{"method_coverage": evidence}, {"sdk": "python"}]
    gaps = list(_coverage_gaps([], cases, False, "example"))
    assert [gap["profile"] for gap in gaps] == ["wasm", "matlab-wden"]


def test_secondary_adapter_clocks_require_both_digests_and_all_trials():
    method = "augmentation.edge_artifacts.edge_artifacts"
    row = {
        "mode": "cli", "relation": "secondary", "fixture": "sample", "fixture_sha256": "a" * 64,
        "left": {"id": "ref", "output_sha256": "b" * 64},
        "right": {"id": "native", "output_sha256": "c" * 64},
    }
    pair = {
        "protocol": "n4m.cli-adapter-pair.v1", "fixture": "sample", "fixture_sha256": "a" * 64,
        "native": "native", "reference": "ref", "native_library_sha256": "d" * 64,
        "native_output": "c" * 64, "reference_output": "b" * 64, "scope": "adapter",
        "samples": 5, "native_ms": 1.0, "reference_ms": 2.0,
        "clock_samples": {
            name: {"warmup_ms": [7.0], "samples_ms": [value] * 5}
            for name, value in (("native", 1.0), ("reference", 2.0))
        },
    }

    def pairs(**changes):
        return _cli_timing_pairs(method, [row], {method: [{**pair, **changes}]}, include_secondary=True)

    assert _cli_timing_pairs(method, [row], {method: [pair]}) == {}
    assert next(iter(pairs().values()))["ratio"] == 2.0
    for field in ("native_output", "reference_output"):
        with pytest.raises(ValueError, match="Invalid paired"):
            pairs(**{field: "e" * 64})
    with pytest.raises(ValueError, match="Incomplete CLI adapter"):
        pairs(samples=4)
    pair["clock_samples"]["native"]["samples_ms"].pop()
    with pytest.raises(ValueError, match="invalid clock observations"):
        pairs()
