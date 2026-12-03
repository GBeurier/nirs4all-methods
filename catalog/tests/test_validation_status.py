"""Semantic checks for the catalog verdict and reference routes."""

from catalog.scripts.validation_status import (
    method_validation,
    reference_comparison,
    reviewed_replay_id,
)


def test_a_successful_diagnostic_does_not_replace_mandatory_profiles():
    declaration = {
        "evidence": {
            "profiles": [
                {"id": "confirmed", "kind": "independent_reference"},
                {"id": "missing", "kind": "frozen_output"},
            ]
        },
    }
    cells = [
        {
            "status": "pass",
            "source_kind": "independent_reference",
            "matched_profile_id": "confirmed",
            "direct_reference": True,
            "variants": ["rust_linked"],
        }
    ]
    verdict = method_validation(declaration, cells, accepted=True)
    assert verdict["category"] == "reproducible_reference"
    assert verdict["status"] == "pending"
    assert verdict["variants"] == ["rust_linked"]
    cells.append(
        {
            "status": "divergence",
            "source_kind": None,
            "matched_profile_id": None,
            "direct_reference": False,
            "variants": [],
        }
    )
    assert method_validation(declaration, cells, accepted=True)["status"] == "failed"


def test_seeded_regression_does_not_establish_a_reference_route():
    declaration = {"evidence": {"profiles": []}}
    cells = [
        {
            "status": "native_invariant",
            "source_kind": "self_regression",
            "matched_profile_id": None,
            "direct_reference": False,
            "variants": [],
        }
    ]
    verdict = method_validation(declaration, cells, accepted=True)
    assert verdict["category"] is None
    assert verdict["status"] == "pending"


def test_review_binds_all_fixture_identity_and_output_cases():
    review = {"id": "frozen_example", "implementation": "scipy", "generator_revision": "a" * 40}
    link = {
        "review": review,
        "case": "fixture_example",
        "ctest_suites": ["n4m_tests"],
        "source": "cpp/tests/test_example.cpp",
        "fixture": "parity/fixtures/example.json",
        "fixture_sha256": "b" * 64,
        "scenario_ids": ["one", "two"],
    }
    row = {
        "reference": review,
        "source_kind": "frozen_replay",
        "scenario_ids": ["one", "two"],
        "test": {"case": link["case"], "suite": "n4m_tests", "source": link["source"]},
        "fixture": {"path": link["fixture"], "sha256": link["fixture_sha256"]},
    }
    assert reviewed_replay_id(link, row) == "frozen_example"
    assert reviewed_replay_id(link, {**row, "scenario_ids": ["one"]}) is None
    assert (
        reviewed_replay_id(link, {**row, "fixture": {"path": link["fixture"]}}) is None
    )
    assert reviewed_replay_id(link, {**row, "reference": None}) is None

def test_an_archived_external_output_does_not_establish_live_parity():
    name = "family-evidence-v1.json"
    assert not reference_comparison(name, {"source_kind": "frozen_output"}, "spectral")
    assert not reference_comparison(name, {
        "source_kind": "independent_reference",
        "operands": {"frozen_external": {"output": True}},
    }, "spectral")
    assert reference_comparison(name, {
        "operands": {"r_stats": {"output": True}},
    }, None)
