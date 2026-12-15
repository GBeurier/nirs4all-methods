"""Semantic checks for the catalog verdict and reference routes."""

from catalog.scripts.validation_status import (
    direct_native_reference,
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


def test_native_reference_requires_a_direct_edge_to_the_independent_implementation():
    revision = "a" * 40
    row = {
        "canonical_reference": "spectral_reference",
        "operands": {"python_roles": {"output": True},
                     "native_c_abi": {"output": True, "language": "C++", "status": "measured",
                                        "library_revision": revision, "library_sha256": "b" * 64},
                     "spectral_reference": {"output": True, "library": "SciPy", "status": "measured"}},
        "comparisons": [{"left": "python_roles", "right": "spectral_reference", "status": "pass"}],
    }
    assert not direct_native_reference(row, revision)
    row["comparisons"][0]["left"] = "native_c_abi"
    assert direct_native_reference(row, revision)
    assert not direct_native_reference(row, "0" * 40)
    row["operands"]["native_c_abi"]["status"] = "execution_error"
    assert not direct_native_reference(row, revision)
    row["operands"]["native_c_abi"]["status"] = "measured"
    row["operands"]["spectral_reference"]["library"] = "n4m"
    assert not direct_native_reference(row, revision)


def test_original_is_scoped_to_the_verified_registry_routes():
    declaration = {"evidence": {"registry_ids": ["scars_select"], "profiles": []}}
    cell = dict(status="native_invariant", source_kind="analytic_original",
                registry_id="scars_select", original_test="test_scars",
                matched_profile_id=None, direct_reference=False, variants=[])
    verdict = method_validation(declaration, [cell], accepted=True)
    assert (verdict["category"], verdict["status"]) == ("original", "validated")
    declaration["evidence"]["registry_ids"] = ["variable_select_coef", "variable_select_vip"]
    cell["registry_id"] = "variable_select_coef"
    assert method_validation(declaration, [cell], accepted=True)["status"] == "pending"
