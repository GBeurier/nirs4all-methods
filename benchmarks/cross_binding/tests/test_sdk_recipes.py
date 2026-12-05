"""The SDK recipe declaration of MomentStack agrees with the catalog, the runners that produce its scopes and the profiles it cites.

The exemption is explicit: one Method id, one category and a catalog that declares no C ABI operation. Every other
method, a changed category and a catalog that gains a symbol are refused, so the native canonical obligation returns.
"""

import hashlib
import json
import re
from pathlib import Path

import pytest

from benchmarks.cross_binding import sdk_recipes
from benchmarks.cross_binding.sdk_recipes import (
    FIXTURE,
    FIXTURE_SHA256,
    METHOD,
    RECIPES,
    catalog_surface,
    declared,
    public,
    refusal,
)

REPO = Path(__file__).resolve().parents[3]
CROSS = REPO / "benchmarks" / "cross_binding"
RECIPE = RECIPES[METHOD]


def source(name: str) -> str:
    return (CROSS / name).read_text(encoding="utf-8")


def write_catalog(root: Path, method: str = METHOD, **fields) -> Path:
    yaml = pytest.importorskip("yaml")
    document = {"method_id": method, "abi_symbols": [], "c_surface": "none",
                "parity": {"qualification": {"category": "original", "reason": "x"}}, **fields}
    directory = root / "catalog" / "methods"
    directory.mkdir(parents=True)
    (directory / f"{method}.yaml").write_text(yaml.safe_dump(document), encoding="utf-8")
    return root


def test_the_declaration_is_exactly_the_moment_stack_method():
    assert set(RECIPES) == {METHOD}
    assert declared(METHOD) is RECIPE
    for other in ("models.pls.pls_regression", "aom_pop.linear_ridge_stack", "models.multiblock.so_pls", "", None):
        assert declared(other) is None and public(other) is None
        assert refusal(other, "original")


def test_the_catalog_still_declares_no_c_abi_operation_for_the_method():
    pytest.importorskip("yaml")
    surface = catalog_surface(METHOD)
    assert surface == {"method_id": METHOD, "abi_symbols": [], "c_surface": "none", "category": "original"}
    assert refusal(METHOD, "original") is None


@pytest.mark.parametrize("fields, category, message", [
    ({"abi_symbols": ["n4m_moment_stack_fit"], "c_surface": ["n4m_moment_stack_fit"]}, "original", "C ABI surface"),
    ({"abi_symbols": [], "c_surface": ["n4m_moment_stack_fit"]}, "original", "C ABI surface"),
    ({"c_surface": None}, "original", "C ABI surface"),
    ({}, "reproducible_reference", "validation category"),
    ({}, None, "validation category"),
    ({"parity": {"qualification": {"category": "nonreplayable_reference"}}}, "original", "qualification category"),
    ({"method_id": "models.other"}, "original", "names"),
])
def test_a_catalog_or_category_that_contradicts_the_declaration_refuses_it(tmp_path, fields, category, message):
    root = write_catalog(tmp_path, **fields)
    reason = refusal(METHOD, category, root)
    assert reason and message in reason


def test_a_missing_catalog_entry_refuses_the_declaration(tmp_path):
    assert "cannot be read" in refusal(METHOD, "original", tmp_path)


def test_a_method_that_gains_a_native_role_owes_its_reference_again(tmp_path):
    root = write_catalog(tmp_path)
    assert refusal(METHOD, "original", root) is None
    (root / "catalog" / "methods" / f"{METHOD}.yaml").write_text(
        (root / "catalog" / "methods" / f"{METHOD}.yaml").read_text().replace("abi_symbols: []", "abi_symbols:\n- n4m_x"))
    assert "C ABI surface" in refusal(METHOD, "original", root)


def test_the_fixture_is_the_one_the_runner_and_the_archives_name():
    data = (REPO / FIXTURE).read_bytes()
    assert hashlib.sha256(data).hexdigest() == FIXTURE_SHA256 == RECIPE["fixture"]["sha256"]
    assert json.loads(data)["profile"] == "moment_stack_fixed_roles_v1"
    assert '"--moment-fixture"' in source("run_multiblock_observation_sdk.py")


def test_the_scope_ids_and_protocols_are_the_ones_the_runners_and_the_stager_emit():
    multiblock, stack, stager = (source(name) for name in (
        "run_multiblock_observation_sdk.py", "run_stack_sdk_qualification.py", "stage_spectral_sdk_preview.py"))
    fixed = [name for name, row in RECIPE["scopes"].items() if row["fixture"]]
    default = [name for name, row in RECIPE["scopes"].items() if not row["fixture"]]
    assert fixed == ["fixed-moment-stack-oof-v1", "fixed-moment-stack-heldout-v1"]
    assert default == ["default-single-response-sdk-v1", "default-joint-response-sdk-v1"]
    assert all(f'"{name}"' in multiblock for name in fixed)
    assert all(f'"{name}"' in stack for name in default)
    protocols = {row["protocol"] for row in RECIPE["scopes"].values()}
    assert protocols == {"python-sdk-calibration-output-v1", "python-sdk-feature-output-v1", "python-sdk-stack-v1"}
    assert all(f'"{protocol}"' in stager or f'"{protocol}"' in source("stack_sdk_evidence.py") for protocol in protocols)
    # The recipe step operations are the observer operations of the fixed runner.
    assert [row["step"]["operation"] for row in RECIPE["scopes"].values() if row["fixture"]] == ["base_oof", "heldout_predict"]
    assert '("base_oof", "heldout_predict")' in multiblock
    assert RECIPE["scopes"]["fixed-moment-stack-oof-v1"]["step"]["operator"] == "n4m.ensemble.MomentStack"
    assert "NativeMomentStackRegressor" in source("stack_sdk_evidence.py") + stack + (
        REPO / "bindings/python/src/n4m/_impl/native_sweeps.py").read_text()


def test_the_declared_controls_are_the_ones_the_scopes_record():
    scopes = RECIPE["scopes"]
    assert {name: row["control"]["basis"] for name, row in scopes.items()} == {
        "fixed-moment-stack-oof-v1": "independent_reference", "fixed-moment-stack-heldout-v1": "independent_reference",
        "default-single-response-sdk-v1": "standalone_owner_conformance",
        "default-joint-response-sdk-v1": "standalone_owner_conformance"}
    # A standalone conformance control is never published as independent.
    assert all(row["control"]["operator"] == "numpy.fixed_moment_stack" for row in scopes.values() if row["fixture"])
    assert "numpy.fixed_moment_stack" in source("run_multiblock_observation_sdk.py")


def test_the_twenty_constituent_checks_are_counted_and_credit_nothing():
    checks = RECIPE["constituent_checks"]
    # Per fixed-role scope: 4 out-of-fold and 1 final fit, for each of the Ridge fit and the PLS sweep.
    assert checks["per_scope"] == 2 * (4 + 1) and checks["count"] == checks["per_scope"] * len(checks["scopes"]) == 20
    assert checks["credit"] == "none" and "not a C++ run of MomentStack" in checks["note"]
    assert set(checks["scopes"]) <= set(RECIPE["scopes"]) and all(RECIPE["scopes"][name]["fixture"] for name in checks["scopes"])


def test_the_published_profile_routes_are_the_ones_the_existing_profiles_declare():
    profiles = RECIPE["profiles"]
    assert set(profiles) == {"portable_fixed_ridge_pls_roles_v1", "single", "joint"}
    fixed = re.search(r'ROUTES = \(([^)]*)\)', source("qualify_fixed_stack_roles.py")).group(1)
    assert tuple(re.findall(r'"(\w+)"', fixed)) == profiles["portable_fixed_ridge_pls_roles_v1"]["routes"]
    assert '"models.ensembles.moment_stack", "portable_fixed_ridge_pls_roles_v1"' in source("qualify_fixed_stack_roles.py")
    hosts = re.search(r'HOSTS = \(([^)]*)\)', (REPO / "scripts" / "qualify_stack_hosts.py").read_text()).group(1)
    stack_routes = (*re.findall(r'"(\w+)"', hosts), "wasm")
    assert profiles["single"]["routes"] == profiles["joint"]["routes"] == stack_routes
    assert 'MOMENT: ("single", "joint")' in source("qualify_portable_stacks.py")
    # Every scope is covered by exactly one profile, and the published note says routes credit nothing.
    covered = [name for row in profiles.values() for name in row["scopes"]]
    assert sorted(covered) == sorted(RECIPE["scopes"])
    assert "never unsupported" in RECIPE["profile_note"] and "not covered SDK archive cells" in RECIPE["profile_note"]


def test_the_public_description_is_browser_data_without_a_native_claim():
    shown = public(METHOD)
    assert json.loads(json.dumps(shown, allow_nan=False)) == shown
    assert shown["label"] == "SDK recipe"
    assert [row["id"] for row in shown["scopes"]] == list(RECIPE["scopes"])
    assert {link["href"] for link in shown["documentation"]} == {
        "methods/models_ensembles_moment_stack.html", "parity/portable_stack_recipes.html#fixed-ridge-and-pls-recipe"}
    assert shown["constituentChecks"]["credit"] == "none"
    assert "canonicalReference" not in shown and "native" not in json.dumps(shown["scopes"])
    assert not sdk_recipes.REPO.joinpath("catalog", "methods", f"{METHOD}.yaml").read_text().count("n4m_")
