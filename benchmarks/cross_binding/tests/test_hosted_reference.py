"""The R or Octave identity behind a Python-hosted selector operand is named only when the archive proves it."""

import json
import os
import re
from pathlib import Path
from zipfile import ZipFile

import pytest

from benchmarks.cross_binding.hosted_reference import (
    HostedReferenceError,
    alternative_identity,
    expose_hosted_reference,
    reference_identity,
    refusal,
)
from benchmarks.cross_binding.selector_library_evidence import (
    ALTERNATIVES,
    CANONICAL_CALLABLES,
    CELL_ALTERNATIVES,
    EXPECTED_VERSIONS,
    alternatives,
    declared_methods,
)

PROFILE = "python-sdk-supervised-selection-v1"
ENGINE = {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy", "operation": "run", "schema_version": 1}


def runtime(versions, **overrides):
    return {
        "python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15", "engine": "legacy",
        "entrypoint": "nirs4all.run", "sdk_git_commit": "3af160054dbd337ba397271e214d58ecd51e9c83",
        "sdk_source_dirty": False, "reference_versions": versions, "engine_receipt": ENGINE, **overrides,
    }


def recipe(operator, operand, method="selection.spa", registry_id="spa_select", **node):
    return {
        "language": "python", "profile": PROFILE,
        "pipeline": [
            {"id": "test", "kind": "selector", "method": method, "registry_id": registry_id, "operator": operator,
             "operand": operand, "params": {"n_components": 2}, **node},
            {"id": "observe", "kind": "selection_observer", "operator": "qualification_capture_selection"},
        ],
    }


REFERENCE = recipe("_SpaPathPlsReference", "reference")
REFERENCE_RUNTIME = runtime({"R": "4.3.3", "pls": "2.8-5"})
ALTERNATIVE = recipe("plsVarSel::spa_pls", "third_party", alternative="plsvarsel")
ALTERNATIVE_RUNTIME = runtime({"R": "4.3.3", "plsVarSel": "0.10.0"}, alternative="plsvarsel")


def row(**overrides):
    return {"name": "R pls", "symbol": "_SpaPathPlsReference", "version": "2.8-5", "language": "Python",
            "status": "measured", "note": "nirs4all 1.4.15 · R 4.3.3 via Python 3.11.15", **overrides}


def test_the_receipt_names_r_pls_and_keeps_the_adapter_as_the_policy():
    identity = reference_identity(REFERENCE, REFERENCE_RUNTIME)
    assert (identity["name"], identity["language"], identity["version"]) == ("pls", "R", "2.8-5")
    # The harness class is the selection policy; the external callable is the pls primitive its script calls.
    assert (identity["symbol"], identity["displaySymbol"]) == ("_SpaPathPlsReference", "pls::simpls.fit")
    assert identity["note"] == "nirs4all 1.4.15 · R 4.3.3 via Python 3.11.15"
    published = expose_hosted_reference(row(), REFERENCE, REFERENCE_RUNTIME)
    assert (published["name"], published["language"], published["displaySymbol"]) == ("pls", "R", "pls::simpls.fit")
    assert expose_hosted_reference(dict(published), REFERENCE, REFERENCE_RUNTIME) == published


def test_the_version_is_the_receipt_not_the_static_adapter_attribute():
    # The registry adapter class declares pls "2.8.5"; R's own DESCRIPTION says 2.8-5 and the receipt records that.
    assert reference_identity(REFERENCE, runtime({"R": "4.3.3", "pls": "2.9-0"}))["version"] == "2.9-0"
    with pytest.raises(HostedReferenceError, match="disagrees with the archive"):
        expose_hosted_reference(row(version="2.8.5"), REFERENCE, REFERENCE_RUNTIME)


def test_a_declared_alternative_publishes_its_callable_language_and_difference():
    identity = alternative_identity("selection.spa", ALTERNATIVE, ALTERNATIVE_RUNTIME)
    assert (identity["name"], identity["symbol"], identity["language"], identity["version"]) == (
        "plsVarSel", "plsVarSel::spa_pls", "R", "0.10.0")
    assert identity["note"].startswith("nirs4all 1.4.15 · R 4.3.3. Stock SPA uses Monte Carlo")
    octave = recipe("libPLS::carspls", "third_party", "selection.cars", "cars_select", alternative="libpls")
    identity = alternative_identity("selection.cars", octave, runtime(EXPECTED_VERSIONS["libpls"], alternative="libpls"))
    assert (identity["language"], identity["version"]) == ("Octave", "1.95")


@pytest.mark.parametrize("name,bad_recipe,bad_runtime,reason", [
    ("unaudited adapter", recipe("_SpaPathPlsReference2", "reference"), REFERENCE_RUNTIME, "not an audited"),
    ("the binding operand", recipe("n4m.roles.SPA", "binding"), REFERENCE_RUNTIME, "not a Python-hosted"),
    ("another SDK profile", {**REFERENCE, "profile": "other"}, REFERENCE_RUNTIME, "not a Python-hosted"),
    ("not Python", {**REFERENCE, "language": "R"}, REFERENCE_RUNTIME, "not a Python-hosted"),
    ("non-legacy engine", REFERENCE, runtime({"R": "4.3.3", "pls": "2.8-5"}, engine="dag"), "legacy engine"),
    ("unrecorded engine receipt", REFERENCE, runtime({"R": "4.3.3", "pls": "2.8-5"}, engine_receipt={}), "legacy engine"),
    ("dirty checkout", REFERENCE, runtime({"R": "4.3.3", "pls": "2.8-5"}, sdk_source_dirty=True), "clean"),
    ("no receipt versions", REFERENCE, runtime(None), "version pair"),
    ("a third receipt entry", REFERENCE, runtime({"R": "4.3.3", "pls": "2.8-5", "MASS": "7.3"}), "version pair"),
    ("placeholder version", REFERENCE, runtime({"R": "4.3.3", "pls": "unknown"}), "version pair"),
    ("receipt without pls", REFERENCE, runtime({"R": "4.3.3", "mdatools": "0.15.0"}), "does not record R and pls"),
    ("Python host for an R adapter", REFERENCE, runtime({"scipy": "1.17.1", "pls": "2.8-5"}), "does not record R and pls"),
])
def test_a_reference_identity_is_refused_without_every_proof(name, bad_recipe, bad_runtime, reason):
    assert reason in refusal(bad_recipe, bad_runtime), name
    assert reference_identity(bad_recipe, bad_runtime) is None
    # A row that stays Python-hosted is kept; one that claims R without the proof is refused rather than published.
    assert expose_hosted_reference(row(), bad_recipe, bad_runtime) == row()
    if bad_recipe["profile"] == PROFILE and bad_recipe["language"] == "python":
        with pytest.raises(HostedReferenceError, match="claims R"):
            expose_hosted_reference(row(language="R"), bad_recipe, bad_runtime)
    else:
        # Another profile or an R-hosted recipe is not this helper's to judge: its rows pass through untouched.
        assert expose_hosted_reference(row(language="R"), bad_recipe, bad_runtime) == row(language="R")


@pytest.mark.parametrize("name,bad_recipe,bad_runtime,reason", [
    ("undeclared alternative", ALTERNATIVE, runtime({"R": "4.3.3", "plsVarSel": "0.10.0"}, alternative="enpls"), "not a declared"),
    ("alternative not in the recipe", ALTERNATIVE, runtime({"R": "4.3.3", "plsVarSel": "0.10.0"}), "not a declared"),
    ("another callable", recipe("plsVarSel::mcuve_pls", "third_party", alternative="plsvarsel"), ALTERNATIVE_RUNTIME,
     "not the declared R plsVarSel::spa_pls"),
    ("wrong host language", ALTERNATIVE, runtime({"Octave": "10.3.0", "plsVarSel": "0.10.0"}, alternative="plsvarsel"),
     "not the declared R"),
    ("package missing from the receipt", ALTERNATIVE, runtime({"R": "4.3.3", "enpls": "6.1.1"}, alternative="plsvarsel"),
     "not the declared R"),
    ("unpinned package version", ALTERNATIVE, runtime({"R": "4.3.3", "plsVarSel": "0.11.0"}, alternative="plsvarsel"),
     "pinned runtime"),
    ("unpinned host version", ALTERNATIVE, runtime({"R": "4.4.0", "plsVarSel": "0.10.0"}, alternative="plsvarsel"),
     "pinned runtime"),
])
def test_an_alternative_identity_is_refused_without_every_proof(name, bad_recipe, bad_runtime, reason):
    assert reason in refusal(bad_recipe, bad_runtime, "third_party", "selection.spa"), name
    assert alternative_identity("selection.spa", bad_recipe, bad_runtime) is None


def test_the_variable_select_cells_declare_their_own_stock_callable():
    assert alternatives("selection.variable_select", "variable_select_sr")["plsvarsel"][1] == "plsVarSel::SR"
    assert alternatives("selection.variable_select", "variable_select_vip")["plsvarsel"][1] == "plsVarSel::VIP"
    assert alternatives("selection.variable_select", "variable_select_coef") == {}
    assert alternatives("selection.variable_select") == {}
    assert set(declared_methods()) == {*ALTERNATIVES, *CELL_ALTERNATIVES}


def test_declared_differences_say_what_differs_and_never_claim_equivalence():
    for method in declared_methods():
        cells = CELL_ALTERNATIVES.get(method, {"": ALTERNATIVES.get(method)}).values()
        for declared in cells:
            for alternative, (package, symbol, language, difference) in declared.items():
                assert symbol.startswith(package + "::") and alternative in EXPECTED_VERSIONS, (method, alternative)
                assert language in EXPECTED_VERSIONS[alternative] and package in EXPECTED_VERSIONS[alternative]
                assert "canonical" in difference and re.search(r"\bStock\b|Octave-bridged|ensemble|Monte Carlo", difference)
                assert "identical" not in difference.casefold() and "equivalent" not in difference.casefold()


def registry_inventory():
    """Every selector reference adapter of the registry, with the packages its generated R script uses."""
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    found = {}
    for case in qualify.cases():
        reference = registry.get_method(case.registry_method).r_reference(**case.reference_parameters)
        script = reference._r_script(Path("X.csv"), Path("Y.csv"), Path("P.csv"), Path("XP.csv"), 40, 16, 1)
        calls = {f"{package}::{name}" for package, name in re.findall(r"\b([A-Za-z][A-Za-z0-9.]*)::([A-Za-z][A-Za-z0-9._]*)", script)}
        found[type(reference).__name__] = (reference.language, reference.library_name, calls, script)
    return found


def test_the_audited_reference_table_is_the_registry_inventory():
    inventory = registry_inventory()
    assert set(inventory) == set(CANONICAL_CALLABLES)
    for adapter, (language, library, calls, script) in inventory.items():
        # The script calls exactly one non-base callable, it loads no other package, and that is the declared one.
        external = {call for call in calls if not call.startswith(("stats::", "base::", "utils::"))}
        assert external == {CANONICAL_CALLABLES[adapter]}, adapter
        assert language == "R" and library == CANONICAL_CALLABLES[adapter].partition("::")[0], adapter
        assert not re.search(r"\b(?:library|require|requireNamespace|loadNamespace)\(", script), adapter


def test_every_declared_alternative_is_an_adapter_that_calls_its_callable():
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    import inspect

    checked = 0
    for case in qualify.cases():
        declared = alternatives(case.method, case.registry_method)
        spec = registry.get_method(case.registry_method)
        factories = dict(spec.extra_references)
        assert set(declared) <= set(factories), (case.registry_method, set(declared) - set(factories))
        params = {**spec.cell_params, **case.reference_parameters}
        for alternative, (package, symbol, language, _) in declared.items():
            adapter = factories[alternative](**params)
            assert adapter is not None, (case.registry_method, alternative)
            assert adapter.library_name == package and adapter.language.casefold() in {language.casefold(), "matlab"}
            # The adapter names the stock function in its R or Octave body, its class source or its bound expression.
            body = adapter._r_call(40, 16) if hasattr(adapter, "_r_call") else ""
            evidence = inspect.getsource(type(adapter)) + body + str(vars(adapter))
            assert symbol.partition("::")[2].casefold() in evidence.casefold(), (case.registry_method, alternative, symbol)
            checked += 1
    assert checked >= 38


STAGE = Path(os.environ.get(
    "N4M_SELECTOR_RUNS", "/mnt/d/workspace/n4m-candidate-e1168a37.IRcSCz/external-live-reference-qualification/runs/selectors"))


@pytest.mark.skipif(not STAGE.is_dir(), reason="the real selector archives are not mounted")
def test_real_selector_archives_prove_their_hosted_identities():
    proven = {"reference": 0, "third_party": 0}
    for path in sorted(STAGE.rglob("*.n4a")):
        with ZipFile(path) as archive:
            run = json.loads(archive.read("run.json"))
            real_recipe = json.loads(archive.read("recipe.json"))
        role = run["role"]
        if role == "binding" or real_recipe["profile"] != PROFILE:
            continue
        if role == "reference":
            identity = reference_identity(real_recipe, run["runtime"])
            assert identity and (identity["language"], identity["name"]) == ("R", "pls"), path
        else:
            identity = alternative_identity(run["method"], real_recipe, run["runtime"])
            assert identity and identity["symbol"] == real_recipe["pipeline"][0]["operator"], path
        proven[role] += 1
        # The same archive no longer proves the identity once its recorded engine is altered.
        altered = {**run["runtime"], "engine": "dag"}
        if role == "reference":
            assert reference_identity(real_recipe, altered) is None
        else:
            assert alternative_identity(run["method"], real_recipe, altered) is None
    assert proven["reference"] >= 56 and proven["third_party"] >= 14
