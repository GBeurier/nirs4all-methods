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
    alternative_row,
    expose_hosted_reference,
    reference_identity,
    refusal,
)
from benchmarks.cross_binding.selector_library_evidence import (
    ADAPTED_PRIMITIVE,
    ALTERNATIVES,
    CANONICAL_CALLABLES,
    CELL_ALTERNATIVES,
    EXPECTED_VERSIONS,
    PYTHON_DEPENDENCIES,
    PYTHON_SOURCES,
    WHOLE_METHOD,
    alternatives,
    declared_methods,
    scope_of,
    third_party_params,
)

PROFILE = "python-sdk-supervised-selection-v1"
ENGINE = {"engine": "dag-ml", "lane": "host_callback", "execution_profile": "strict"}
LEGACY_ENGINE = {"code": "nirs4all.explicit_legacy_engine", "engine": "legacy", "operation": "run", "schema_version": 1}


def runtime(versions, **overrides):
    return {
        "python": "3.11.15", "numpy": "2.4.6", "sdk": "nirs4all", "sdk_version": "1.4.15", "engine": "dag-ml",
        "entrypoint": "nirs4all.run", "sdk_git_commit": "3af160054dbd337ba397271e214d58ecd51e9c83",
        "sdk_source_dirty": False, "reference_versions": versions, "engine_receipt": ENGINE,
        "execution_engine": "dag-ml", **overrides,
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
    assert identity["note"].startswith("nirs4all 1.4.15 · R 4.3.3 via Python 3.11.15. ")
    published = expose_hosted_reference(row(), REFERENCE, REFERENCE_RUNTIME)
    assert (published["name"], published["language"], published["displaySymbol"]) == ("pls", "R", "pls::simpls.fit")
    assert expose_hosted_reference(dict(published), REFERENCE, REFERENCE_RUNTIME) == published


def test_the_canonical_row_is_an_adapted_fit_primitive_of_the_whole_method_policy_not_a_raw_selector():
    identity = reference_identity(REFERENCE, REFERENCE_RUNTIME)
    assert (identity["implementationScope"], identity["adaptedPolicy"]) == (ADAPTED_PRIMITIVE, "_SpaPathPlsReference")
    statement = identity["statement"]
    assert "pls::simpls.fit is the fit primitive inside the Methods qualification selection policy _SpaPathPlsReference" in statement
    assert "whole selection.spa procedure as adapted" in statement and "not a raw R implementation of the selector" in statement
    published = expose_hosted_reference(row(), REFERENCE, REFERENCE_RUNTIME)
    assert (published["implementationScope"], published["adaptedPolicy"]) == (ADAPTED_PRIMITIVE, "_SpaPathPlsReference")
    # The statement reaches the only text the comparison table shows, once, and the row never claims an external warning
    # or an analytical control: the adapted identity is the canonical reference, not a downgraded one.
    assert published["note"].count(statement) == 1
    assert not {"externalWarning", "analyticalControl", "referenceCheck", "nativeCheck"} & published.keys()
    # Every audited adapter names the same kind of identity, so no canonical row can read as a raw package selector.
    assert all(name.startswith("_") and name.endswith("Reference") for name in CANONICAL_CALLABLES)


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
    ("legacy execution", REFERENCE,
     runtime({"R": "4.3.3", "pls": "2.8-5"}, execution_engine="legacy", engine_receipt=LEGACY_ENGINE), "strict DAG-ML"),
    ("unrecorded engine receipt", REFERENCE, runtime({"R": "4.3.3", "pls": "2.8-5"}, engine_receipt={}), "strict DAG-ML"),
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
    # plsVarSel::RC is the stock counterpart of the coefficient cell (an earlier note claimed there was none).
    assert alternatives("selection.variable_select", "variable_select_coef")["plsvarsel"][1] == "plsVarSel::RC"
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


def registry_inventory(directory):
    """Every selector reference adapter of the registry, with the packages its generated R script uses."""
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    found = {}
    for case in qualify.cases():
        reference = registry.get_method(case.registry_method).r_reference(**case.reference_parameters)
        script = reference._r_script(
            directory / "X.csv", directory / "Y.csv", directory / "P.csv", directory / "XP.csv", 40, 16, 1
        )
        calls = {f"{package}::{name}" for package, name in re.findall(r"\b([A-Za-z][A-Za-z0-9.]*)::([A-Za-z][A-Za-z0-9._]*)", script)}
        found[type(reference).__name__] = (reference.language, reference.library_name, calls, script)
    return found


def test_the_audited_reference_table_is_the_registry_inventory(tmp_path):
    inventory = registry_inventory(tmp_path)
    assert set(inventory) == set(CANONICAL_CALLABLES)
    for adapter, (language, library, calls, script) in inventory.items():
        # The script calls exactly one non-base callable, it loads no other package, and that is the declared one.
        external = {call for call in calls if not call.startswith(("stats::", "base::", "utils::"))}
        assert external == {CANONICAL_CALLABLES[adapter]}, adapter
        assert language == "R" and library == CANONICAL_CALLABLES[adapter].partition("::")[0], adapter
        assert not re.search(r"\b(?:library|require|requireNamespace|loadNamespace)\(", script), adapter


def helper_source(adapter):
    """The source of the module-level functions an in-process adapter delegates to (``_compute_indices`` or ``fit``)."""
    import inspect

    source = ""
    for entry in ("_compute_indices", "fit"):
        function = getattr(type(adapter), entry, None)
        for name in getattr(getattr(function, "__code__", None), "co_names", ()):
            target = function.__globals__.get(name)
            if callable(target) and hasattr(target, "__code__") and name.startswith("_") and name.endswith(
                    ("_auswahl", "_via_auswahl", "_pyswarms", "_pyswarms_indices")):
                source += inspect.getsource(target)
    return source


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
            evidence = inspect.getsource(type(adapter)) + body + str(vars(adapter)) + helper_source(adapter)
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
        if run["runtime"].get("execution_engine") not in {"dag-ml", "native"}:
            # Archived legacy-engine runs are historical evidence: they no longer prove an in-n4a identity.
            assert reference_identity(real_recipe, run["runtime"]) is None, path
            assert alternative_identity(run["method"], real_recipe, run["runtime"]) is None, path
            proven["legacy"] = proven.get("legacy", 0) + 1
            continue
        if role == "reference":
            identity = reference_identity(real_recipe, run["runtime"])
            assert identity and (identity["language"], identity["name"]) == ("R", "pls"), path
        else:
            identity = alternative_identity(run["method"], real_recipe, run["runtime"])
            assert identity and identity["symbol"] == real_recipe["pipeline"][0]["operator"], path
        proven[role] += 1
        # The same archive no longer proves the identity once its recorded engine is altered.
        altered = {**run["runtime"], "execution_engine": "legacy"}
        if role == "reference":
            assert reference_identity(real_recipe, altered) is None
        else:
            assert alternative_identity(run["method"], real_recipe, altered) is None
    assert proven["reference"] + proven["third_party"] + proven.get("legacy", 0) >= 70


# --- observed agreement is not algorithm equivalence -------------------------------------------------------------------

def test_every_alternative_row_keeps_the_declared_message_and_reports_no_qualified_equivalence():
    identity = alternative_identity("selection.spa", ALTERNATIVE, ALTERNATIVE_RUNTIME)
    assert (identity["implementationScope"], identity["algorithmEquivalence"]) == (WHOLE_METHOD, "not qualified")
    differing = alternative_row(identity, 3)
    assert differing["note"] == identity["note"] and identity["difference"] in differing["note"]
    assert differing["referenceDelta"] == {"metric": "Different selected columns", "value": 3}
    assert (differing["externalWarning"], differing["referenceCheck"]) == (True, "informational")


def test_zero_differing_columns_is_an_observation_of_one_scenario_kept_apart_from_the_algorithm_claim():
    identity = alternative_identity("selection.spa", ALTERNATIVE, ALTERNATIVE_RUNTIME)
    agreeing = alternative_row(identity, 0)
    # The exact observation survives as a measured zero, never a pass, a fail or an empty delta ...
    assert agreeing["referenceDelta"] == {"metric": "Different selected columns", "value": 0}
    assert agreeing["referenceCheck"] == "informational" and "fail" not in json.dumps(agreeing).casefold().replace("failure", "")
    # ... and is worded as an observation, then followed by the unchanged declared difference.
    assert "Observed on this scenario: the same selected columns as the canonical procedure (0 differ)" in agreeing["note"]
    assert "does not qualify the algorithm as equivalent" in agreeing["note"]
    assert agreeing["note"].endswith(identity["difference"])
    # The algorithm claim and the warning are the same as for a differing row: a lucky scenario changes neither.
    assert agreeing["algorithmEquivalence"] == "not qualified" and agreeing["externalWarning"] is True


def test_no_declared_alternative_is_qualified_as_the_canonical_selector():
    """The canonical is replaced only by a whole selector with the same algorithm, settings and controlled random stream
    that both the CLI and the n4a mode qualify. Every declared alternative states a difference, so none is."""
    scopes = set()
    for method in declared_methods():
        for registry_id, declared in ([(None, ALTERNATIVES[method])] if method in ALTERNATIVES else
                                      CELL_ALTERNATIVES[method].items()):
            for alternative, (_, _, _, difference) in declared.items():
                assert difference.startswith("Stock ") or "Octave-bridged" in difference or "Monte Carlo" in difference
                assert "canonical" in difference
                scopes.add(scope_of(method, alternative, registry_id))
    assert scopes == {WHOLE_METHOD, ADAPTED_PRIMITIVE}
    # pyswarms supplies only the optimizer; the fitness is harness code (its row says so, see the pyswarms test below).
    assert scope_of("selection.pso", "pyswarms") == ADAPTED_PRIMITIVE
    with pytest.raises(KeyError):
        scope_of("selection.pso", "auswahl")


# --- Python-hosted alternatives (auswahl, pyswarms) --------------------------------------------------------------------

AUSWAHL = PYTHON_SOURCES["auswahl"]
AUSWAHL_PROOF = {"origin": AUSWAHL["origin"], "revision": AUSWAHL["revision"], "checkout_clean": True,
                 "source_sha256": "a" * 64, "dependencies": dict(PYTHON_DEPENDENCIES)}
PYSWARMS_PROOF = {"record_verified": True, "files_verified": 80, "dependencies": dict(PYTHON_DEPENDENCIES)}


def python_alternative(method, registry_id, operator, alternative, package, proof, **overrides):
    versions = EXPECTED_VERSIONS[alternative]
    receipt = {"alternative": alternative, "python": versions["Python"], "numpy": "1.26.4",
               "reference_provenance": {package: proof}, **overrides}
    return recipe(operator, "third_party", method, registry_id, alternative=alternative), runtime(versions, **receipt)


def test_an_auswahl_alternative_publishes_its_pinned_source_and_the_python_host():
    bad, good = python_alternative("selection.vissa", "vissa_select", "auswahl::VISSA", "auswahl", "auswahl", AUSWAHL_PROOF)
    identity = alternative_identity("selection.vissa", bad, good)
    assert (identity["name"], identity["language"], identity["version"], identity["symbol"]) == (
        "auswahl", "Python", "0.9.0", "auswahl::VISSA")
    assert "Python 3.11.14 · source ff7ad99e (withdrawn upstream; local git checkout, no installable release)" in identity["note"]
    assert identity["implementationScope"] == WHOLE_METHOD


@pytest.mark.parametrize("name,proof,reason", [
    ("another revision", {**AUSWAHL_PROOF, "revision": "0" * 40}, "does not prove the clean"),
    ("dirty checkout", {**AUSWAHL_PROOF, "checkout_clean": False}, "does not prove the clean"),
    ("another origin", {**AUSWAHL_PROOF, "origin": "https://example.invalid/auswahl.git"}, "does not prove the clean"),
    ("another sklearn", {**AUSWAHL_PROOF, "dependencies": {**PYTHON_DEPENDENCIES, "scikit-learn": "1.9.1"}}, "differ from the qualified"),
    ("no dependencies", {key: value for key, value in AUSWAHL_PROOF.items() if key != "dependencies"}, "differ from the qualified"),
    ("no proof", None, "no source provenance"),
])
def test_an_auswahl_alternative_is_refused_without_its_source_proof(name, proof, reason):
    bad_recipe, bad_runtime = python_alternative("selection.vissa", "vissa_select", "auswahl::VISSA", "auswahl", "auswahl", proof)
    assert reason in refusal(bad_recipe, bad_runtime, "third_party", "selection.vissa"), name
    assert alternative_identity("selection.vissa", bad_recipe, bad_runtime) is None


def test_a_python_alternative_must_have_run_in_the_interpreter_the_receipt_names():
    bad_recipe, bad_runtime = python_alternative(
        "selection.vissa", "vissa_select", "auswahl::VISSA", "auswahl", "auswahl", AUSWAHL_PROOF, python="3.11.15")
    assert "is not the interpreter that ran the SDK" in refusal(bad_recipe, bad_runtime, "third_party", "selection.vissa")


def test_pyswarms_is_an_adapted_primitive_whose_row_says_the_fitness_is_harness_code():
    good_recipe, good_runtime = python_alternative(
        "selection.pso", "pso_select", "pyswarms::BinaryPSO", "pyswarms", "pyswarms", PYSWARMS_PROOF)
    identity = alternative_identity("selection.pso", good_recipe, good_runtime)
    assert (identity["implementationScope"], identity["version"], identity["language"]) == (ADAPTED_PRIMITIVE, "1.3.0", "Python")
    assert "the fitness and the selection policy are harness code, so this row is not a raw pyswarms implementation" in identity["note"]
    for proof in ({**PYSWARMS_PROOF, "record_verified": False}, {**PYSWARMS_PROOF, "dependencies": {"numpy": "2.4.6"}}):
        bad_recipe, bad_runtime = python_alternative(
            "selection.pso", "pso_select", "pyswarms::BinaryPSO", "pyswarms", "pyswarms", proof)
        assert alternative_identity("selection.pso", bad_recipe, bad_runtime) is None


# --- a new run records its real shape and names the registry defaults it asserts ---------------------------------------

def test_a_new_third_party_run_carries_the_real_shape_and_names_its_ambient_registry_defaults():
    registry = pytest.importorskip("benchmarks.parity_timing.registry")
    qualify = pytest.importorskip("benchmarks.cross_binding.qualify_registry_selectors")
    seen = {}
    for case in qualify.cases():
        spec = registry.get_method(case.registry_method)
        shape = case.inputs["X"].shape
        params, ambient = third_party_params(spec, case, shape)
        assert (params["n_samples"], params["n_features"]) == shape
        # The case's own parameters win over the registry cell, and the registry cell is never silently merged.
        assert all(params[key] == value for key, value in case.reference_parameters.items())
        assert set(ambient) == set(spec.cell_params) - set(case.reference_parameters) - {"n_samples", "n_features"}
        assert all(params[key] == value for key, value in ambient.items())
        seen[case.registry_method] = ambient
    # Only vip_spa leaves a registry default the case does not set: the auswahl VIP_SPA ``seed`` (7), which its
    # adapter accepts but never uses (measured: no change from 7 to 0 or 123 on both scopes).
    assert {name: ambient for name, ambient in seen.items() if name in {
        "vip_spa_select", "vissa_select", "irf_select", "random_frog_select", "pso_select"}} == {
        "vip_spa_select": {"seed": 7}, "vissa_select": {}, "irf_select": {}, "random_frog_select": {}, "pso_select": {}}


# --- the source proof the runner records ------------------------------------------------------------------------------

def test_the_distribution_proof_verifies_every_recorded_file_and_catches_an_altered_one(tmp_path, monkeypatch):
    import base64
    import hashlib
    import importlib

    runner = pytest.importorskip("benchmarks.cross_binding.run_selector_qualification")
    package = tmp_path / "fakepkg"
    package.mkdir()
    (package / "__init__.py").write_text("VALUE = 1\n")
    digest = base64.urlsafe_b64encode(hashlib.sha256((package / "__init__.py").read_bytes()).digest()).rstrip(b"=").decode()
    info = tmp_path / "fakepkg-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: fakepkg\nVersion: 1.0\n")
    (info / "RECORD").write_text(f"fakepkg/__init__.py,sha256={digest},10\nfakepkg-1.0.dist-info/RECORD,,\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setitem(runner.PYTHON_SOURCES, "fakepkg", {"origin": "installed distribution", "note": "test"})
    importlib.invalidate_caches()
    proof = runner.source_proof("fakepkg")
    assert (proof["record_verified"], proof["files_verified"]) == (True, 1)
    assert set(proof["dependencies"]) == set(PYTHON_DEPENDENCIES)
    (package / "__init__.py").write_text("VALUE = 2\n")
    with pytest.raises(RuntimeError, match="does not match the distribution RECORD"):
        runner.source_proof("fakepkg")


@pytest.mark.parametrize("package", ["auswahl", "pyswarms"])
def test_a_real_python_alternative_proves_its_source_in_the_qualified_runtime(package):
    import importlib.util

    runner = pytest.importorskip("benchmarks.cross_binding.run_selector_qualification")
    if importlib.util.find_spec(package) is None:
        pytest.skip(f"{package} is not importable here")
    proof = runner.source_proof(package)
    if proof["dependencies"] != PYTHON_DEPENDENCIES:
        pytest.skip("not the qualified NumPy 1.26.4 / SciPy 1.11.4 / scikit-learn 1.4.2 runtime")
    # The receipt the runner would write must satisfy the gate that stages it.
    import platform

    from benchmarks.cross_binding.hosted_reference import _python_provenance
    assert _python_provenance(package, {"reference_provenance": {package: proof}, "python": platform.python_version()}) is None
    if package == "auswahl":
        assert (proof["origin"], proof["revision"], proof["checkout_clean"]) == (
            PYTHON_SOURCES["auswahl"]["origin"], PYTHON_SOURCES["auswahl"]["revision"], True)
    else:
        assert proof["record_verified"] is True and proof["files_verified"] > 0
