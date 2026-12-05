"""The release matrix of an SDK recipe: a scoped proof replaces the canonical C++ obligation, and nothing else changes.

The synthetic archives hold the exact recorded shapes of the four MomentStack scopes (recipe step, output names and
partitions, controls, fixture digest). The negative cases show that every other method keeps its native canonical
obligation and that an unpublished, altered or contradicted declaration never waives it.
"""

import copy
import hashlib
import json
import os
import zipfile
from pathlib import Path

import pytest

from benchmarks.cross_binding import sdk_recipes
from benchmarks.cross_binding.sdk_recipes import FIXTURE_SHA256, METHOD, RECIPES, public
from scripts.sdk_release_matrix import build_matrix, native_obligations

SHA = "a" * 64
OTHER = "models.regularized.ridge"
SDK = {"sdk": "nirs4all", "sdk_version": "1.4.15", "entrypoint": "nirs4all.run"}
FIXED = ("fixed-moment-stack-oof-v1", "fixed-moment-stack-heldout-v1")
DEFAULT = ("default-single-response-sdk-v1", "default-joint-response-sdk-v1")


def write_archive(path: Path, method: str, scenario: str, role: str, runtime: dict, pipeline: list, outputs: list,
                  fixture: str | None = None, dataset: bytes = b'{"fit": [1], "evaluate": [2]}') -> None:
    members = {
        "dataset.json": dataset,
        "recipe.json": json.dumps({"language": "Python", "pipeline": pipeline,
                                   **({"data_fixture_sha256": fixture} if fixture else {})}).encode(),
        "run.json": json.dumps({"method": method, "scenario": scenario, "mode": "in-n4a", "role": role,
                                "runtime": runtime}).encode(),
        "result.json": json.dumps({"outputs": outputs, "metrics": {}}).encode(),
    }
    manifest = {"container_id": path.stem, "members": [
        {"path": name, "sha256": hashlib.sha256(data).hexdigest()} for name, data in members.items()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, data in members.items():
            archive.writestr(name, data)


def scope_files(root: Path, name: str, **change) -> tuple[dict, dict]:
    """Write the primary and control archives of one declared scope and return its index case and scenario."""
    row = RECIPES[METHOD]["scopes"][name]
    fixed = row["fixture"]
    step = change.get("step", dict(row["step"]))
    outputs = change.get("outputs", [{"name": out, "input_partition": part,
                                      **({"response_ids": ["y"] * row["responses"]} if "responses" in row else {})}
                                     for out, part in row["outputs"].items()])
    fixture = change.get("fixture", FIXTURE_SHA256 if fixed else None)
    primary_runtime = {**SDK, "engine": "legacy" if fixed else "dag-ml", "native_library_sha256": SHA,
                       "build_profile": "dev-release"}
    write_archive(root / f"{METHOD}/{name}/python-binding.n4a", METHOD, name, change.get("role", "binding"),
                  primary_runtime, [step], outputs, fixture)
    if fixed:
        control_step = {**row["step"], "operator": change.get("control_operator", "numpy.fixed_moment_stack")}
        control_runtime = {**SDK, "engine": "legacy"}
    else:
        control_step = {**row["step"], "qualification_route": change.get("route", "standalone")}
        control_runtime = {"engine": change.get("control_engine", "standalone"), "python": "3.11"}
    if "control" not in change:
        write_archive(root / f"{METHOD}/{name}/python-reference.n4a", METHOD, name, change.get("control_role", "reference"),
                      control_runtime, [control_step], outputs, fixture)
    case = {"id": name, "kind": change.get("kind", row["kind"]), "language": "Python",
            "native": f"{METHOD}/{name}/python-binding.n4a", "reference": f"{METHOD}/{name}/python-reference.n4a",
            "comparison": {"status": change.get("verdict", "pass")}}
    scenario = {"id": name, "comparisonProtocol": change.get("protocol", row["protocol"]),
                "status": change.get("verdict", "pass"), "native": {"referenceCheck": "pass"},
                "reference": {"name": "Control", "language": "Python"}, "libraries": [], "variants": []}
    return case, scenario


@pytest.fixture
def site(tmp_path):
    """A synthetic evidence root holding the four declared scopes, plus a real native original method."""
    sdk, native = tmp_path / "sdk", tmp_path / "native"
    native.mkdir()
    cases, scenarios = [], []
    for name in (*FIXED, *DEFAULT):
        case, scenario = scope_files(sdk, name)
        cases.append(case)
        scenarios.append(scenario)
    index = {METHOD: {"cases": cases, "scenarios": scenarios, "sdkRecipe": public(METHOD)}}
    (sdk / "index.json").write_text(json.dumps(index))
    (native / "native-variant-registry-diagnostics-v1.json").write_text(json.dumps({"builds": {"dev-release": SHA}}))
    native_canonical = {"kind": "native", "measurement": {"name": "n4m", "language": "C++", "status": "Reference"}}
    composition = {"methods": [
        {"id": METHOD, "validation": {"category": "original"}, "sdkRecipe": public(METHOD), "scenarios": []},
        {"id": OTHER, "validation": {"category": "original"}, "scenarios": [],
         "canonicalReference": {**native_canonical, "measurement": {**native_canonical["measurement"], "symbol": OTHER}}},
    ]}
    catalog = {name: {"validation": {"category": "original"}, "binding_checks": []} for name in (METHOD, OTHER)}
    return sdk, native, composition, catalog


def build(site):
    sdk, native, composition, catalog = site
    return build_matrix(sdk, composition, native, catalog, "f" * 40)


def edit_index(sdk, change):
    index = json.loads((sdk / "index.json").read_bytes())
    change(index[METHOD])
    (sdk / "index.json").write_text(json.dumps(index))


def kinds(matrix, method=METHOD):
    return sorted({(gap["kind"], gap["route"]) for gap in matrix["methods"][method]["gaps"]
                   if gap["kind"] in {"canonical_reference", "sdk_recipe"}})


def test_each_declared_scope_is_proven_and_the_native_canonical_obligation_is_replaced(site):
    matrix = build(site)
    assert matrix["errors"] == [], matrix["errors"]
    row = matrix["methods"][METHOD]
    recipe = row["sdk_recipe"]
    assert recipe["status"] == "proven" and row["canonical_reference"] is None
    assert set(recipe["scopes"]) == set(RECIPES[METHOD]["scopes"])
    assert all(proof["status"] == "proven" for proof in recipe["scopes"].values())
    assert kinds(matrix) == []
    assert matrix["summary"]["sdk_recipes"] == {METHOD: {"status": "proven", "proven": 4}}
    assert matrix["summary"]["cells"]["sdk_recipe"] == {"proven": 4}
    assert recipe["catalog"]["c_surface"] == "none" and recipe["catalog"]["abi_symbols"] == []
    assert recipe["fixture"]["sha256"] == FIXTURE_SHA256


def test_the_proof_records_the_roles_the_archives_hold_and_the_basis_of_each_control(site):
    scopes = build(site)["methods"][METHOD]["sdk_recipe"]["scopes"]
    oof, heldout = scopes[FIXED[0]], scopes[FIXED[1]]
    assert oof["role"] == "fold_local_oof_base_predictions" and oof["outputs"] == {"oof_base_predictions": "fit"}
    assert heldout["role"] == "heldout_stacked_predictions" and heldout["outputs"] == {"heldout_response_values": "evaluate"}
    assert oof["fixture_sha256"] == heldout["fixture_sha256"] == FIXTURE_SHA256
    for name in FIXED:
        assert scopes[name]["control"]["basis"] == "independent_reference" and scopes[name]["control"]["independent"]
    for name in DEFAULT:
        # A standalone conformance run is a control; it is never published as an independent reference.
        assert scopes[name]["control"]["basis"] == "standalone_owner_conformance"
        assert scopes[name]["control"]["independent"] is False
        assert scopes[name]["outputs"] == {"oof_prediction": "fit", "heldout_prediction": "evaluate"}
    assert scopes[DEFAULT[0]]["primary"]["engine"]["engine"] == "dag-ml"


def test_unmeasured_recipe_routes_stay_missing_and_the_profile_routes_credit_nothing(site):
    matrix = build(site)
    row = matrix["methods"][METHOD]
    missing = {(gap["kind"], gap["scope"], gap["route"]) for gap in row["gaps"]}
    for name in RECIPES[METHOD]["scopes"]:
        for route in ("r", "js_wasm", "octave", "rust_linked", "rust_dynamic"):
            assert ("binding", name, route) in missing
    assert not row["complete"] and matrix["summary"]["gaps"].get("canonical_reference", 0) == 1 * 2  # only the other method's
    scope = next(item for item in row["scopes"] if item["id"] == FIXED[0])
    assert scope["bindings"]["python"]["status"] == "covered_by_primary_sdk_run"
    assert all(scope["bindings"][route]["status"] == "missing" for route in ("r", "js_wasm", "octave"))
    recipe = row["sdk_recipe"]
    assert "never unsupported" in recipe["profile_note"]
    assert set(recipe["profiles"]["portable_fixed_ridge_pls_roles_v1"]["routes"]) >= {"r", "js_wasm", "octave"}
    # The profile routes are declarations: the same routes stay missing cells.
    assert scope["bindings"]["rust_linked"]["primary_sdk_run"] is None


def test_the_twenty_cpp_component_checks_are_recorded_beside_the_recipe_and_credit_no_scope(site):
    row = build(site)["methods"][METHOD]
    checks = row["sdk_recipe"]["constituent_checks"]
    assert checks["count"] == 20 and checks["credit"] == "none"
    assert "cpp_native" not in {key for scope in row["scopes"] for key in scope if scope[key] == {"status": "covered"}}
    assert all(scope["cpp_native"] == {"status": "missing", "required": False} for scope in row["scopes"])
    assert all(scope["reference"]["required"] is False for scope in row["scopes"])


MUTATIONS = {
    "wrong operation": (FIXED[0], {"step": {**RECIPES[METHOD]["scopes"][FIXED[0]]["step"], "operation": "heldout_predict"}}),
    "operator of the control": (FIXED[1], {"step": {**RECIPES[METHOD]["scopes"][FIXED[1]]["step"], "operator": "numpy.x"}}),
    "output partition swapped": (FIXED[0], {"outputs": [{"name": "oof_base_predictions", "input_partition": "evaluate"}]}),
    "output name swapped": (FIXED[1], {"outputs": [{"name": "oof_base_predictions", "input_partition": "evaluate"}]}),
    "extra output": (FIXED[1], {"outputs": [{"name": "heldout_response_values", "input_partition": "evaluate"},
                                            {"name": "other", "input_partition": "fit"}]}),
    "another fixture": (FIXED[0], {"fixture": "0" * 64}),
    "no fixture": (FIXED[1], {"fixture": None}),
    "primary is the reference role": (FIXED[0], {"role": "reference"}),
    "protocol of another scope": (FIXED[0], {"protocol": "python-sdk-feature-output-v1"}),
    "comparison failed": (FIXED[1], {"verdict": "fail"}),
    "kind is not the declared one": (DEFAULT[0], {"kind": "prediction"}),
    "control is not a reference run": (FIXED[0], {"control_role": "third_party"}),
    "independent control operator changed": (FIXED[0], {"control_operator": "sklearn.Ridge"}),
    "standalone control route changed": (DEFAULT[0], {"route": "dag-ml"}),
    "standalone control is an SDK engine": (DEFAULT[1], {"control_engine": "dag-ml"}),
    "joint scope holds one response": (DEFAULT[1], {"outputs": [
        {"name": "oof_prediction", "input_partition": "fit", "response_ids": ["y"]},
        {"name": "heldout_prediction", "input_partition": "evaluate", "response_ids": ["y"]}]}),
    "single scope holds two responses": (DEFAULT[0], {"outputs": [
        {"name": "oof_prediction", "input_partition": "fit", "response_ids": ["y", "z"]},
        {"name": "heldout_prediction", "input_partition": "evaluate", "response_ids": ["y", "z"]}]}),
}


@pytest.mark.parametrize("variant", MUTATIONS)
def test_a_scope_that_does_not_hold_its_declared_role_stays_a_gap_and_waives_nothing_else(site, variant):
    name, change = MUTATIONS[variant]
    sdk = site[0]
    case, scenario = scope_files(sdk, name, **change)
    edit_index(sdk, lambda entry: entry.update(
        cases=[case if item["id"] == name else item for item in entry["cases"]],
        scenarios=[scenario if item["id"] == name else item for item in entry["scenarios"]]))
    matrix = build(site)
    row = matrix["methods"][METHOD]
    assert row["sdk_recipe"]["status"] == "unproven"
    assert [(gap["scope"], gap["route"]) for gap in row["gaps"] if gap["kind"] == "sdk_recipe"] == [
        (name, RECIPES[METHOD]["scopes"][name]["role"])], variant
    assert row["sdk_recipe"]["scopes"][name]["status"] == "unproven" and row["sdk_recipe"]["scopes"][name]["reason"]
    # The other three scopes keep their own proof; the method owes no canonical C++ reference either way.
    assert sum(proof["status"] == "proven" for proof in row["sdk_recipe"]["scopes"].values()) == 3
    assert not [gap for gap in row["gaps"] if gap["kind"] == "canonical_reference"]
    assert not matrix["release_ready"]


def test_a_declared_scope_without_a_qualifying_sdk_case_is_a_gap(site):
    sdk = site[0]
    edit_index(sdk, lambda entry: entry.update(
        cases=[item for item in entry["cases"] if item["id"] != DEFAULT[1]],
        scenarios=[item for item in entry["scenarios"] if item["id"] != DEFAULT[1]]))
    gaps = [gap for gap in build(site)["methods"][METHOD]["gaps"] if gap["kind"] == "sdk_recipe"]
    assert [(gap["scope"], gap["status"]) for gap in gaps] == [
        (DEFAULT[1], "the declared scope is not a qualifying SDK scope of the method")]


def test_an_exploratory_case_does_not_prove_a_declared_scope(site):
    sdk = site[0]
    edit_index(sdk, lambda entry: entry["cases"][0].update(exploratory=True))
    row = build(site)["methods"][METHOD]
    assert row["sdk_recipe"]["scopes"][FIXED[0]]["status"] == "unproven"


# --- the native obligation of every other method, and every way the declaration can fail to apply ---------------------


def test_every_native_original_method_still_owes_its_cpp_reference_in_both_modes(site):
    matrix = build(site)
    assert kinds(matrix, OTHER) == [("canonical_reference", "CLI"), ("canonical_reference", "n4a")]
    assert "sdk_recipe" not in matrix["methods"][OTHER]
    assert matrix["summary"]["sdk_recipes"] == {METHOD: {"status": "proven", "proven": 4}}


def test_a_forged_recipe_on_another_method_is_refused_and_keeps_its_native_obligation(site):
    sdk, native, composition, catalog = site
    forged = copy.deepcopy(composition)
    next(method for method in forged["methods"] if method["id"] == OTHER)["sdkRecipe"] = public(METHOD)
    matrix = build((sdk, native, forged, catalog))
    assert any(OTHER in error and "does not declare" in error for error in matrix["errors"])
    assert kinds(matrix, OTHER) == [("canonical_reference", "CLI"), ("canonical_reference", "n4a")]
    assert not matrix["release_ready"]


def test_an_original_method_with_an_empty_canonical_field_is_not_waived(site):
    sdk, native, composition, catalog = site
    empty = copy.deepcopy(composition)
    next(method for method in empty["methods"] if method["id"] == OTHER).pop("canonicalReference")
    matrix = build((sdk, native, empty, catalog))
    gaps = [gap for gap in matrix["methods"][OTHER]["gaps"] if gap["kind"] == "canonical_reference"]
    assert [(gap["route"], gap["status"]) for gap in gaps] == [
        ("CLI", "no canonical reference and no active SDK recipe"), ("n4a", "no canonical reference and no active SDK recipe")]


def test_a_method_without_a_category_is_not_touched_by_the_empty_field_rule(site):
    sdk, native, composition, catalog = site
    plain = copy.deepcopy(composition)
    plain["methods"].append({"id": "aom.alias", "validation": {"category": None}, "scenarios": []})
    matrix = build((sdk, native, plain, {**catalog, "aom.alias": {"validation": {"category": None}}}))
    assert not matrix["methods"]["aom.alias"]["gaps"] or all(
        gap["kind"] != "canonical_reference" for gap in matrix["methods"]["aom.alias"]["gaps"])


def test_a_composition_that_does_not_publish_the_recipe_keeps_the_native_obligation(site):
    sdk, native, composition, catalog = site
    older = copy.deepcopy(composition)
    method = next(method for method in older["methods"] if method["id"] == METHOD)
    method.pop("sdkRecipe")
    method["canonicalReference"] = {"kind": "native", "measurement": {"name": "n4m", "language": "C++", "symbol": METHOD}}
    edit_index(sdk, lambda entry: (entry.pop("sdkRecipe"), entry.update(canonicalReference=method["canonicalReference"])))
    matrix = build((sdk, native, older, catalog))
    assert "sdk_recipe" not in matrix["methods"][METHOD]
    assert kinds(matrix) == [("canonical_reference", "CLI"), ("canonical_reference", "n4a")]
    assert matrix["errors"] == []


def test_a_composition_with_neither_the_recipe_nor_a_canonical_reference_owes_it(site):
    sdk, native, composition, catalog = site
    blank = copy.deepcopy(composition)
    next(method for method in blank["methods"] if method["id"] == METHOD).pop("sdkRecipe")
    matrix = build((sdk, native, blank, catalog))
    assert kinds(matrix) == [("canonical_reference", "CLI"), ("canonical_reference", "n4a")]
    assert all(gap["status"] == "no canonical reference and no active SDK recipe"
               for gap in matrix["methods"][METHOD]["gaps"] if gap["kind"] == "canonical_reference")


def refused_gaps(matrix):
    return [(gap["route"], gap["status"]) for gap in matrix["methods"][METHOD]["gaps"] if gap["kind"] == "canonical_reference"]


def test_an_altered_published_recipe_is_refused_and_the_canonical_obligation_returns(site):
    sdk, native, composition, catalog = site
    altered = copy.deepcopy(composition)
    next(method for method in altered["methods"] if method["id"] == METHOD)["sdkRecipe"]["scopes"].pop()
    matrix = build((sdk, native, altered, catalog))
    assert matrix["methods"][METHOD]["sdk_recipe"]["status"] == "refused"
    assert any("differs from the Methods declaration" in error for error in matrix["errors"])
    assert [route for route, _ in refused_gaps(matrix)] == ["CLI", "n4a"]
    assert all("canonical C++ reference is owed" in status for _, status in refused_gaps(matrix))


def test_an_sdk_index_that_disagrees_with_the_composition_is_refused(site):
    sdk, *_ = site
    edit_index(sdk, lambda entry: entry.pop("sdkRecipe"))
    matrix = build(site)
    assert any("SDK index and the composition disagree" in error for error in matrix["errors"])
    assert [route for route, _ in refused_gaps(matrix)] == ["CLI", "n4a"]


def test_a_composition_naming_both_a_recipe_and_a_canonical_reference_is_refused(site):
    sdk, native, composition, catalog = site
    both = copy.deepcopy(composition)
    next(method for method in both["methods"] if method["id"] == METHOD)["canonicalReference"] = {
        "kind": "native", "measurement": {"name": "n4m", "language": "C++", "symbol": METHOD}}
    matrix = build((sdk, native, both, catalog))
    assert any("as well as an SDK recipe" in error for error in matrix["errors"])
    assert [route for route, _ in refused_gaps(matrix)] == ["CLI", "n4a"] and matrix["methods"][METHOD]["canonical_reference"]


def test_a_catalog_that_gains_a_c_abi_symbol_withdraws_the_exemption(site, monkeypatch):
    surface = {"method_id": METHOD, "abi_symbols": ["n4m_moment_stack_fit"], "c_surface": ["n4m_moment_stack_fit"],
               "category": "original"}
    monkeypatch.setattr(sdk_recipes, "catalog_surface", lambda method, root=sdk_recipes.REPO: surface)
    matrix = build(site)
    assert any("C ABI surface" in error for error in matrix["errors"])
    assert [route for route, _ in refused_gaps(matrix)] == ["CLI", "n4a"]
    assert not matrix["release_ready"]


def test_a_method_that_changes_category_is_refused(site):
    sdk, native, composition, catalog = site
    changed = {**catalog, METHOD: {"validation": {"category": "reproducible_reference"}, "binding_checks": []}}
    matrix = build((sdk, native, composition, changed))
    assert any("validation category" in error for error in matrix["errors"])


def test_the_policy_publishes_the_recipe_rule_and_the_obligations_it_keeps(site):
    policy = build(site)["policy"]["sdk_recipes"]
    assert "owes no canonical C++ reference" in policy and "stays required and missing" in policy
    assert "constituent evidence and credits no scope" in policy


def test_native_obligations_are_unchanged_for_the_recipe_method(site):
    _, _, composition, catalog = site
    obligation = native_obligations(composition, catalog, {}, [])[METHOD]
    assert obligation["validation_category"] == "original" and obligation["reference_required"] is False


@pytest.mark.skipif(not os.environ.get("N4M_MOMENT_STACK_SITE"), reason="needs the composed MomentStack evidence site")
def test_the_real_staged_scopes_prove_the_recipe():
    """``N4M_MOMENT_STACK_SITE`` is the ``_static`` directory of a composition whose pipeline-preview holds the real archives."""
    static = Path(os.environ["N4M_MOMENT_STACK_SITE"])
    composition = json.loads((static / "comparison-predict.json").read_bytes())
    stored = json.loads((static / "sdk-release-matrix-v1.json").read_bytes())
    recipe = stored["methods"][METHOD]["sdk_recipe"]
    assert recipe["status"] == "proven" and len(recipe["scopes"]) == 4
    method = next(row for row in composition["methods"] if row["id"] == METHOD)
    assert method["sdkRecipe"] == public(METHOD) and "canonicalReference" not in method
    assert not [gap for gap in stored["methods"][METHOD]["gaps"] if gap["kind"] in {"canonical_reference", "sdk_recipe"}]
