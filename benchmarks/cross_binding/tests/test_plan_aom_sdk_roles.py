"""Group the open AOM and POP SDK scopes by the owner route that really exists."""

import json
from zipfile import ZipFile

import pytest

from benchmarks.cross_binding import plan_aom_sdk_roles as planner

REGRESSOR = {"roles": ["regressor"], "capabilities": ["fit", "predict"], "inputs": {"X": "required", "y": "required"}}
TRANSFORM = {"roles": ["transformer"], "capabilities": ["fit", "transform"], "inputs": {"X": "required", "y": "optional"}}
MANIFEST = {"aom_pop.aom_pls": REGRESSOR, "aom_pop.linear_stack_compress": TRANSFORM}
BINDINGS_OPEN = {route: {"status": "missing"} for route in planner.ROUTES}
BINDINGS_DONE = {route: {"status": "covered_by_primary_sdk_run"} for route in planner.ROUTES}


def archive(path, operator, protocol=planner.PREDICTION):
    recipe = {"profile": protocol, "pipeline": [{"operator": operator, "params": {"n_components": 3}}]}
    with ZipFile(path, "w") as package:
        package.writestr("recipe.json", json.dumps(recipe))


def preview(tmp_path):
    cases = {}
    for method, operator in (("aom_pop.aom_pls", "n4m.roles.aom_pls"), ("aom_pop.linear_stack_compress", "n4m.roles.stack"),
                             ("aom_pop.aom_chain_screen_refit", "nirs4all.AOMChainScreenRefit"),
                             ("pop.other", "nirs4all.Other")):
        (tmp_path / method).mkdir(exist_ok=True)
        path = tmp_path / method / "python-binding.n4a"
        archive(path, operator)
        cases[method] = {"cases": [{"id": "tall", "native": f"{method}/python-binding.n4a"}]}
    (tmp_path / "index.json").write_text(json.dumps(cases))
    return tmp_path


def matrix(tmp_path, done=()):
    preview(tmp_path)
    methods = {}
    for method in ("aom_pop.aom_pls", "aom_pop.linear_stack_compress", "aom_pop.aom_chain_screen_refit", "pop.other"):
        path = tmp_path / method / "python-binding.n4a"
        methods[method] = {"scopes": [{
            "id": "tall", "protocol": planner.PREDICTION, "operation": "predict", "dataset_sha256": "d" * 64,
            "primary": {"path": f"{method}/python-binding.n4a", "sha256": planner.sha256_file(path)},
            "bindings": BINDINGS_DONE if method in done else BINDINGS_OPEN, "cpp_native": {"status": "missing"}}]}
    return {"release_sha": "r", "sdk_index_sha256": "s", "methods": methods}


def no_limitation(method, recipe):
    return None


def build(tmp_path, limitation=no_limitation, **options):
    return planner.plan(matrix(tmp_path, options.pop("done", ())), tmp_path, MANIFEST, None, limitation,
                        ("aom_pop.",), **options)


def test_open_scopes_group_by_the_real_owner_route(tmp_path):
    document = build(tmp_path)
    routes = {method: entry["owner_route"] for method, entry in document["methods"].items()}
    assert routes == {"aom_pop.aom_pls": planner.GENERATED_ROLE,
                      "aom_pop.linear_stack_compress": planner.GENERIC_ROLE,
                      "aom_pop.aom_chain_screen_refit": planner.DEDICATED}
    scopes = {method: entry["scopes"][0] for method, entry in document["methods"].items()}
    assert scopes["aom_pop.aom_pls"]["executable"] and scopes["aom_pop.aom_pls"]["refusal"] is None
    assert not scopes["aom_pop.linear_stack_compress"]["executable"]
    assert "without a predict capability" in scopes["aom_pop.linear_stack_compress"]["refusal"]
    assert "Python facade" in scopes["aom_pop.aom_chain_screen_refit"]["refusal"]
    assert document["methods"]["aom_pop.aom_pls"]["family"] == "single-role"
    assert document["methods"]["aom_pop.aom_chain_screen_refit"]["family"] == "procedure-or-stack"
    assert planner.executable_cases(document) == [("aom_pop.aom_pls", "tall")]
    totals = document["summary"]["totals"]
    assert totals == {"scopes": 3, "missing_route_checks": 15, "executable_route_checks": 5}


def test_a_covered_scope_and_an_unselected_method_are_not_planned(tmp_path):
    document = build(tmp_path, done=("aom_pop.aom_pls",))
    assert sorted(document["methods"]) == ["aom_pop.aom_chain_screen_refit", "aom_pop.linear_stack_compress"]
    assert "pop.other" in build(tmp_path, methods=("pop.other",))["methods"]


def test_a_core_limitation_makes_a_regressor_scope_an_owner_gap(tmp_path):
    document = build(tmp_path, limitation=lambda method, recipe: f"{method} needs sample weights")
    scope = document["methods"]["aom_pop.aom_pls"]["scopes"][0]
    assert scope["refusal"] == "aom_pop.aom_pls needs sample weights" and not scope["executable"]
    assert document["summary"]["totals"]["executable_route_checks"] == 0


def test_another_protocol_belongs_to_the_diagnostics_runners(tmp_path):
    base = matrix(tmp_path)
    base["methods"]["aom_pop.aom_pls"]["scopes"][0]["protocol"] = planner.DIAGNOSTICS
    document = planner.plan(base, tmp_path, MANIFEST, None, no_limitation, ("aom_pop.",))
    assert "diagnostics host runners own this protocol" in document["methods"]["aom_pop.aom_pls"]["scopes"][0]["refusal"]


def test_a_preview_archive_that_is_not_the_matrix_primary_is_refused(tmp_path):
    base = matrix(tmp_path)
    base["methods"]["aom_pop.aom_pls"]["scopes"][0]["primary"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not the matrix primary"):
        planner.plan(base, tmp_path, MANIFEST, None, no_limitation, ("aom_pop.",))
