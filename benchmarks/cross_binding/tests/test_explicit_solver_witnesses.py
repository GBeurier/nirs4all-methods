"""Check that matched recipes carry the parameters of explicit-solver witnesses."""

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_matched_pls_routes import (
    matched_recipes,
    standalone_route,
)
from benchmarks.cross_binding.run_prediction_qualification import (
    KERNEL_WITNESSES,
    PLS_SOLVER_WITNESSES,
    SDK_SCENARIOS,
    apply_witness_parameters,
    prediction_recipes,
)

BY_ID = {scenario.id: scenario for scenario in SDK_SCENARIOS}


def learner(recipe):
    return recipe["pipeline"][-1]


@pytest.mark.parametrize("label", sorted(PLS_SOLVER_WITNESSES))
def test_solver_witness_changes_only_the_binding_solver(label):
    base, solver = PLS_SOLVER_WITNESSES[label]
    recipes = matched_recipes(BY_ID[label])
    plain = matched_recipes(base)
    assert learner(recipes["binding"])["params"]["solver"] == solver != "simpls"
    assert {**learner(recipes["binding"])["params"], "solver": "simpls"} == learner(plain["binding"])["params"]
    assert recipes["reference"] == plain["reference"], "the sklearn reference has no solver choice"
    assert not standalone_route(BY_ID[label]), "n4m_qualify_predict fixes the SIMPLS solver"
    assert standalone_route(base)


@pytest.mark.parametrize("label", sorted(KERNEL_WITNESSES))
def test_kernel_witness_changes_both_routes(label):
    base, settings = KERNEL_WITNESSES[label]
    recipes = matched_recipes(BY_ID[label])
    for route in ("binding", "reference"):
        assert {key: learner(recipes[route])["params"][key] for key in settings} == settings
    assert recipes["binding"] != matched_recipes(base)["binding"]


def test_matched_recipes_equal_the_campaign_recipes():
    """The campaign applies the same helper, so the archived and matched recipes cannot differ."""
    for label, (base, _) in {**PLS_SOLVER_WITNESSES, **KERNEL_WITNESSES}.items():
        scenario = BY_ID[label]
        alternatives = prediction_recipes(base.method, base.components, base.features, base.distribution)
        apply_witness_parameters(label, alternatives)
        assert {item["role"]: item["recipe"] for item in alternatives} == matched_recipes(scenario)


def test_a_base_scenario_is_not_changed():
    base = BY_ID["pls-normal-tall-v1"]
    alternatives = prediction_recipes(base.method, base.components, base.features, base.distribution)
    before = [item["recipe"] for item in alternatives]
    apply_witness_parameters(base.id, alternatives)
    assert [item["recipe"] for item in alternatives] == before
