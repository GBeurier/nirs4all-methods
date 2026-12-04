"""Keep the matched regression cohort bound to its archived SDK recipes and eligible routes."""

from collections import Counter

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_matched_pls_routes import (
    DIRECT_METHODS,
    METHODS,
    PREDICTION_SCENARIOS,
    matched_recipes,
)


def test_cohort_selects_prediction_designs_only():
    counts = Counter(scenario.method for scenario in PREDICTION_SCENARIOS.values())
    # 33 release-design SDK cases per PLS-shaped method, the PCR anchors plus
    # its release design, and the four extended LW-PLS designs.
    assert counts == {"pls": 33, "pcr": 34, "ridge": 33, "lw_pls": 4}
    # Zero-penalty Ridge, explicit solver and third-party witnesses use other
    # recipes and stay outside the matched cohort.
    assert not any(
        token in scenario
        for scenario in PREDICTION_SCENARIOS
        for token in ("zero-penalty", "-solver-", "libraries")
    )
    assert "pcr-normal-invalid-component-v1" not in PREDICTION_SCENARIOS


@pytest.mark.parametrize(
    ("scenario", "operator", "reference"),
    [
        ("pls-normal-tall-v1", "n4m.roles.PLSRegression",
         "sklearn.cross_decomposition.PLSRegression"),
        ("pcr-heavy-square-v1", "n4m.roles.PCR", "sklearn.pipeline.Pipeline"),
        ("ridge-normal-tall-v1", "n4m.roles.Ridge", "sklearn.linear_model.Ridge"),
        ("lw_pls-tall-normal-seed7001-components2-v1", "n4m.roles.LWPLS",
         "sklearn_reference.WeightedLocalPLS"),
    ],
)
def test_matched_recipes_share_structure_and_parameters(scenario, operator, reference):
    recipes = matched_recipes(PREDICTION_SCENARIOS[scenario])
    binding, independent = recipes["binding"], recipes["reference"]
    assert binding["pipeline"][0] == independent["pipeline"][0]
    assert binding["pipeline"][1]["operator"] == operator
    assert independent["pipeline"][1]["operator"] == reference
    if operator == "n4m.roles.Ridge":
        assert binding["pipeline"][1]["params"]["alpha"] == 0.75
        assert independent["pipeline"][1]["params"] == {"alpha": 0.75, "solver": "svd"}
    if operator == "n4m.roles.LWPLS":
        assert binding["pipeline"][1]["params"] == independent["pipeline"][1]["params"]


def test_direct_endpoint_is_limited_to_served_methods():
    assert DIRECT_METHODS == {"pls", "pcr"}
    assert set(METHODS) - DIRECT_METHODS == {"ridge", "lw_pls"}
