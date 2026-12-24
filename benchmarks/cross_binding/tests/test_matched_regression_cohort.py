"""Keep the matched regression cohort bound to its archived SDK recipes and eligible routes."""

from collections import Counter

import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_matched_pls_routes import (
    DIRECT_METHODS,
    METHODS,
    PREDICTION_SCENARIOS,
    core_role_limitation,
    matched_recipes,
    reference_versions,
)

# Registry profiles that need a fit input, SDK row weights or missing values
# that the Core role pipelines cannot carry.
CORE_ROLE_EXCLUSIONS = {
    "mb_pls": "blocks",
    "mb_pls_standardized": "blocks",
    "rosa": "blocks",
    "group_sparse_pls": "feature_groups",
    "di_pls": "target_domain",
    "weighted_pls": "sample_weight",
    "missing_nipals": "missing values",
}


def test_cohort_selects_prediction_designs_only():
    counts = Counter(scenario.method for scenario in PREDICTION_SCENARIOS.values())
    # 33 release-design SDK cases per PLS-shaped method, the PCR anchors plus
    # its release design, two Poisson and two Gaussian PLS-GLM designs, and
    # the tall and wide registry designs with one and two components.
    registry = {
        method: 4
        for method in METHODS
        if method not in {"pls", "pcr", "ridge", "simple_pls", "robust_pls", "di_pls"}
    }
    registry.update(opls=2, missing_nipals=2)
    assert counts == {
        "pls": 33,
        "pcr": 34,
        "ridge": 33,
        "simple_pls": 33,
        **registry,
    }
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
        ("simple_pls-normal-tall-v1", "n4m.roles.SimplePLS",
         "sklearn.cross_decomposition.PLSRegression"),
        ("cppls-wide-student_t-seed7007-components2-v1", "n4m.roles.CPPLS",
         "r_reference.CPPLS"),
        ("poisson_glm_holdout_v1-63x12", "n4m.roles.PLSGLM", "r_reference.PLSGLM"),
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
        assert binding["pipeline"][1]["params"] == {
            **independent["pipeline"][1]["params"], "lambda_in_similarity": 0.0}


def test_direct_endpoint_is_limited_to_served_methods():
    assert DIRECT_METHODS == {"pls", "pcr"}
    assert DIRECT_METHODS < set(METHODS)


def test_core_role_routes_follow_the_manifest_and_recipe():
    for scenario in PREDICTION_SCENARIOS.values():
        method = scenario.method
        limitation = core_role_limitation(
            METHODS[method], matched_recipes(scenario)["binding"]
        )
        if method in CORE_ROLE_EXCLUSIONS:
            assert CORE_ROLE_EXCLUSIONS[method] in limitation, scenario.id
        else:
            assert limitation is None, scenario.id


def test_reference_versions_identify_the_reference_implementation():
    runtime = {
        "numpy": "2.4.6",
        "scikit_learn": "1.9.1",
        "octave": "10.3.0",
        "r_latent_reference": {"r": "4.3.3", "pls": "2.8.5", "spls": "2.3.2"},
    }
    assert reference_versions("r_reference.SparseSIMPLS", runtime) == {
        "r": "4.3.3",
        "spls": "2.3.2",
    }
    assert reference_versions("octave_reference.ECR", runtime) == {"octave": "10.3.0"}
    assert reference_versions("sklearn.linear_model.Ridge", runtime) == {
        "numpy": "2.4.6",
        "scikit_learn": "1.9.1",
    }
