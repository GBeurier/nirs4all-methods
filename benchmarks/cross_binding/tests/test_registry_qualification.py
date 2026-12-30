"""Registry routes must retain the actual default and both paired arms."""

from importlib import metadata

import numpy as np
import pytest

from benchmarks.cross_binding import registry_qualification as q

PINS = q.VERSIONS["randomization_select"]
PINNED = all(metadata.version(name) == expected for name, expected in PINS.items())


def sample(tmp_path, method, params):
    rng = np.random.default_rng(108)
    x = rng.normal(size=(30, 8))
    y = x[:, 2] - x[:, 6] + 0.1 * rng.normal(size=len(x))
    if method == "randomization_select":
        from benchmarks.campaign.composed import permutation

        indices = permutation(x, y, 11, n_components=2, n_permutations=50, alpha=0.05)[
            "selected_indices"
        ]
    else:
        indices = [1, 2]
    values = np.isin(np.arange(8), indices).astype(float)
    inputs = {key: q.store_array(tmp_path, a) for key, a in {"X": x, "Y": y}.items()}
    row = {
        "method": method,
        "status": "native_invariant_required",
        "operation": "mask",
        "catalog_id": "selection.randomization"
        if method == "randomization_select"
        else "selection.variable_select",
        "scenario": {"parameters": params, "inputs": inputs, "features": 8, "rows": 30},
        "operands": {q.NATIVE: {"output": q.store_array(tmp_path, values)}},
    }
    return q.qualify(tmp_path, row, q.ORIGINAL), values


def replay(root, row, values):
    proof = row["qualification"]
    return q.verify(
        root, row, values, proof["native_revision"], proof["native_library_sha256"]
    )


@pytest.mark.skipif(not PINNED, reason=f"needs the reference packages {PINS}")
def test_primary_must_match_native_on_the_registered_draws(tmp_path):
    row, values = sample(
        tmp_path,
        "randomization_select",
        {
            "n_components": 2,
            "n_permutations": 50,
            "alpha": 0.05,
            "randomization_seed": 11,
        },
    )
    assert replay(tmp_path, row, values)
    receipt = row["qualification"]
    receipt["reference"]["selected"] = q.store_array(tmp_path, np.arange(8))
    with pytest.raises(ValueError, match="primary arrays|Primary comparison"):
        replay(tmp_path, row, values)
    del receipt["native"]["selected"]
    with pytest.raises(ValueError, match="Incomplete primary"):
        replay(tmp_path, row, values)


def test_original_is_not_a_reference_and_requires_equations_and_invariants(tmp_path):
    row, values = sample(tmp_path, "variable_select_coef", {"top_k": 2})
    assert not replay(tmp_path, row, values)
    with pytest.raises(ValueError, match="support size"):
        replay(tmp_path, row, np.ones_like(values))
    del row["qualification"]["test"]
    with pytest.raises(ValueError, match="equation test"):
        replay(tmp_path, row, values)


def test_registry_route_inventory():
    assert len(q.ROUTES) == 29
    assert len(q.ORIGINAL) == 6
    assert "variable_select_vip" not in q.ROUTES
    assert not q.RECORDED.intersection(q.ORIGINAL)


def test_publication_requires_stricter_comparison_than_profile(tmp_path):
    row, _ = sample(tmp_path, "variable_select_coef", {"top_k": 2})
    row["method"] = "continuum_regression"
    reference = q.store_array(tmp_path, np.array([1.0]))
    observed = q.store_array(tmp_path, np.array([1.0 + 1e-11]))
    pair = {"reference": {"directions": reference}, "native": {"directions": observed}}
    check = q.compare(tmp_path, row, pair)["directions"]
    assert check["within_equivalence_budget"] and not check["passed"]


def test_standard_grid_requires_independent_standalone_outputs(tmp_path):
    row, _ = sample(tmp_path, "variable_select_coef", {"top_k": 2})
    row["method"] = "continuum_regression"
    row["scenario"]["id"] = "continuum_regression/registry/30x8/1234567890"
    values = {"directions": q.store_array(tmp_path, np.array([1.0]))}
    pair = {"reference": values, "native": values}
    with pytest.raises(ValueError, match="standalone identity"):
        q.paired_checks(tmp_path, row, pair)
    pair["standalone"] = {
        "roles": ["fit_result"],
        "runner_sha256": "1" * 64,
        "request_sha256": "2" * 64,
        "outputs": {"directions": q.store_array(tmp_path, np.array([1.0 + 1e-11]))},
    }
    checks = q.paired_checks(tmp_path, row, pair)
    assert (
        checks["directions"]["passed"] and not checks["standalone.directions"]["passed"]
    )


def test_standardized_heldout_inputs_use_fixed_order_before_scaling():
    from benchmarks.cross_binding.qualify_registry_predictions import (
        extended_parity_cases,
    )

    cases = [case for case in extended_parity_cases() if case.seed == 8111]
    assert len(cases) == 3
    rng = np.random.default_rng(8111)
    scores = rng.normal(size=(60, 3))
    weights = rng.normal(size=(3, 10))
    signal = sum(np.outer(scores[:, i], weights[i]) for i in range(3))
    expected = (signal + 0.3 * rng.normal(size=signal.shape) + 2.0) * np.geomspace(
        1e-2, 1e2, 10
    )
    for case in cases:
        np.testing.assert_array_equal(case.train, expected[:50])
        np.testing.assert_array_equal(case.evaluate, expected[50:])


def test_robust_pls_checks_default_and_preset_separately(tmp_path, monkeypatch):
    from n4m import roles

    from benchmarks.cross_binding import registry_primary

    rng = np.random.default_rng(108)
    x = rng.normal(size=(30, 8))
    y = x[:, 2] - x[:, 6] + 0.1 * rng.normal(size=len(x))
    params = {"n_components": 3, "huber_k": 4.0, "max_irls_iter": 30}
    default = roles.RobustPLS(**params).fit(x, y).fit_result_["predictions"]
    preset = (
        roles.RobustPLS(**params, preset="chemometrics_1_4_4").fit(x, y).fit_result_
    )
    assert not np.allclose(default, preset["predictions"])
    # Exercise receipt routing without requiring an R installation.
    monkeypatch.setattr(
        registry_primary,
        "run_r",
        lambda *_: {
            "outputs": {
                "calibration": preset["predictions"],
                "coefficients": preset["coefficients"],
            },
            "versions": q.VERSIONS["robust_pls"],
        },
    )
    row = {
        "method": "robust_pls",
        "catalog_id": "models.regularized.robust_pls",
        "operation": "predictions",
        "status": "native_invariant_required",
        "scenario": {
            "rows": len(x),
            "parameters": params,
            "inputs": {
                "X": q.store_array(tmp_path, x),
                "Y": q.store_array(tmp_path, y),
            },
        },
        "operands": {
            q.NATIVE: {"output": q.store_array(tmp_path, default.reshape(-1, 1))}
        },
    }
    q.qualify(tmp_path, row, {})
    assert replay(tmp_path, row, default.reshape(-1, 1))
    proof = row["qualification"]
    proof["default_calibration"] = proof["native"]["calibration"]
    with pytest.raises(ValueError, match="Predictions differ"):
        replay(tmp_path, row, default.reshape(-1, 1))
