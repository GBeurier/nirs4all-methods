# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Scientific profiles for the enabled optional analysis backends."""

import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from n4m import component_analysis as ca
from n4m._ffi import lib

_FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "parity/fixtures/mixed_effects_reference_v1.json"
)
_MIXED = json.loads(_FIXTURE.read_bytes())


@pytest.mark.skipif(
    not lib.n4m_mixed_effects_backend_available_v1(),
    reason="requires the mixed-effects backend",
)
@pytest.mark.parametrize("case", _MIXED["cases"], ids=lambda case: case["name"])
def test_mixed_effects_against_statsmodels(case):
    assert lib.n4m_mixed_effects_backend_available_v1()
    assert _MIXED["reference"]["package"] == "statsmodels"
    assert _MIXED["reference"]["version"] == "0.14.6"
    result = ca.mixed_effects(
        case["X"],
        case["y"],
        case["groups"],
        reml=case["reml"],
        tolerance=1e-10,
        max_evaluations=3000,
    )
    assert result["state"] == "ready", result
    expected = case["expected"]
    np.testing.assert_allclose(result["beta"], expected["beta"], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(
        result["variances"], expected["variances"], rtol=2e-3, atol=3e-5
    )
    np.testing.assert_allclose(
        result["covariance"], expected["covariance"], rtol=2e-3, atol=3e-5
    )
    np.testing.assert_allclose(
        result["standard_errors"],
        np.sqrt(np.diag(expected["covariance"])),
        rtol=2e-3,
        atol=3e-5,
    )
    assert result["diagnostics"]["log_likelihood"] == pytest.approx(
        expected["log_likelihood"],
        rel=0,
        abs=1e-4,
    )


@pytest.mark.skipif(
    not lib.n4m_fanova_backend_available_v1(), reason="requires the fANOVA backend"
)
@pytest.mark.parametrize("seed", [31, 227])
@pytest.mark.parametrize("higher_order", [False, True])
def test_fanova_uniform_factorial_integration(seed, higher_order):
    assert lib.n4m_fanova_backend_available_v1()
    cardinalities = (2, 3, 2)
    grid = np.array(list(product(*(range(n) for n in cardinalities))), dtype=float)
    a, b, c = grid.T
    a, b, c = 2 * a - 1, b - 1, 2 * c - 1
    response = 2 * a + b - 0.75 * c + 1.25 * a * b - 0.5 * b * c
    if higher_order:
        response += 0.65 * a * b * c
    surface = response.reshape(cardinalities)
    total = surface.var()
    main = {
        axis: surface.mean(axis=tuple(j for j in range(3) if j != axis)).var()
        for axis in range(3)
    }
    pairs = {
        (i, j): surface.mean(axis=3 - i - j).var() - main[i] - main[j]
        for i, j in combinations(range(3), 2)
    }
    # Replicates make the finite factorial available in each bootstrap tree.
    repetitions = 128
    result = ca.fanova(
        np.tile(grid, (repetitions, 1)),
        np.tile(response, repetitions),
        cardinalities,
        [[0, 1], [0, 2], [0, 1]],
        n_trees=16,
        min_samples_leaf=1,
        max_depth=8,
        seed=seed,
        X_valid=grid,
        y_valid=response,
    )
    assert result["state"] == "ready", result
    diagnostics = result["diagnostics"]
    assert diagnostics["informative_trees"] == 16
    for component in result["feature_importance"]:
        assert component["fraction"] == pytest.approx(
            main[component["index"]] / total,
            abs=2e-12,
            rel=0,
        )
    for component in result["interactions"]:
        assert component["fraction"] == pytest.approx(
            pairs[tuple(component["indices"])] / total,
            abs=2e-12,
            rel=0,
        )
    remainder = 1 - (sum(main.values()) + sum(pairs.values())) / total
    assert diagnostics["remaining_fraction"] == pytest.approx(
        remainder, abs=2e-12, rel=0
    )
    assert diagnostics["total_variance_mean"] == pytest.approx(total, abs=2e-12, rel=0)
    assert diagnostics["validation_rmse"] < 2e-12
