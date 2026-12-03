# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Scientific profiles for the enabled optional analysis backends."""

import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pytest
from _reference_measurements import absolute_error, exact_mismatch, record_reference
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
def test_fanova_uniform_factorial_integration(seed, higher_order, record_property):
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
    train = np.tile(grid, (repetitions, 1))
    result = ca.fanova(
        train,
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
    remainder = 1 - (sum(main.values()) + sum(pairs.values())) / total
    comparisons = [
        (
            "first-order variance fractions",
            [component["fraction"] for component in result["feature_importance"]],
            [main[component["index"]] / total for component in result["feature_importance"]],
        ),
        (
            "pairwise variance fractions",
            [component["fraction"] for component in result["interactions"]],
            [pairs[tuple(component["indices"])] / total for component in result["interactions"]],
        ),
        ("remaining variance fraction", diagnostics["remaining_fraction"], remainder),
        ("mean total variance", diagnostics["total_variance_mean"], total),
    ]
    metrics = [
        exact_mismatch("unequal informative-tree count", diagnostics["informative_trees"], 16)
    ]
    for name, actual, expected in comparisons:
        metrics.extend(absolute_error(f"maximum absolute error in {name}", actual, expected, 2e-12))
    metrics.extend(absolute_error("validation RMSE", diagnostics["validation_rmse"], 0, 2e-12))
    record_reference(
        record_property,
        f"Complete 2×3×2 factorial (three-way interaction={higher_order})",
        train,
        "Independent NumPy integration of Hutter, Hoos and Leyton-Brown's fANOVA (2014)",
        f"NumPy {np.__version__}",
        metrics,
        seed=seed,
    )
    assert diagnostics["informative_trees"] == 16
    for _, actual, expected in comparisons:
        assert actual == pytest.approx(expected, abs=2e-12, rel=0)
    assert diagnostics["validation_rmse"] < 2e-12


@pytest.mark.skipif(
    not lib.n4m_mixed_effects_backend_available_v1(),
    reason="requires the mixed-effects backend",
)
@pytest.mark.parametrize("kind", ["crossed", "nested"])
@pytest.mark.parametrize("likelihood", ["ml", "reml"])
def test_mixed_effects_live_statsmodels(kind, likelihood, record_property):
    from importlib.metadata import version

    from parity.generate_mixed_effects_reference import (
        design,
        live_mixed_effects_reference,
    )

    x, y, groups = design(kind)
    reml = likelihood == "reml"
    expected = live_mixed_effects_reference(x, y, groups, reml)
    result = ca.mixed_effects(
        x, y, groups, reml=reml, tolerance=1e-10, max_evaluations=3000
    )
    assert result["state"] == "ready", result

    actual_likelihood = result["diagnostics"]["log_likelihood"]
    expected["standard_errors"] = np.sqrt(np.diag(expected["covariance"]))
    metrics = []
    comparisons = []
    for field in ("beta", "variances", "covariance", "standard_errors"):
        atol, rtol = (1e-5, 1e-4) if field == "beta" else (3e-5, 2e-3)
        difference = np.abs(result[field] - np.asarray(expected[field]))
        limit = atol + rtol * np.abs(expected[field])
        metrics.append(
            {
                "name": f"{field} max. fraction of tolerance",
                "value": float(np.max(difference / limit)),
                "tolerance": 1,
            }
        )
        comparisons.append((field, atol, rtol))
    likelihood_error = abs(actual_likelihood - expected["log_likelihood"])
    metrics.append(
        {
            "name": "absolute log-likelihood error",
            "value": likelihood_error,
            "tolerance": 1e-4,
        }
    )
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": f"{kind} random intercepts / {likelihood.upper()}",
                "shape": list(x.shape),
                "reference": {
                    "name": "statsmodels MixedLM VCSpec and NumPy GLS",
                    "language": "Python",
                    "version": f"statsmodels {version('statsmodels')}, NumPy {np.__version__}",
                },
                "metrics": metrics,
            }
        ),
    )
    for field, atol, rtol in comparisons:
        np.testing.assert_allclose(result[field], expected[field], atol=atol, rtol=rtol)
    assert likelihood_error <= 1e-4
