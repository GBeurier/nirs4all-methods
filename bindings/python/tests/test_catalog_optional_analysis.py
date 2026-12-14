# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Scientific profiles for the enabled optional analysis backends."""

import json
import os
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
def test_mixed_effects_against_lme4(case):
    assert lib.n4m_mixed_effects_backend_available_v1()
    assert _MIXED["reference"]["package"] == "lme4"
    assert _MIXED["reference"]["version"] == "2.0.1"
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
    np.testing.assert_allclose(result["beta"], expected["beta"], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(
        result["variances"], expected["variances"], rtol=5e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        result["covariance"], expected["covariance"], rtol=5e-5, atol=1e-8
    )
    np.testing.assert_allclose(
        result["standard_errors"],
        expected["standard_errors"],
        rtol=5e-5,
        atol=1e-8,
    )
    assert result["diagnostics"]["log_likelihood"] == pytest.approx(
        expected["log_likelihood"],
        rel=0,
        abs=1e-6,
    )


@pytest.mark.skipif(
    not lib.n4m_mixed_effects_backend_available_v1(),
    reason="requires the mixed-effects backend",
)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reml", [False, True])
def test_mixed_effects_profile_score_near_intercept(nested, reml):
    """Check stationarity when the covariates are close to a fixed intercept."""
    from parity.generate_mixed_effects_reference import convergence

    rng = np.random.default_rng(42)
    site, plot, _ = (a.ravel() for a in np.indices((6, 4, 4)))
    groups = np.column_stack([site, 4 * site + plot if nested else plot])
    x = 0.6 + rng.normal(0, 0.008, (len(site), 3))
    x[:, 1] = 1
    y = 4 + np.sin(site) + rng.normal(size=len(site))
    if not nested:
        y += 0.7 * np.cos(plot)
    fit = ca.mixed_effects(
        x, y, groups, reml=reml, tolerance=1e-10, max_evaluations=3000
    )
    assert fit["state"] == "ready"
    fit["log_likelihood"] = fit["diagnostics"]["log_likelihood"]
    scores = convergence(x, y, groups, reml, fit)["variance_score"]
    assert fit["diagnostics"]["evaluations"] <= 3000
    if nested:
        assert fit["variances"][-1] == 0
        assert scores[-1] < 0  # one-sided KKT condition
        scores = scores[:-1]
    assert max(map(abs, scores)) < 1e-9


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
        "NumPy finite factorial integration of the planted surface (theoretical control, no forest)",
        f"NumPy {np.__version__}",
        metrics,
        seed=seed,
    )
    assert diagnostics["informative_trees"] == 16
    for _, actual, expected in comparisons:
        assert actual == pytest.approx(expected, abs=2e-12, rel=0)
    assert diagnostics["validation_rmse"] < 2e-12


@pytest.mark.skipif(
    not lib.n4m_fanova_backend_available_v1(), reason="requires the fANOVA backend"
)
@pytest.mark.skipif(
    not os.environ.get("N4M_FANOVA_REFERENCE_DIR"),
    reason="requires the stock automl/fanova target built from parity/environments/fanova-references.lock",
)
@pytest.mark.parametrize("seed", [31, 227])
@pytest.mark.parametrize("higher_order", [False, True])
def test_fanova_stock_reference(seed, higher_order, record_property):
    """The authors' fanova.fANOVA, unmodified, on the same complete factorial and forest hyperparameters."""
    from benchmarks.cross_binding import stock_fanova

    cardinalities = (2, 3, 2)
    grid = np.array(list(product(*(range(n) for n in cardinalities))), dtype=float)
    a, b, c = grid.T
    a, b, c = 2 * a - 1, b - 1, 2 * c - 1
    response = 2 * a + b - 0.75 * c + 1.25 * a * b - 0.5 * b * c
    if higher_order:
        response += 0.65 * a * b * c
    repetitions = 128
    train = np.tile(grid, (repetitions, 1))
    data = {
        "X": train,
        "Y": np.tile(response, repetitions),
        "validation_X": grid,
        "validation_Y": response,
        "types": np.array(cardinalities, dtype=np.uint32),
    }
    stock = stock_fanova.reference(data, {"seed": seed})
    result = ca.fanova(
        train,
        data["Y"],
        cardinalities,
        [[0, 1], [0, 2], [0, 1]],
        n_trees=stock_fanova.N_TREES,
        min_samples_leaf=stock_fanova.MIN_SAMPLES_LEAF,
        max_depth=stock_fanova.MAX_DEPTH,
        seed=seed,
        X_valid=grid,
        y_valid=response,
    )
    assert result["state"] == "ready", result
    diagnostics = result["diagnostics"]
    comparisons = [
        (
            "first-order variance fractions",
            [component["fraction"] for component in result["feature_importance"]],
            [stock["main_fractions"][component["index"]] for component in result["feature_importance"]],
        ),
        (
            "pairwise variance fractions",
            [component["fraction"] for component in result["interactions"]],
            [
                stock["pair_fractions"][list(combinations(range(3), 2)).index(tuple(component["indices"]))]
                for component in result["interactions"]
            ],
        ),
        ("remaining variance fraction", diagnostics["remaining_fraction"], stock["remaining_fraction"]),
        ("mean total variance", diagnostics["total_variance_mean"], stock["total_variance"]),
    ]
    metrics = [
        exact_mismatch(
            "unequal informative-tree count", diagnostics["informative_trees"], stock["informative_trees"]
        )
    ]
    for name, actual, expected in comparisons:
        metrics.extend(absolute_error(f"maximum absolute error in {name}", actual, expected, 2e-12))
    metrics.extend(
        absolute_error("validation RMSE", diagnostics["validation_rmse"], stock["validation_rmse"], 2e-12)
    )
    identity = stock_fanova.identity()
    record_reference(
        record_property,
        f"Complete 2×3×2 factorial (three-way interaction={higher_order}), different training random streams",
        train,
        "automl/fanova stock fanova.fANOVA on a pyrfr fanova_forest",
        ", ".join(f"{name} {row['version']}" for name, row in identity["packages"].items()),
        metrics,
        seed=seed,
    )
    assert stock["informative_trees"] == diagnostics["informative_trees"] == 16
    for _, actual, expected in comparisons:
        assert actual == pytest.approx(expected, abs=2e-12, rel=0)
    assert diagnostics["validation_rmse"] < 2e-12
    assert stock["validation_rmse"] < 2e-12
    # The two forests are different draws of the same complete surface: the streams are not shared and the record says so.
    assert identity["rng"]["same_training_stream"] is False


@pytest.mark.skipif(
    not lib.n4m_mixed_effects_backend_available_v1(),
    reason="requires the mixed-effects backend",
)
@pytest.mark.parametrize("kind", ["crossed", "nested"])
@pytest.mark.parametrize("likelihood", ["ml", "reml"])
def test_mixed_effects_live_lme4(kind, likelihood, record_property):
    from parity.generate_mixed_effects_reference import (
        design,
        live_mixed_effects_reference,
    )

    x, y, groups = design(kind)
    reml = likelihood == "reml"
    try:
        expected = live_mixed_effects_reference(x, y, groups, reml)
    except OSError as error:
        pytest.skip(f"Rscript is unavailable: {error}")
    result = ca.mixed_effects(
        x, y, groups, reml=reml, tolerance=1e-10, max_evaluations=3000
    )
    assert result["state"] == "ready", result

    from benchmarks.cross_binding.diagnostics_live_evidence import (
        compare,
        mixed_convergence,
        versions,
    )

    assert expected.pop("versions") == versions("mixed")
    result["log_likelihood"] = result["diagnostics"]["log_likelihood"]
    actual = {field: np.asarray(result[field]) for field in expected}
    reference = {field: np.asarray(value) for field, value in expected.items()}
    convergence_evidence = mixed_convergence(
        {"X": x, "Y": y, "group_matrix": groups}, {"reml": reml}, actual, reference
    )
    assert convergence_evidence is not None
    comparisons = compare(
        "mixed", actual, reference, label=f"{kind}-{likelihood}",
        convergence_evidence=convergence_evidence,
    )
    metrics = [
        {
            "name": f"{row['field']} max. fraction of tolerance",
            "value": row["validation"]["score"],
            "tolerance": 1,
            "status": row["status"],
        }
        for row in comparisons
    ]
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": f"{kind} random intercepts / {likelihood.upper()}",
                "shape": list(x.shape),
                "reference": {
                    "name": "R lme4 lmer (bobyqa), vcov and summary",
                    "language": "R",
                    "version": ", ".join(f"{key} {value}" for key, value in versions("mixed").items()),
                },
                "metrics": metrics,
                "convergence": convergence_evidence,
            }
        ),
    )
    for row in comparisons:
        if row["field"] in {"variances", "covariance", "standard_errors"}:
            assert row["status"] in {"pass", "warning"}, row
            if row["status"] == "warning":
                assert row["validation"]["within_budget"] is False
                assert row["validation"]["justified_warning"]["id"].startswith(
                    "lme4-two-intercept-"
                )
        else:
            assert row["status"] == "pass", row
