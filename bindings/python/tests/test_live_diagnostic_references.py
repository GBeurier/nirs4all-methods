# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live reference comparisons for regression scores and PCA diagnostics."""

import json
from importlib.metadata import version

import numpy as np
import pytest
from n4m.metrics.scoring import nirs_metrics
from n4m.outlier_detection import hotelling_t2, q_residuals
from scipy.stats import f, norm
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def _receipt(record_property, label, seed, shape, reference, packages, metrics):
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": label,
                "seed": seed,
                "shape": list(shape),
                "reference": {
                    "name": reference,
                    "language": "Python",
                    "version": ", ".join(
                        f"{package} {version(package)}" for package in packages
                    ),
                },
                "metrics": [
                    {"name": name, "value": float(value), "tolerance": tol}
                    for name, value, tol in metrics
                ],
            }
        ),
    )


@pytest.mark.parametrize(
    ("seed", "rows", "errors"),
    [(614, 11, "biased"), (615, 38, "heteroscedastic"), (616, 23, "perfect")],
)
def test_regression_metrics_live_sklearn_numpy(seed, rows, errors, record_property):
    rng = np.random.default_rng(seed)
    truth = rng.lognormal(mean=1.2, sigma=0.5, size=rows)
    if errors == "biased":
        prediction = truth + rng.normal(0.7, 0.9, rows)
    elif errors == "heteroscedastic":
        prediction = truth + rng.normal(size=rows) * truth
    else:
        prediction = truth.copy()
    rmse = root_mean_squared_error(truth, prediction)
    residual = prediction - truth
    sep = residual.std()
    q1, q3 = np.quantile(truth, [0.25, 0.75])
    expected = np.array(
        [
            rmse,
            mean_absolute_error(truth, prediction),
            residual.mean(),
            sep,
            truth.std() / sep if sep else np.inf,
            (q3 - q1) / rmse if rmse else np.inf,
            r2_score(truth, prediction),
            rmse / truth.mean(),
        ]
    )
    actual = nirs_metrics(truth, prediction)
    names = ("RMSE", "MAE", "bias", "SEP", "RPD", "RPIQ", "R²", "NRMSE")
    measures = [
        (f"{name} absolute error", abs(actual[i] - expected[i]), 1e-12)
        for i, name in enumerate(names)
        if np.isfinite(expected[i]) and np.isfinite(actual[i])
    ]
    measures.append(
        (
            "metric finiteness or infinity sign mismatches",
            np.count_nonzero(
                (np.isfinite(actual) != np.isfinite(expected))
                | (np.isinf(expected) & (actual != expected))
            ),
            0,
        )
    )
    _receipt(
        record_property,
        errors,
        seed,
        truth.shape,
        "scikit-learn regression metrics and NumPy moments",
        ("numpy", "scikit-learn"),
        measures,
    )
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "alpha"),
    [(715, 26, 7, 2, 0.05), (826, 13, 19, 3, 0.1), (937, 32, 4, 1, 0.01)],
)
def test_hotelling_live_numpy_scipy(
    seed, rows, columns, components, alpha, record_property
):
    rng = np.random.default_rng(seed)
    spectra = rng.normal(size=(rows, columns)) * np.linspace(0.5, 3, columns)
    u, _, _ = np.linalg.svd(spectra - spectra.mean(axis=0), full_matrices=False)
    score = (rows - 1) * np.sum(u[:, :components] ** 2, axis=1)
    limit = components * (rows**2 - 1) / (rows * (rows - components))
    limit *= f.isf(alpha, components, rows - components)
    actual_score, actual_limit = hotelling_t2(spectra, components, alpha)
    measures = [
        ("max. absolute T² error", np.max(np.abs(actual_score - score)), 1e-10),
        ("absolute upper control limit error", abs(actual_limit - limit), 1e-10),
    ]
    _receipt(
        record_property,
        f"Hotelling T², alpha={alpha}",
        seed,
        spectra.shape,
        "NumPy SVD and scipy.stats.f.isf",
        ("numpy", "scipy"),
        measures,
    )
    np.testing.assert_allclose(actual_score, score, atol=1e-10, rtol=0)
    assert abs(actual_limit - limit) <= 1e-10


@pytest.mark.parametrize(
    ("seed", "rows", "columns", "components", "alpha"),
    [(712, 35, 7, 2, 0.1), (824, 12, 16, 3, 0.12), (936, 32, 4, 1, 0.05)],
)
def test_q_residuals_live_numpy_scipy(
    seed, rows, columns, components, alpha, record_property
):
    rng = np.random.default_rng(seed)
    spectra = rng.normal(size=(rows, columns)) * np.linspace(0.5, 3, columns)
    centered = spectra - spectra.mean(axis=0)
    _, singular, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt[:components]
    score = np.sum((centered - centered @ basis.T @ basis) ** 2, axis=1)
    eig = singular[components:] ** 2 / (rows - 1)
    theta1, theta2, theta3 = (np.sum(eig**k) for k in (1, 2, 3))
    h0 = 1 - 2 * theta1 * theta3 / (3 * theta2**2)
    base = 1 + h0 * (
        norm.isf(alpha) * np.sqrt(2 * theta2) / theta1 + (h0 - 1) * theta2 / theta1**2
    )
    assert base > 0
    limit = theta1 * base ** (1 / h0)
    actual_score, actual_limit = q_residuals(spectra, components, alpha)
    measures = [
        ("max. absolute Q residual error", np.max(np.abs(actual_score - score)), 1e-9),
        ("absolute upper control limit error", abs(actual_limit - limit), 1e-6),
    ]
    _receipt(
        record_property,
        f"Q residuals, alpha={alpha}",
        seed,
        spectra.shape,
        "NumPy SVD and Jackson–Mudholkar formula with scipy.stats.norm.isf",
        ("numpy", "scipy"),
        measures,
    )
    np.testing.assert_allclose(actual_score, score, atol=1e-9, rtol=0)
    assert abs(actual_limit - limit) <= 1e-6
