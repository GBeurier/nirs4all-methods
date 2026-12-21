# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent reference checks for the public descriptive regression procedure."""

import numpy as np
import pytest
from n4m import N4MError
from n4m.roles import RegressionMetrics
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
)


@pytest.mark.parametrize(
    ("truth", "prediction"),
    [
        ([-3.0, 0, 2, 2, 7, 9], [6.0, 4, 0, 0, -1, -8]),
        ([1.0, 2, 2, 4, 6], [2.0, 2, 1, 5, 8]),
        ([1.0, 2, 3, 5], [1.0, 2, 3, 5]),
    ],
    ids=["negative-with-ties-and-zero-target", "positive-with-ties", "perfect"],
)
def test_descriptive_regression_metrics_match_independent_references(
    truth: list[float], prediction: list[float]
) -> None:
    y_true = np.asarray(truth, dtype=np.float64)
    y_pred = np.asarray(prediction, dtype=np.float64)
    mse = mean_squared_error(y_true, y_pred)
    nmse = mse / np.var(y_true)
    expected = {
        "mse": mse,
        "max_error": max_error(y_true, y_pred),
        "median_ae": median_absolute_error(y_true, y_pred),
        "mape": mean_absolute_percentage_error(y_true, y_pred),
        "explained_variance": explained_variance_score(y_true, y_pred),
        "consistency": 1.0 - np.sqrt(nmse),
        "nmse": nmse,
        "nmae": mean_absolute_error(y_true, y_pred) / np.ptp(y_true),
        "nrmse_range": np.sqrt(mse) / np.ptp(y_true),
        "pearson_r": pearsonr(y_true, y_pred).statistic,
        "spearman_r": spearmanr(y_true, y_pred).statistic,
    }

    standard = RegressionMetrics().run(y_pred[:, None], y_true)
    extended = RegressionMetrics(conventions="extended").run(y_pred[:, None], y_true)
    descriptive = RegressionMetrics(conventions="descriptive").run(
        y_pred[:, None], y_true
    )

    sep = np.std(y_pred - y_true)
    np.testing.assert_allclose(descriptive["sep_population"], sep, rtol=1e-12)
    np.testing.assert_allclose(
        descriptive["rpd_population"], np.std(y_true) / sep if sep else np.inf, rtol=1e-12
    )
    assert standard.keys() < extended.keys()
    assert descriptive.keys() - extended.keys() == expected.keys()
    for name in standard:
        np.testing.assert_equal(extended[name], standard[name], err_msg=name)
    for name in extended:
        np.testing.assert_equal(descriptive[name], extended[name], err_msg=name)
    for name, reference in expected.items():
        assert isinstance(descriptive[name], float)
        np.testing.assert_allclose(
            descriptive[name], reference, rtol=1e-12, atol=1e-12, err_msg=name
        )


@pytest.mark.parametrize(
    ("truth", "prediction", "explained_variance"),
    [
        ([0.1, 0.1, 0.1], [1.0, 2.0, 4.0], 0.0),
        ([0.1, 0.1, 0.1], [0.1, 0.1, 0.1], 1.0),
        ([0.1], [0.1], 1.0),
    ],
    ids=["constant-truth", "perfect-constant", "single-sample"],
)
def test_descriptive_regression_metrics_constant_target(
    truth: list[float], prediction: list[float], explained_variance: float
) -> None:
    y_true = np.asarray(truth)
    y_pred = np.asarray(prediction)
    result = RegressionMetrics(conventions="descriptive").run(y_pred[:, None], y_true)
    assert result["explained_variance"] == explained_variance
    assert result["consistency"] == 0.0
    assert result["nmse"] == result["nmae"] == result["nrmse_range"] == np.inf
    assert np.isnan(result["pearson_r"]) and np.isnan(result["spearman_r"])


def test_descriptive_regression_metrics_constant_prediction() -> None:
    y_true = np.array([1.0, 2.0, 4.0])
    y_pred = np.full(y_true.shape, 0.1)
    result = RegressionMetrics(conventions="descriptive").run(y_pred[:, None], y_true)
    assert np.isnan(result["pearson_r"]) and np.isnan(result["spearman_r"])
    np.testing.assert_allclose(
        result["explained_variance"],
        explained_variance_score(y_true, y_pred),
        atol=1e-12,
        rtol=0,
    )


def test_descriptive_regression_metrics_refuses_multiple_prediction_columns() -> None:
    y_true = np.array([1.0, 2.0, 4.0])
    with pytest.raises(N4MError, match="one prediction column"):
        RegressionMetrics(conventions="descriptive").run(
            np.column_stack([y_true, y_true]), y_true
        )


def test_regression_metrics_refuses_unknown_convention() -> None:
    y_true = np.array([1.0, 2.0, 4.0])
    with pytest.raises(ValueError, match="conventions"):
        RegressionMetrics(conventions="unknown").run(y_true[:, None], y_true)
