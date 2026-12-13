# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Analytic witnesses for modes outside published-reference coverage."""

import numpy as np
import pytest
from n4m import roles


def test_fitted_column_l2_keeps_training_divisors():
    x = np.array([[3.0, 0.0], [4.0, 0.0]])
    query = np.array([[10.0, -2.0], [-15.0, 5.0]])
    np.testing.assert_array_equal(
        roles.Normalize().fit(x).transform(query), [[2, -2], [-3, 5]]
    )


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_kbins_allocates_each_of_two_balanced_strata(strategy):
    y = np.array([0, 10, 0.1, 10.1, 0.2, 10.2, 0.3, 10.3], dtype=float)[:, None]
    splitter = roles.KBinsStratified(
        n_bins=2, seed=37, strategy=strategy, test_size=0.5
    )
    train, test = next(iter(splitter.split(np.zeros_like(y), y)))
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(8))
    for partition in (train, test):
        np.testing.assert_array_equal(np.bincount(y[partition, 0] > 5), [2, 2])


def test_fractional_svd_retains_only_the_dominant_variance_axis():
    x = np.array([[3.0, 0.0], [-3.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    query = np.array([[2.0, 8.0], [0.0, 5.0]])
    model = roles.FlexibleSVD(n_components=0.8).fit(x)
    np.testing.assert_array_equal(np.abs(model.transform(query)), [[2], [0]])


def test_absorbance_floor_in_fractional_units():
    x = np.array([[-10.0, 0.0, 0.1, 10.0, 100.0]])
    model = roles.ToAbsorbance(is_percent=True, epsilon=0.01).fit(x)
    np.testing.assert_allclose(
        model.transform(x), [[2, 2, 2, 1, 0]], rtol=0, atol=1e-15
    )
