# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Minimum-norm SAPS predictions on paired and unseen channel vectors."""

import numpy as np
import pytest
from n4m import roles


@pytest.mark.parametrize("intercept", [False, True])
@pytest.mark.parametrize("shape", [(24, 8), (6, 9)])
def test_saps_unregularized_augmented_svd(intercept, shape):
    rng = np.random.default_rng(591)
    x = rng.normal(size=shape) + np.linspace(0.1, 5, shape[1])
    target = rng.normal(size=shape)
    if shape[0] < shape[1]:
        # A channel dependence deliberately absent from the query rows.
        x[:, -1] = x[:, 0] + x[:, 1]
    probe = rng.normal(size=(7, shape[1]))
    center = x.mean(axis=0)
    _, _, directions = np.linalg.svd(x - center, full_matrices=False)

    def design(data):
        scores = (data - center) @ directions[:3].T
        return np.hstack([data, 2.4 * scores])

    x_mean = intercept * design(x).mean(axis=0)
    y_mean = intercept * target.mean(axis=0)
    coef = np.linalg.lstsq(design(x) - x_mean, target - y_mean, rcond=None)[0]
    model = roles.ScoreAugmentedProjectionStandardization(
        n_components=3, score_weight=2.4, fit_intercept=intercept, ridge=0.0
    ).fit(x, X_target=target)
    for data in (x, probe):
        np.testing.assert_allclose(
            model.transform(data),
            (design(data) - x_mean) @ coef + y_mean,
            atol=2e-12,
            rtol=2e-11,
        )
