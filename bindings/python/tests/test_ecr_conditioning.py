# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify an ECR component with a small eigenvalue gap."""

import numpy as np
from n4m import roles


def test_ecr_resolves_the_dominant_direction_after_the_power_iteration_limit():
    strong = np.array([1.0, 1.0, -1.0, -1.0])
    weak = np.sqrt(0.98) * np.array([1.0, -1.0, 1.0, -1.0])
    train = np.column_stack((strong + weak, strong - weak))
    target = 3.0 + 2.0 * strong
    query = np.array([[3.0, 1.0], [-4.0, 2.0]])

    model = roles.ECR(n_components=1, alpha=0.0).fit(train, target)

    # The leading PCA direction is (1, 1), with coefficient one on each
    # original feature. The second direction explains 98% as much variance.
    np.testing.assert_allclose(model.predict(query), 3.0 + query.sum(axis=1), atol=1e-12, rtol=0.0)


def test_ecr_resolves_the_dominant_direction_when_the_seed_is_orthogonal():
    lead = np.array([1.0, 1.0, -1.0, -1.0])
    secondary = 0.9 * np.array([1.0, -1.0, 1.0, -1.0])
    train = np.column_stack((secondary, lead))
    target = 3.0 + 2.0 * lead

    model = roles.ECR(n_components=1, alpha=0.0).fit(train, target)

    np.testing.assert_allclose(model.predict(train), target, atol=1e-12, rtol=0.0)
