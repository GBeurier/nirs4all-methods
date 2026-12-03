# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify that supervised N-PLS recovers the leading multilinear direction."""

import numpy as np
from n4m import roles


def test_npls_dominant_direction_can_exclude_the_largest_cross_covariance_column():
    signal = np.array([1.0, 1.0, -1.0, -1.0])
    nuisance = np.array([1.0, -1.0, 1.0, -1.0])
    zeros = np.zeros_like(signal)
    train = np.column_stack((zeros, 0.8 * signal, 0.8 * signal, signal + nuisance, zeros, zeros))

    model = roles.NPLS(n_components=1, mode_j=2, mode_k=3).fit(train, signal)

    # The largest column has norm one in the second mode-J row. The two
    # columns in the first row jointly have norm sqrt(2) * 0.8.
    np.testing.assert_allclose(model.predict(train), signal, atol=1e-12, rtol=0.0)
