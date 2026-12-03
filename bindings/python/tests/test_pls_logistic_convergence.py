# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify that the PLS-logistic head resolves its optimum across predictor units."""

import numpy as np
from n4m import roles


def test_pls_logistic_optimum_is_invariant_to_predictor_units():
    rng = np.random.default_rng(30)
    train = rng.normal(size=(96, 24))
    labels = rng.integers(0, 3, size=train.shape[0])

    reference = roles.PLSLogistic(n_components=4).fit(train, labels)
    scaled = roles.PLSLogistic(n_components=4).fit(train / 100.0, labels)

    np.testing.assert_allclose(
        scaled.decision_function(train / 100.0),
        reference.decision_function(train),
        rtol=1e-10,
        atol=1e-10,
    )
