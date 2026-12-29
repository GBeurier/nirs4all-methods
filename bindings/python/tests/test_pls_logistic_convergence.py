# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify that the PLS-logistic head resolves its optimum across predictor units."""

import json
from pathlib import Path

import numpy as np
import pytest
from n4m import roles

STORED = json.loads(
    (Path(__file__).parents[3] / "parity/fixtures/aom_pls_da_v1.json").read_text(
        encoding="utf-8"
    )
)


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


@pytest.mark.parametrize("name", ["two_classes", "unbalanced_shares"])
def test_the_head_takes_its_last_newton_step(name):
    """Without this step, the probabilities are off by up to the tolerance, 1e-10."""
    case = STORED["cases"][name]
    x, y, x_new = (
        np.asarray(STORED["data"][case["data"]][k]) for k in ("X", "y", "X_new")
    )
    model = roles.AOMPLSDA(max_components=case["max_components"], C=case["C"])
    model.fit(x, y, fold_ids=case["fold_ids"])
    np.testing.assert_allclose(
        model.predict_proba(x_new), case["probabilities"], rtol=0, atol=1e-12
    )
