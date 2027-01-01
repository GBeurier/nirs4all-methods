# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Canonical PLS predictions, the block order of OnPLS and the logistic head."""

from itertools import permutations

import numpy as np
import pytest

from n4m import N4MError
from n4m.roles import OnPLS, PLSCanonical, PLSLogistic


@pytest.mark.parametrize("solver", ["nipals", "svd"])
def test_canonical_pls_predicts_by_regression_on_its_scores(solver):
    rng = np.random.default_rng(1)
    t = rng.normal(size=(160, 3))
    x = t @ rng.normal(size=(3, 20)) + 0.1 * rng.normal(size=(160, 20))
    y = t @ rng.normal(size=(3, 3)) + 0.05 * rng.normal(size=(160, 3))
    train, test = slice(0, 80), slice(80, 160)
    for scale in (True, False):
        found = []
        for unit in (1.0, 1e-9, 1e6):
            exact = {"tol": 1e-14, "max_iter": 100000} if solver == "nipals" else {}
            model = PLSCanonical(solver=solver, scale_x=scale, scale_y=scale, **exact)
            model.fit(x[train] * unit, y[train])
            found.append(model.predict(x[test] * unit))
            scores = np.column_stack((np.ones(80), model.transform(x[train] * unit)))
            beta = np.linalg.lstsq(scores / np.abs(scores).max(0), y[train], rcond=None)[0]
            query = np.column_stack((np.ones(80), model.transform(x[test] * unit)))
            np.testing.assert_allclose(found[-1], query / np.abs(scores).max(0) @ beta, atol=1e-9)
        np.testing.assert_allclose(found[1], found[0], atol=1e-8)
        np.testing.assert_allclose(found[2], found[0], atol=1e-8)


def test_onpls_does_not_depend_on_the_order_of_the_blocks():
    rng = np.random.default_rng(3)
    joint = rng.normal(size=(60, 1))
    blocks = [
        joint @ rng.normal(size=(1, 8))
        + 1.5 * rng.normal(size=(60, 1)) @ rng.normal(size=(1, 8))
        + rng.normal(size=(60, 8))
        for _ in range(3)
    ]

    def scores(order, **options):
        x = np.hstack([blocks[b] for b in order])
        model = OnPLS(n_joint=1, n_unique_per_block=[1, 1, 1], **options).fit(x, blocks=[8, 8, 8])
        return dict(zip(order, model.transform(x).T, strict=True))

    first = scores((0, 1, 2))
    for order in permutations(range(3)):
        for block, values in scores(order).items():
            assert abs(np.corrcoef(values, first[block])[0, 1]) == pytest.approx(1.0, abs=1e-12)
    changed = scores((2, 1, 0), preset="onpls_0_0_1")
    package = scores((0, 1, 2), preset="onpls_0_0_1")
    assert abs(np.corrcoef(changed[1], package[1])[0, 1]) < 0.999


def test_pls_logistic_reports_a_fit_that_has_not_converged():
    labels = np.arange(60) % 2
    x = np.random.default_rng(5).normal(size=(60, 10)) + np.eye(10)[labels]
    with pytest.raises(N4MError, match="did not converge"):
        PLSLogistic(max_iter=1).fit(x, labels)
