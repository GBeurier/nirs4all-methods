"""Recompute interval scores from disjoint inner training and validation rows."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError


@pytest.mark.parametrize("backward", [False, True])
@pytest.mark.parametrize("combination", ["union", "best"])
def test_by_fold_r2(backward, combination):
    pls = pytest.importorskip("sklearn.cross_decomposition")
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 12))
    y = 2 * x[:, 5] + 1.5 * x[:, 10] + rng.normal(size=40) * 0.1
    folds = np.arange(len(y)) % 4

    def r2(cols):
        scores = []
        for f in range(4):
            train = folds != f
            p = pls.PLSRegression(1, scale=False).fit(x[train][:, cols], y[train])
            scores.append(metrics.r2_score(y[~train], p.predict(x[~train][:, cols])))
        return np.mean(scores)

    opts = {
        "scoring": "r2",
        "n_components": 1,
        "component_selection": "fixed",
        "combination_method": combination,
        "max_steps": 2,
    }
    if backward:
        selector = roles.BiPLS(
            n_intervals=4, min_intervals=1, procedure="simpls_stepwise", **opts
        )
    else:
        selector = roles.IntervalSelect(
            interval_width=3, interval_step=3, search="forward_stepwise", **opts
        )
    selector.fit(x, y, fold_ids=folds)
    windows = np.arange(12) // 3
    expected = [r2(windows != j if backward else windows == j) for j in range(4)]
    result = selector.fit_result_
    np.testing.assert_allclose(
        result["first_step_r2"].ravel(), expected, atol=1.0e-10, rtol=0
    )
    selected = selector.get_support(indices=True)
    np.testing.assert_allclose(result["best_r2"], r2(selected), atol=1.0e-10, rtol=0)
    if combination == "best":
        assert len(selected) == 3
    np.testing.assert_array_equal(
        selector.from_n4me(selector.to_n4me()).transform(x), x[:, selected]
    )


def test_singleton_validation_refused():
    rng = np.random.default_rng(475)
    with pytest.raises(N4MError):
        roles.IntervalSelect(
            interval_width=3, interval_step=3, search="forward_stepwise", scoring="r2"
        ).fit(rng.normal(size=(12, 9)), rng.normal(size=12), fold_ids=np.arange(12))
