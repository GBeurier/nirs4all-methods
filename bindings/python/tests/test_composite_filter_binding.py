"""Public native composite filtering agrees with independent mask composition."""

import numpy as np
from n4m.outlier_detection import (
    CompositeFilter,
    HighLeverageFilter,
    SpectralQualityFilter,
)


def test_composite_filters_keep_the_intersection_or_union():
    train = np.random.default_rng(42).normal(size=(30, 3))
    evaluate = np.vstack([train[:5], np.zeros(3), np.array([100.0, -50.0, 25.0])])
    leverage = HighLeverageFilter(absolute_threshold=0.5).fit(train)
    quality = SpectralQualityFilter().fit(train)
    masks = [leverage.apply(evaluate)[0], quality.apply(evaluate)[0]]
    assert not np.array_equal(*masks)
    for mode, expected in {
        "any": np.logical_and.reduce(masks),
        "all": np.logical_or.reduce(masks),
    }.items():
        model = CompositeFilter(mode, [leverage, quality]).fit(train)
        actual, stats = model.apply(evaluate)
        np.testing.assert_array_equal(actual, expected)
        assert stats.n_kept == expected.sum()
