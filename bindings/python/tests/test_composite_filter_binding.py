"""Public native composite filtering agrees with independent mask composition."""

import json
from pathlib import Path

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


def test_composite_filters_shared_closed_form_fixture():
    fixture_path = (
        Path(__file__).resolve().parents[3] / "parity/fixtures/composite_filter_v1.json"
    )
    fixture = json.loads(fixture_path.read_bytes())
    train, probe = np.array(fixture["train"]), np.array(fixture["probe"])
    leverage = HighLeverageFilter(absolute_threshold=fixture["absolute_threshold"])
    quality = SpectralQualityFilter(max_zero_ratio=fixture["max_zero_ratio"])
    max_error = 0.0
    for mode, filters, expected in (
        ("any", [leverage, quality], fixture["any_keep"]),
        ("all", [leverage, quality], fixture["all_keep"]),
        ("any", [leverage], fixture["leverage_keep"]),
        ("any", [quality], fixture["quality_keep"]),
        ("all", [], [True] * len(probe)),
    ):
        model = CompositeFilter(mode, filters).fit(train)
        actual, stats = model.apply(probe)
        np.testing.assert_array_equal(actual, expected)
        kept = sum(expected)
        n = len(expected)
        assert (stats.n_samples, stats.n_kept, stats.n_excluded) == (n, kept, n - kept)
        error = abs(stats.exclusion_rate - (n - kept) / n)
        assert error <= 1e-14
        max_error = max(max_error, error)
    print(f"N4M_DIAGNOSTIC_DELTA filters.composite {max_error:.17g}")
