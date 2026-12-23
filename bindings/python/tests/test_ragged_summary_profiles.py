# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Statistic order, declared domain and refusals of the ragged series summary."""

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.roles import RaggedSummary

SERIES = np.array([[1, 2], [3, 6], [5, 10], [10, -2]], dtype=float)
OFFSETS = [0, 3, 4]
PLAIN = {"include_duration": False, "include_presence": False}


def features(x, offsets, **options):
    return np.asarray(RaggedSummary(offsets=offsets, **{**PLAIN, **options}).run(x)["features"])


def test_summary_of_two_lengths():
    expected = [
        [3, np.sqrt(8 / 3), 1, 5, 6, np.sqrt(32 / 3), 2, 10, 3],
        [10, 0, 10, 10, -2, 0, -2, -2, 1],
    ]
    np.testing.assert_allclose(features(SERIES, OFFSETS), expected, rtol=1e-15, atol=0)


def test_statistics_keep_the_requested_order():
    actual = features(SERIES, OFFSETS, include_length=False, statistics=[3, 2])
    np.testing.assert_array_equal(actual, [[5, 1, 10, 2], [10, 10, -2, -2]])
    np.testing.assert_array_equal(features(SERIES, OFFSETS, statistics=[])[:, -1:], [[3], [1]])


def test_other_lengths_give_one_row_per_series():
    x = np.column_stack([np.arange(9.0), 2 * np.arange(9.0)])
    np.testing.assert_array_equal(
        features(x, [0, 2, 9], statistics=[0]), [[0.5, 1, 2], [5, 10, 7]]
    )


def test_statistics_do_not_weight_by_time():
    regular = features(SERIES, OFFSETS, time_coordinates=[0.0, 1.0, 2.0, 0.0])
    irregular = features(SERIES, OFFSETS, time_coordinates=[0.0, 0.001, 1000.0, 5.0])
    np.testing.assert_array_equal(regular, irregular)
    np.testing.assert_array_equal(regular, features(SERIES, OFFSETS))


def test_the_input_is_not_modified():
    x, offsets = SERIES.copy(), np.array(OFFSETS)
    features(x, offsets)
    np.testing.assert_array_equal(x, SERIES)
    np.testing.assert_array_equal(offsets, OFFSETS)


def test_declared_domain_keeps_the_values():
    x = np.array([[0, 10], [2, 12], [4, 14], [6, 16], [8, 18]], dtype=float)
    actual = features(
        x, [0, 2, 5], statistics=[0, 3], min_observations=2, channel_bounds=(0, 8, 10, 18)
    )
    np.testing.assert_array_equal(actual, [[1, 2, 11, 12, 2], [6, 8, 16, 18, 3]])


def test_large_opposite_values_do_not_overflow():
    x = np.array([[1e308, 1.0], [-1e308, 1.0]])
    expected = [[0, 1e308, -1e308, 1e308, 1, 0, 1, 1, 2]]
    np.testing.assert_array_equal(features(x, [0, 2]), expected)


@pytest.mark.parametrize("violation", [-1.0, 11.0])
def test_each_observation_must_lie_in_the_declared_domain(violation):
    # The mean lies inside the bounds, so a check of the summary would miss it.
    x = np.array([[violation], [5.0]])
    with pytest.raises(N4MError):
        features(x, [0, 2], channel_bounds=(0, 10))


@pytest.mark.parametrize(
    "options",
    [
        {"statistics": [0, 0]},
        {"statistics": [4]},
        {"statistics": "mean"},
        {"min_observations": 0},
        {"min_observations": -1},
        {"min_observations": 2},
        {"channel_bounds": (1, 0, 0, 20)},
        {"channel_bounds": (0, np.inf, 0, 20)},
        {"channel_bounds": (np.nan, 1, 0, 20)},
        {"channel_bounds": (0,)},
        {"channel_bounds": (0, 20)},
    ],
    ids=str,
)
def test_an_invalid_contract_is_refused(options):
    with pytest.raises((N4MError, ValueError, TypeError)):
        features(SERIES, OFFSETS, **options)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_observations_are_refused(value):
    with pytest.raises((N4MError, ValueError)):
        features(np.array([[value, 0.0]]), [0, 1])


def test_an_empty_series_is_refused():
    with pytest.raises((N4MError, ValueError)):
        features(SERIES, [0, 0, 4])
