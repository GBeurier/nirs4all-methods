"""Independent packed-series oracle and explicit absence refusals."""

import json
from itertools import pairwise

import numpy as np
import pytest
from n4m.roles import RaggedSummary


def test_ragged_summary_numpy_oracle_with_presence_and_physical_time(record_property):
    rng = np.random.default_rng(71)
    X = rng.normal(size=(9, 3))
    offsets = [0, 2, 2, 7, 9]
    presence = [1, 0, 1, 1]
    time = [0.0, 0.25, 1.0, 1.5, 2.0, 4.0, 6.0, 8.0, 9.0]
    result = RaggedSummary(
        offsets=offsets,
        presence=presence,
        time_coordinates=time,
        missing_policy="zero_with_indicator",
    ).run(X)
    expected = np.zeros((4, 15))
    for i, (start, end) in enumerate(pairwise(offsets)):
        if not presence[i]:
            continue
        rows = X[start:end]
        expected[i, :12] = np.stack(
            [rows.mean(0), rows.std(0), rows.min(0), rows.max(0)], axis=1
        ).reshape(-1)
        expected[i, 12:] = [end - start, time[end - 1] - time[start], 1]
    actual = np.asarray(result["features"])
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    error = np.abs(actual - expected)
    allowed = 1e-14 + 1e-14 * np.abs(expected)
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": "Four sequences with physical timestamps and one absent sequence",
                "seed": 71,
                "shape": list(X.shape),
                "reference": {
                    "name": "NumPy per-series moments and timestamp ranges",
                    "language": "Python",
                    "version": f"NumPy {np.__version__}",
                },
                "metrics": [
                    {
                        "name": "feature max. absolute error",
                        "value": float(error.max()),
                        "tolerance": float(allowed.max()),
                    },
                    {
                        "name": "feature max. fraction of elementwise tolerance",
                        "value": float((error / allowed).max()),
                        "tolerance": 1,
                    },
                    {
                        "name": "presence flag mismatches",
                        "value": int(
                            np.count_nonzero(result["presence"] != np.asarray(presence))
                        ),
                        "tolerance": 0,
                    },
                ],
            },
            allow_nan=False,
        ),
    )
    np.testing.assert_allclose(result["features"], expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(result["presence"], presence)


@pytest.mark.parametrize("options", [
    {"offsets": [1, 3]}, {"offsets": [0, 2]}, {"offsets": [0, 2, 1, 3]},
    {"offsets": [0, 0, 3]},
    {"offsets": [0, 1, 3], "presence": [0, 1]},
    {"offsets": [0, 0, 3], "presence": [0, 1]},
    {"offsets": [0, 1, 3], "presence": [1]},
    {"offsets": [0, 3], "time_coordinates": [0, 1]},
    {"offsets": [0, 3], "time_coordinates": [0, 1, 1]},
])
def test_incoherent_or_missing_sequences_refused(options):
    with pytest.raises(Exception):
        RaggedSummary(**options).run(np.ones((3, 2)))


def test_present_nonfinite_refused_and_single_observation_duration_zero():
    with pytest.raises(Exception):
        RaggedSummary(offsets=[0, 2]).run(np.array([[1., 2.], [np.nan, 3.]]))
    output = RaggedSummary(offsets=[0, 1]).run(np.array([[2., 5.]]))["features"]
    np.testing.assert_array_equal(output[0, -3:], [1, 0, 1])

@pytest.mark.parametrize("options", [
    {"offsets": [0, 1.8, 3]},
    {"offsets": [0, 3], "presence": [0.5], "missing_policy": "zero_with_indicator"},
    {"offsets": [[0, 3]]},
])
def test_parameter_integer_vectors_refuse_lossy_conversion(options):
    with pytest.raises((ValueError, TypeError)):
        RaggedSummary(**options).run(np.ones((3, 2)))


def test_extreme_finite_statistics_and_duration_overflow_refusal():
    output = RaggedSummary(offsets=[0, 2]).run(np.array([[1.e308], [-1.e308]]))["features"]
    assert np.isfinite(output).all()
    np.testing.assert_allclose(output[0,:4], [0.,1.e308,-1.e308,1.e308], rtol=2e-15)
    with pytest.raises(Exception):
        RaggedSummary(offsets=[0, 2], time_coordinates=[-1.e308, 1.e308]).run(np.ones((2, 1)))
