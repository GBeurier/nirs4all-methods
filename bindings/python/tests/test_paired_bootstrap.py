# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Interval of the difference between two models against scipy.stats.bootstrap.

``parity/paired_bootstrap_reference.py`` holds the reference and the stored cases that every
binding reads.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from n4m import N4MError, roles

PARITY = Path(__file__).parents[3] / "parity"
STORED = json.loads((PARITY / "fixtures" / "paired_bootstrap_v1.json").read_text(encoding="utf-8"))
METRICS = ["mean_score", "rmse", "mae", "r2", "accuracy"]


@pytest.fixture(scope="module")
def scipy_reference():
    pytest.importorskip("scipy", minversion="1.15")
    sys.path.insert(0, str(PARITY))
    import paired_bootstrap_reference

    return paired_bootstrap_reference


def run(x, y=None, groups=None, **params):
    y = None if params.get("metric", "mean_score") == "mean_score" else y
    return roles.PairedBootstrap(**params).run(np.asarray(x), y, groups=groups)


@pytest.mark.parametrize("name", STORED["cases"])
def test_stored_reference(name):
    case = STORED["cases"][name]
    y, groups = (None if case.get(k) is None else np.array(case[k]) for k in ("y", "groups"))
    found = run(case["X"], y, groups, **case["params"])
    for entry in ("difference", "interval", "standard_error"):
        np.testing.assert_allclose(
            np.ravel(found[entry]), np.ravel(case[entry]), rtol=0, atol=STORED["tolerance"]
        )


@pytest.mark.parametrize("n_groups", [0, 14])
@pytest.mark.parametrize("interval", ["bca", "percentile", "basic"])
@pytest.mark.parametrize("metric", METRICS)
def test_draws_and_interval_of_scipy(scipy_reference, metric, interval, n_groups):
    x, y, groups = scipy_reference.two_models(21, n_groups, metric == "accuracy")
    params = {"metric": metric, "interval": interval, "n_resamples": 500, "seed": 5}
    expected = scipy_reference.reference(x, y, groups, params)
    found = run(x, y, groups, **params)
    assert found["n_units"] == (n_groups or len(x))
    assert found["n_valid_resamples"] == 500
    for entry, value in expected.items():
        np.testing.assert_allclose(np.ravel(found[entry]), np.ravel(value), rtol=0, atol=1e-12)


@pytest.mark.parametrize("metric", METRICS[1:])
def test_scores_of_scikit_learn(scipy_reference, metric):
    pytest.importorskip("sklearn", minversion="1.4")
    x, y, _ = scipy_reference.two_models(22, 0, metric == "accuracy")
    expected = [scipy_reference.scikit_learn(metric, column, y) for column in x.T]
    np.testing.assert_allclose(np.ravel(run(x, y, metric=metric)["scores"]), expected, rtol=1e-13)


def test_r2_of_draws_with_close_references():
    """Two clusters of references far apart: a draw of one cluster has a small spread, not none."""
    rng = np.random.default_rng(2)
    y = np.repeat([1000.0, -1000.0], 3) + rng.normal(0, 1e-5, 6)
    x = y[:, None] + rng.normal(0, 1, (6, 2)) * [3e-6, 6e-6]
    found = run(x, y, metric="r2", interval="percentile", n_resamples=2000, seed=2)
    expected = []
    for rows in np.random.default_rng(2).integers(0, 6, (2000, 6)):
        spread = np.sum((y[rows] - y[rows].mean()) ** 2)
        if len(set(rows)) > 1:
            expected.append(-np.subtract(*np.sum((x[rows] - y[rows][:, None]) ** 2, axis=0)) / spread)
    assert found["n_valid_resamples"] == len(expected)
    np.testing.assert_allclose(np.ravel(found["resampled_differences"]), expected, rtol=1e-6, atol=1e-15)


def test_the_groups_give_the_coverage(scipy_reference):
    """Both models are equally good. An interval at 95 % must contain zero 95 times in 100."""
    rng = np.random.default_rng(23)
    groups = np.repeat(np.arange(40), 5)
    trials, inside = 400, {"groups": 0, "samples": 0}
    for trial in range(trials):
        errors = rng.normal(0, 1.0, (40, 2))[groups] + rng.normal(0, 0.5, (200, 2))
        for name, codes in (("groups", groups), ("samples", None)):
            low, high = np.ravel(
                run(errors, np.zeros(200), codes, metric="rmse", n_resamples=999, seed=trial)["interval"]
            )
            inside[name] += low <= 0 <= high
    assert inside["groups"] / trials > 0.90
    assert inside["samples"] / trials < 0.75


def test_equal_models_and_draws_without_a_metric():
    x = np.repeat(np.random.default_rng(24).normal(size=(20, 1)), 2, axis=1)
    found = run(x)
    assert found["difference"] == found["standard_error"] == 0
    np.testing.assert_array_equal(found["interval"], [[0.0, 0.0]])
    # Three samples: one draw in nine has a constant reference, and r2 is not defined.
    y = np.array([1.0, 2.0, 4.0])
    x = np.array([[1.1, 1.3], [2.2, 1.6], [3.7, 4.1]])
    found = run(x, y, metric="r2", interval="percentile", n_resamples=900)
    assert 60 < 900 - found["n_valid_resamples"] < 140
    assert len(found["resampled_differences"]) == found["n_valid_resamples"]


@pytest.mark.parametrize(
    "x, y, groups, params, text",
    [
        (np.ones((5, 3)), None, None, {}, "two columns"),
        (np.ones((1, 2)), None, None, {}, "at least two samples"),
        (np.ones((5, 2)), None, np.zeros(5, dtype=np.int64), {}, "at least two samples, or two groups"),
        (np.full((5, 2), np.nan), None, None, {}, "finite"),
        (np.ones((5, 2)), np.ones(5), None, {"metric": "r2"}, "all values of y are equal"),
        (np.ones((5, 2)), None, None, {"confidence": 1.0}, "between 0 and 1"),
    ],
)
def test_refusals(x, y, groups, params, text):
    with pytest.raises((ValueError, N4MError), match=text):
        run(x, y, groups, **params)


def test_the_reference_values_are_needed_or_refused():
    x, y = np.random.default_rng(25).normal(size=(6, 2)), np.arange(6.0)
    with pytest.raises((ValueError, N4MError), match="y"):
        roles.PairedBootstrap(metric="rmse").run(x)
    with pytest.raises((ValueError, N4MError), match="no use for y"):
        roles.PairedBootstrap().run(x, y)
