# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Live reference comparisons for ratings and complete-block inference."""

import json
from importlib.metadata import version

import numpy as np
import pytest
from n4m import ranking
from scipy.stats import friedmanchisquare


@pytest.mark.parametrize(
    ("label", "scores", "present"),
    [
        ("tie", [[1, 1]], [[1, 1]]),
        ("sparse bridge", [[1, 4, -99], [-99, 2, 5]], [[1, 1, 0], [0, 1, 1]]),
        ("competing rankings", [[1, 2, 3], [3, 1, 1], [1, 3, 2]], [[1] * 3] * 3),
        (
            "unequal coverage",
            [[4, 1, 2, 3], [1, 3, 4, 2], [3, 1, 2, 2]],
            [[1] * 4, [1, 1, 0, 1], [0, 1, 1, 1]],
        ),
    ],
    ids=lambda x: x if isinstance(x, str) else None,
)
def test_ratings_live_upstream(label, scores, present, record_property):
    pytest.importorskip("openskill")
    pytest.importorskip("trueskill")
    from parity.generate_ranking_fixtures import live_rating_references

    expected = live_rating_references(scores, present)
    packages = {
        "trueskill": "trueskill",
        "openskill": "openskill",
        "bradley_terry": "scipy",
    }
    for method, expected_rating in expected.items():
        result = ranking.rank(scores, present=present, method=method)
        if method == "bradley_terry":
            actual = np.asarray([c["score"] for c in result["candidates"]])
        else:
            actual = np.asarray(
                [[c["score"], c["uncertainty"]] for c in result["candidates"]]
            )
        delta = float(np.max(np.abs(actual - expected_rating)))
        record_property(
            "n4m_case",
            json.dumps(
                {
                    "label": f"{label} / {method}",
                    "shape": list(np.shape(scores)),
                    "reference": {
                        "name": method,
                        "language": "Python",
                        "version": version(packages[method]),
                    },
                    "metrics": [
                        {
                            "name": "max. absolute rating or uncertainty error",
                            "value": delta,
                            "tolerance": 2e-8,
                        }
                    ],
                }
            ),
        )
        assert result["convergence"]["converged"]
        np.testing.assert_allclose(actual, expected_rating, atol=2e-8, rtol=2e-9)


@pytest.mark.parametrize("seed", [220, 824])
def test_friedman_live_scipy(seed, record_property):
    rng = np.random.default_rng(seed)
    scores = rng.integers(0, 7, size=(11, 4)).astype(float)
    present = np.ones_like(scores, dtype=bool)
    present[[2, 8], [1, 2]] = False
    scores[~present] = np.nan
    complete = scores[present.all(axis=1)]
    reference = friedmanchisquare(*complete.T)
    result = ranking.rank(scores, present=present)
    actual = result["inference"]
    delta_f = abs(actual["friedman_statistic"] - reference.statistic)
    delta_p = abs(actual["friedman_p_value"] - reference.pvalue)
    record_property(
        "n4m_case",
        json.dumps(
            {
                "label": "Tie-corrected Friedman test on complete blocks",
                "seed": seed,
                "shape": list(scores.shape),
                "reference": {
                    "name": "scipy.stats.friedmanchisquare",
                    "language": "Python",
                    "version": version("scipy"),
                },
                "metrics": [
                    {
                        "name": "absolute Friedman statistic error",
                        "value": delta_f,
                        "tolerance": 1e-12,
                    },
                    {
                        "name": "absolute Friedman p-value error",
                        "value": delta_p,
                        "tolerance": 1e-12,
                    },
                ],
            }
        ),
    )
    assert result["coverage"]["complete_blocks"] == len(complete)
    assert delta_f <= 1e-12
    assert delta_p <= 1e-12
