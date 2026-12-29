# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""The choice of the preprocessing for a second instrument.

The reference is ``parity/transfer_choice_reference.py``: NumPy, SciPy and PyWavelets, from the
score written in ``n4m/domain_adaptation.h``.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from n4m.roles import SNV, TransferChoice, TransferMetrics

FIXTURE = Path(__file__).parents[3] / "parity" / "fixtures" / "transfer_choice_v1.json"
DOCUMENT = json.loads(FIXTURE.read_text(encoding="utf-8"))


def chains(result):
    steps, offsets = (list(map(int, np.ravel(result[key]))) for key in ("chain_steps", "chain_offsets"))
    return [tuple(steps[a:b]) for a, b in zip(offsets, offsets[1:])]


@pytest.mark.parametrize("name", DOCUMENT["cases"])
def test_ranking_matches_the_reference(name):
    case = DOCUMENT["cases"][name]
    result = TransferChoice(**case["params"]).run(np.array(case["source"]), X_target=np.array(case["target"]))
    columns = [result["measure_names"].index(measure) for measure in case["measure_names"]]
    expected = dict(zip(chains(case), zip(case["scores"], case["measures"])))
    found = chains(result)
    assert set(found) == set(expected) and len(found) == len(expected)
    assert found[0] == chains(case)[0]
    scores = np.ravel(result["scores"])
    assert np.all(np.diff(scores) <= 0)
    tolerance = DOCUMENT["tolerance"]
    np.testing.assert_allclose(scores, [expected[c][0] for c in found], rtol=0, atol=tolerance)
    measures = np.asarray(result["measures"])
    np.testing.assert_allclose(measures[:, columns], [expected[c][1] for c in found], rtol=tolerance, atol=tolerance)
    raw = np.ravel(result["raw_measures"])
    np.testing.assert_allclose(raw[columns], case["raw_measures"], rtol=tolerance, atol=tolerance)
    assert list(np.ravel(result["left_out"])) == case["left_out"]
    assert len(result["left_out_reasons"]) == len(case["left_out"])


def test_the_measures_are_those_of_transfer_metrics():
    case = DOCUMENT["cases"]["defaults"]
    source, target = np.array(case["source"]), np.array(case["target"])
    result = TransferChoice().run(source, X_target=target)
    alone = SNV().fit(source)
    metrics = TransferMetrics(compute_trust=False).run(alone.transform(source), X_target=alone.transform(target))
    own = np.asarray(result["measures"])[chains(result).index((0,))]
    np.testing.assert_array_equal(own, [metrics[name] for name in result["measure_names"]])
    assert json.loads(result["candidates"][0]) == {"method_id": "preprocessing.scatter.snv", "params": {}}


def test_equal_rows_have_no_variance():
    # Ten times 0.1 has a rounded sum. It must not give a variance to equal rows.
    result = TransferChoice().run(np.full((10, 7), 0.1), X_target=np.full((10, 7), 0.2))
    exact = TransferChoice().run(np.full((10, 7), 0.5), X_target=np.full((10, 7), 1.0))
    names = result["measure_names"]
    assert np.ravel(result["raw_measures"])[names.index("evr_source")] == 0
    snv = [np.ravel(r["scores"])[chains(r).index((0,))] for r in (result, exact)]
    assert snv == [pytest.approx(0.7)] * 2


def test_five_measures_have_no_part_in_the_score():
    case = DOCUMENT["cases"]["defaults"]
    result = TransferChoice().run(np.array(case["source"]), X_target=np.array(case["target"]))
    names = result["measure_names"]
    own, raw = np.asarray(result["measures"]), np.ravel(result["raw_measures"])

    def column(name):
        return own[:, names.index(name)], raw[names.index(name)]

    def removed(name):
        values, before = column(name)
        return np.clip((before - values) / before, -1, 1)

    evr, before = column("evr_source")
    score = 0.4 * removed("centroid_distance") + 0.3 * column("covariance_similarity")[0]
    score += 0.2 * removed("spread_distance") + 0.1 * np.minimum(evr / before, 1)
    np.testing.assert_allclose(np.ravel(result["scores"]), score, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    ("rows", "columns", "message"),
    [(1, 12, "two rows of each"), (8, 11, "incompatible length")],
)
def test_refusals(rows, columns, message):
    x = np.random.default_rng(0).normal(size=(8, 12))
    with pytest.raises(Exception, match=message):
        TransferChoice().run(x, X_target=x[:rows, :columns])


def test_missing_values_are_refused():
    x = np.random.default_rng(0).normal(size=(8, 12))
    y = x.copy()
    y[0, 0] = np.nan
    with pytest.raises(Exception, match="NaN"):
        TransferChoice().run(x, X_target=y)
