# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
from pathlib import Path

import pytest

from benchmarks.cross_binding.profile_r_sdk_pair_timing import (
    BINDING,
    REFERENCE,
    case,
    digest,
    sha256,
    validate,
)


def _fixture(tmp_path):
    recipes = {}
    for arm in ("methods", "reference"):
        path = tmp_path / f"{arm}.json"
        path.write_text(f'{{"arm": "{arm}"}}')
        recipes[arm] = str(path)
    job = {
        "method": "m",
        "scenario": "s",
        "fixture_sha256": "f",
        "fit_ids": ["a", "b", "c", "d"],
        "query_ids": ["q"],
        "folds": [{"validation": [1, 2]}, {"validation": [3, 4]}],
        "recipes": recipes,
    }
    folds = [{"sample_ids": ["a", "b"]}, {"sample_ids": ["c", "d"]}]
    arms, runs = {}, {}
    for arm, identifier, scale in (
        ("methods", BINDING, 1.0),
        ("reference", REFERENCE, 4.0),
    ):
        values = [[1.5]] if arm == "methods" else [[1.25]]
        recipe_sha = sha256(Path(recipes[arm]).read_bytes())
        trials = [
            {
                "elapsed_ms": 10.0 * scale + trial,
                "fit_ns": [1e6 * scale] * 3,
                "predict_ns": [5e5 * scale] * 3,
            }
            for trial in range(3)
        ]
        arms[arm] = {
            "values": values,
            "folds": folds,
            "recipe_sha256": recipe_sha,
            "fit_shapes": [[2, 5], [2, 5], [4, 5]],
            "predict_shapes": [[2, 5], [2, 5], [1, 5]],
            "trials": trials,
        }
        runs[identifier] = {
            "recipe_sha256": recipe_sha,
            "output_sha256": digest(
                {"values": values, "sample_ids": ["q"], "folds": folds}
            ),
            "implementation": arm,
            "elapsed_ms": 99.0,
        }
    row = {
        "fixture_sha256": "f",
        "fit_ids": job["fit_ids"],
        "query_ids": ["q"],
        "arms": arms,
    }
    return job, row, runs


def test_operator_clock_excludes_the_pipeline_window(tmp_path):
    job, row, runs = _fixture(tmp_path)
    validate(job, row, runs)
    result = case(job, row, runs, {"binding": BINDING, "reference": REFERENCE}, 3)
    binding, reference = result["arms"]["binding"], result["arms"]["reference"]
    assert binding["operator_ms"] == pytest.approx(4.5)
    assert binding["receipt_window_ms"] == 11.0
    assert binding["sdk_orchestration_ms"] == pytest.approx(6.5)
    assert binding["operator_calls"]["fit"]["calls"] == 3
    assert reference["operator_ms"] == pytest.approx(18.0)
    assert result["archived_receipt_ms"] == {"binding": 99.0, "reference": 99.0}


def test_other_folds_or_outputs_are_refused(tmp_path):
    job, row, runs = _fixture(tmp_path)
    row["arms"]["methods"]["folds"] = list(reversed(row["arms"]["methods"]["folds"]))
    with pytest.raises(ValueError, match="other calibration folds"):
        validate(job, row, runs)
    job, row, runs = _fixture(tmp_path)
    row["arms"]["reference"]["values"] = [[1.0]]
    with pytest.raises(ValueError, match="archived SDK output"):
        validate(job, row, runs)
    job, row, runs = _fixture(tmp_path)
    row["arms"]["methods"]["trials"][1]["fit_ns"].pop()
    with pytest.raises(ValueError, match="fit and predict calls"):
        validate(job, row, runs)
