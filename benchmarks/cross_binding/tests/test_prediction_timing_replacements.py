"""An old observation can be retired only after the same comparison is remeasured."""

import copy
import hashlib
import json

import pytest

from benchmarks.cross_binding.paired_operator_timing import ORDER, WARMUPS
from benchmarks.cross_binding.retime_matched_predictions import (
    replacement_pairs,
    same_measurement,
    verify_projected_timings,
)

PAIR = {"metric": "rmse_rel", "value": 1e-12, "tolerance": 1e-8, "status": "pass"}


def test_only_the_bare_prediction_is_a_replacement_candidate():
    prior = {"id": "test", "language": "Python", "comparison": PAIR}
    current = {"id": "test-matched-routes", "kind": "prediction", "language": "Python",
               "comparison": PAIR, "cppNative": {"archive": "cpp-sdk-method.n4a"}}
    scenario = {"id": "test", "hardware": {"source": "local"}}
    matched = {"id": current["id"], "variants": [{"language": "R"}]}
    entry = {"cases": [prior, current], "scenarios": [scenario, matched]}

    assert list(replacement_pairs(entry)) == [(prior, current, scenario, matched)]
    prior["libraryArchives"] = [{"path": "another-reference.n4a"}]
    assert list(replacement_pairs(entry)) == []


@pytest.mark.parametrize("difference", [None, "dataset", "recipe", "result", "reference_version", "tolerance"])
def test_replacement_checks_inputs_recipe_reference_and_output(difference):
    prior = {"comparison": PAIR}
    current = copy.deepcopy(prior)
    row = {"native": {"name": "n4m", "language": "Python", "symbol": "n4m.roles.Ridge", "version": "1.6.0"},
           "reference": {"name": "sklearn", "language": "Python", "symbol": "Ridge", "version": "1.9.1"}}
    new_row = copy.deepcopy(row)
    result = {"outputs": [{"sample_ids": ["one"], "values": [[1.0]]}], "metrics": {"heldout_rmse": 0.1}}
    archive = {"datasetSha256": "dataset", "recipe": {"pipeline": ["test"]}, "result": result,
               "run": {"method": "test"}}
    before = [archive, archive]
    now = copy.deepcopy(before)
    if difference == "dataset":
        now[0]["datasetSha256"] = "different"
    elif difference == "recipe":
        now[0]["recipe"]["pipeline"] = ["different"]
    elif difference == "result":
        now[0]["result"]["outputs"][0]["values"] = [[2.0]]
    elif difference == "reference_version":
        new_row["reference"]["version"] = "1.4.2"
    elif difference == "tolerance":
        current["comparison"]["tolerance"] *= 2

    assert same_measurement(prior, current, row, new_row, before, now) is (difference is None)


def test_published_timing_is_bound_to_the_measurements_and_archive(tmp_path):
    archive = tmp_path / "run.n4a"
    archive.write_bytes(b"recorded run")
    hardware = {"source": "local", "threadsPerCell": 1, "concurrentCells": 1}
    operands = {role: {"archive": archive.name, "archiveSha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                       "samplesMs": [2.0, 3.0]} for role in ("native", "reference")}
    case = {"id": "test-matched-routes", "kind": "prediction", "native": archive.name,
            "reference": archive.name}
    timing = {"milliseconds": 2.5, "samples": 2, "statistic": "median", "timingScope": "SDK",
              "timingComparable": True}
    scenario = {"id": case["id"], "hardware": hardware, "native": dict(timing), "reference": dict(timing)}
    receipt = {"schema_version": 1, "records": [
        {"method": "test", "case": case["id"], "replaces": "test", "hardware": hardware,
         "scope": "SDK", "warmupRuns": 1, "operands": operands},
    ]}
    (tmp_path / "prediction-timing-replacements.json").write_text(json.dumps(receipt))
    catalog = {"test": {"cases": [case], "scenarios": [scenario]}}

    # Receipts that predate the alternated protocol are not projected.
    assert not verify_projected_timings(tmp_path, catalog)
    receipt["records"][0].update(warmupRuns=WARMUPS, order=ORDER)
    (tmp_path / "prediction-timing-replacements.json").write_text(json.dumps(receipt))
    assert verify_projected_timings(tmp_path, catalog)
    scenario["reference"]["milliseconds"] = 0.1
    with pytest.raises(ValueError, match="reference timing differs"):
        verify_projected_timings(tmp_path, catalog)
