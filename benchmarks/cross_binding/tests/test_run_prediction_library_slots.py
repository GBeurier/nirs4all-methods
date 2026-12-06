"""Check how library slots are chosen, refused and staged for archived prediction scopes."""

import json
from pathlib import Path

import pytest

from benchmarks.cross_binding import run_prediction_library_slots as slots
from benchmarks.cross_binding.prediction_library_evidence import IKPLS_SYMBOL

METHOD = "models.pls.pls_regression"


def reference_record(**overrides) -> dict:
    record = {
        "run": {
            "method": METHOD,
            "scenario": "case",
            "role": "reference",
            "mode": "in-n4a",
            "runtime": {"sdk_version": "1.4.15"},
        },
        "datasetSha256": "0" * 64,
        "recipe": {
            "language": "Python",
            "pipeline": [
                {
                    "id": "folds",
                    "operator": "sklearn.model_selection.KFold",
                    "params": {"n_splits": 2},
                },
                {
                    "id": "learner",
                    "operator": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": 2, "scale": False},
                },
            ],
        },
    }
    record.update(overrides)
    return record


def test_declared_slots_are_the_ones_the_verifier_reads():
    assert slots.slot_routes(METHOD, ["python-third-party-ikpls"]) == {
        "python-third-party-ikpls": IKPLS_SYMBOL
    }
    with pytest.raises(ValueError, match="no declared library slot"):
        slots.slot_routes(METHOD, ["python-third-party-unknown"])


@pytest.fixture
def archive(monkeypatch, tmp_path):
    raw = b'{"fit": {}, "evaluate": {}}'
    monkeypatch.setattr(slots, "dataset_bytes", lambda _: raw)

    def prepare(record):
        monkeypatch.setattr(slots, "read_archive", lambda *_: record)
        return slots.plan_slot(
            METHOD,
            "case",
            tmp_path,
            {"python-third-party-ikpls": IKPLS_SYMBOL},
            Path("sdk.js"),
            "node",
            "1.4.15",
        )

    return prepare, raw


def test_plan_replaces_only_the_learner_and_keeps_the_dataset_bytes(archive):
    prepare, raw = archive
    import hashlib

    record = reference_record(datasetSha256=hashlib.sha256(raw).hexdigest())
    plan = prepare(record)
    (alternative,) = plan["recipes"]
    assert alternative["role"] == "third_party"
    assert alternative["recipe"]["pipeline"][0] == record["recipe"]["pipeline"][0]
    assert alternative["recipe"]["pipeline"][-1]["operator"] == IKPLS_SYMBOL
    assert plan["data"] == json.loads(raw)


def test_plan_refuses_other_dataset_bytes_other_sdk_and_inexact_learner(archive):
    prepare, raw = archive
    import hashlib

    digest = hashlib.sha256(raw).hexdigest()
    with pytest.raises(ValueError, match="dataset.json differs"):
        prepare(reference_record())
    other_sdk = reference_record(datasetSha256=digest)
    other_sdk["run"]["runtime"]["sdk_version"] = "1.4.14"
    with pytest.raises(ValueError, match="reference ran in SDK 1.4.14"):
        prepare(other_sdk)
    scaled = reference_record(datasetSha256=digest)
    scaled["recipe"]["pipeline"][-1]["params"]["scale"] = True
    with pytest.raises(ValueError, match="unscaled"):
        prepare(scaled)
    other_scenario = reference_record(datasetSha256=digest)
    other_scenario["run"]["scenario"] = "elsewhere"
    with pytest.raises(ValueError, match="does not hold this scope"):
        prepare(other_scenario)


def test_stage_never_rewrites_the_shared_index(monkeypatch, tmp_path):
    source, results, out = (
        tmp_path / "preview",
        tmp_path / "results",
        tmp_path / "staged",
    )
    (source / METHOD / "case").mkdir(parents=True)
    catalog = {
        METHOD: {
            "scenarios": [{"id": "case", "libraries": []}],
            "cases": [{"id": "case", "native": "n", "reference": "r"}],
        }
    }
    (source / "index.json").write_text(json.dumps(catalog))
    (source / METHOD / "case" / "python-reference.n4a").write_bytes(b"reference")
    (results / METHOD / "case").mkdir(parents=True)
    (results / METHOD / "case" / "python-third-party-ikpls.n4a").write_bytes(b"slot")
    monkeypatch.setattr(slots, "read_archive", lambda *_: {})
    monkeypatch.setattr(
        slots,
        "prediction_libraries",
        lambda *_, case=None: ([{"name": "ikpls"}], [{"label": "ikpls SDK archive", "path": "p"}]),
    )
    args = type(
        "Args",
        (),
        {
            "preview": source,
            "results": results,
            "out": out,
            "core_sdk": Path("sdk.js"),
            "node": "node",
        },
    )()
    assert slots.stage(args) == 0
    staged = json.loads((out / "index.json").read_text())
    assert staged[METHOD]["scenarios"][0]["libraries"] == [{"name": "ikpls"}]
    assert staged[METHOD]["cases"][0]["libraryArchives"][0]["path"] == "p"
    assert json.loads((source / "index.json").read_text()) == catalog
    assert not (source / METHOD / "case" / "python-third-party-ikpls.n4a").exists()
    assert (
        out / METHOD / "case" / "python-third-party-ikpls.n4a"
    ).read_bytes() == b"slot"

    def reject(*_, case=None):
        raise ValueError("slot evidence differs")

    monkeypatch.setattr(slots, "prediction_libraries", reject)
    args.out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="slot evidence differs"):
        slots.stage(args)
    assert not args.out.exists()
