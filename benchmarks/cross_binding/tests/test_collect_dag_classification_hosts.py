import json
from hashlib import sha256
from pathlib import Path

import pytest

from benchmarks.cross_binding import collect_dag_classification_hosts as collector
from benchmarks.cross_binding.pipeline_qualification import DAG_CLASSIFICATION_WIRE

METHOD = "models.classification.pls_lda"
SCENARIO = "multiclass_holdout_v1-1735"
CLASSES = ["a", "b"]
IDS = ["s1", "s2"]
EXPECTED = {"dag_commit": "d" * 40, "r_sdk_commit": "e" * 40, "library_sha256": "f" * 64, "revision": "9" * 40}
CPP_SHA = "c" * 64
REPLAY_FLAGS = {"outputs_identical": True, "observations_identical": True, "dag_cv_scores_identical": True, "pass": True}


def _result(labels=("a", "b"), score=0.5):
    return {"outputs": [
        {"name": "prediction_labels", "sample_ids": IDS, "classes": CLASSES, "values": list(labels)},
        {"name": "decision_scores", "sample_ids": IDS, "classes": CLASSES, "values": [[score, -score]] * 2},
    ]}


def _host_record(host, digest, **runtime):
    return {"sha256": digest, "result": _result(),
            "recipe": {"source_case": {"cpp_reference_archive_sha256": CPP_SHA}},
            "run": {"runtime": {"dag_source_commit": EXPECTED["dag_commit"], "dag_source_dirty": False,
                                "native_library_sha256": EXPECTED["library_sha256"],
                                "methods_revision": EXPECTED["revision"],
                                **({"r_sdk_commit": EXPECTED["r_sdk_commit"], "r_sdk_dirty": False} if host == "r" else {}),
                                **runtime}}}


@pytest.fixture
def lane(tmp_path, monkeypatch):
    preview, root = tmp_path / "preview", tmp_path / "lane"
    for name in ("native.n4a", "reference.n4a", "cpp.n4a"):
        (preview / "m").mkdir(parents=True, exist_ok=True)
        (preview / "m" / name).write_bytes(name.encode())
    portable_sha = sha256(b"native.n4a").hexdigest()
    index = {METHOD: {"cases": [
        {"id": SCENARIO, "cppReference": {"archive": "m/cpp.n4a"}},
        {"id": f"{SCENARIO}-matched-routes", "kind": "classification", "native": "m/native.n4a",
         "reference": "m/reference.n4a",
         "classOutputs": [{"field": "prediction_labels"}, {"field": "decision_scores", "atol": 1e-8}]},
    ]}}
    (preview / "index.json").write_text(json.dumps(index))
    records, cases, replays = {}, [], {}
    for host in collector.HOSTS:
        archive = root / "runs" / "lda" / METHOD / SCENARIO / f"{host}-dag-binding.n4a"
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(f"sealed {host}".encode())
        digest = sha256(archive.read_bytes()).hexdigest()
        records[archive.resolve()] = _host_record(host, digest)
        cases.append({"archive_sha256": digest, "produce_exit": 0})
        replays[host] = {"exit": 0, "cases": [{"archive": "ignored", "archive_sha256": digest, "host": host,
                                               "method": METHOD, **REPLAY_FLAGS}]}
    (root / "results.json").write_text(json.dumps({"cases": cases, "replays": replays}))
    primary = {"sha256": portable_sha, "datasetSha256": "1" * 64, "result": _result(),
               "run": {"runtime": {"native_library_sha256": EXPECTED["library_sha256"],
                                   "build_profile": collector.PORTABLE}}}
    others = {"reference.n4a": {"result": _result(), "sha256": "2" * 64},
              "cpp.n4a": {"result": _result(), "sha256": CPP_SHA}, "native.n4a": primary}

    def read(archives, sdk, node, wires=None):
        assert wires == [collector.METHODS_WIRE] * 3 + [DAG_CLASSIFICATION_WIRE]
        return [others[archives[0].name], others["reference.n4a"], others["cpp.n4a"], records[archives[3].resolve()]]

    monkeypatch.setattr(collector, "read_archives", read)
    return preview, root, records, tmp_path / "out"


def run(lane, **changes):
    preview, root, _, out = lane
    out.mkdir(exist_ok=True)
    return collector.collect(preview, root, out, Path("sdk"), "node", **{**EXPECTED, **changes})


def test_each_sealed_host_run_gets_one_receipt_with_its_own_archive_and_recorded_replay(lane):
    report = run(lane)
    out = lane[3]
    assert report["refused"] == []
    assert [(row["scenario"], row["host"]) for row in report["attached"]] == [(SCENARIO, "r"), (SCENARIO, "octave")]
    assert all(row["portable_max_abs"] == row["cpp_max_abs"] == 0.0 for row in report["attached"])
    for host in collector.HOSTS:
        directory = out / METHOD / SCENARIO / host
        receipt = json.loads((directory / collector.RECEIPT).read_bytes())
        (case,) = receipt["cases"]
        (run_row,) = case["runs"]
        assert (case["id"], run_row["id"], run_row["wire"]) == (SCENARIO, f"{host}-dag-binding", DAG_CLASSIFICATION_WIRE)
        assert (directory / run_row["archive"]).read_bytes() == f"sealed {host}".encode()
        (row,) = case["comparisons"]
        assert row["right"] == f"python-{collector.PORTABLE}" and row["status"] == "pass" and row["scope"]
        assert row["right_archive_sha256"] == sha256(b"native.n4a").hexdigest()
        assert set(case["replay"]) == collector.REPLAY_KEYS and case["replay"]["host"] == host


@pytest.mark.parametrize(("change", "message"), [
    ({"dag_commit": "0" * 40}, "DAG-ML commit"),
    ({"revision": "0" * 40}, "Methods build or revision"),
    ({"library_sha256": "0" * 64}, "Methods build or revision"),
])
def test_a_host_run_of_another_commit_or_build_is_refused_without_a_receipt(lane, change, message):
    report = run(lane, **change)
    assert report["attached"] == [] and len(report["refused"]) == 2
    assert all(message in row["reason"] for row in report["refused"])
    assert not any(lane[3].rglob(collector.RECEIPT))


def test_the_r_sdk_commit_is_checked_for_the_r_host_only(lane):
    report = run(lane, r_sdk_commit="0" * 40)
    assert [row["host"] for row in report["attached"]] == ["octave"]
    assert "R SDK commit" in report["refused"][0]["reason"] and report["refused"][0]["host"] == "r"


def test_a_recipe_naming_another_cpp_reference_is_refused(lane):
    for record in lane[2].values():
        record["recipe"]["source_case"]["cpp_reference_archive_sha256"] = "0" * 64
    report = run(lane)
    assert report["attached"] == []
    assert all("another C++ pipeline reference" in row["reason"] for row in report["refused"])


def test_an_archive_without_a_clean_production_run_or_recorded_replay_is_refused(lane):
    root = lane[1]
    summary = json.loads((root / "results.json").read_bytes())
    summary["cases"][0]["produce_exit"] = 1
    summary["replays"]["octave"]["cases"] = []
    (root / "results.json").write_text(json.dumps(summary))
    report = run(lane)
    assert report["attached"] == []
    reasons = {row["host"]: row["reason"] for row in report["refused"]}
    assert "clean production run" in reasons["r"] and "no cold replay" in reasons["octave"]


def test_a_host_field_that_differs_from_the_portable_pipeline_is_refused(lane):
    for record in lane[2].values():
        record["result"] = _result(labels=("a", "a"))
    report = run(lane)
    assert report["attached"] == [] and len(report["refused"]) == 2
    assert all(row["reason"].startswith("fields differ") for row in report["refused"])
    assert not any(lane[3].rglob(collector.RECEIPT))


def test_a_host_without_a_sealed_run_for_a_scope_is_refused_and_the_other_is_still_attached(lane):
    next(lane[1].rglob("octave-dag-binding.n4a")).unlink()
    report = run(lane)
    assert [row["host"] for row in report["attached"]] == ["r"]
    assert report["refused"] == [{"method": METHOD, "scenario": SCENARIO, "host": "octave", "reason": "no sealed host run"}]


def test_sealed_runs_of_a_scope_the_preview_does_not_stage_are_refused_as_a_whole(lane):
    index = json.loads((lane[0] / "index.json").read_bytes())
    index[METHOD]["cases"].pop()
    (lane[0] / "index.json").write_text(json.dumps(index))
    with pytest.raises(ValueError, match="host runs and staged classifier scopes differ"):
        run(lane)


def test_a_host_run_sealed_twice_for_one_scope_is_refused(lane):
    twin = lane[1] / "runs" / "other" / METHOD / SCENARIO / "r-dag-binding.n4a"
    twin.parent.mkdir(parents=True)
    twin.write_bytes(b"another")
    with pytest.raises(ValueError, match="sealed twice"):
        collector.lane_archives(lane[1])


def test_a_replay_that_did_not_exit_cleanly_or_repeats_an_archive_is_refused(lane):
    root = lane[1]
    summary = json.loads((root / "results.json").read_bytes())
    summary["replays"]["r"]["exit"] = 2
    (root / "results.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="did not exit cleanly"):
        collector.lane_replays(root)
    summary["replays"]["r"]["exit"] = 0
    summary["replays"]["r"]["cases"] *= 2
    (root / "results.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="replayed twice"):
        collector.lane_replays(root)
