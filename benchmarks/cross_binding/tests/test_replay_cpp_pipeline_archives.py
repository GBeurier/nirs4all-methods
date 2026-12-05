"""The fresh-process replay of sealed C++ SDK archives accepts only exact reproductions of their own matched archive."""

import json
from argparse import Namespace
from pathlib import Path

import pytest

pytest.importorskip("nirs4all")
pytest.importorskip("n4m")

from benchmarks.cross_binding import cpp_pipeline_diagnostics, cpp_pipeline_spectral
from benchmarks.cross_binding import replay_cpp_pipeline_archives as replay_module

SOURCE, DATASET = "a" * 64, "b" * 64


def preview(tmp_path, receipt="native-cpp/run.n4a"):
    root = tmp_path / "preview"
    root.mkdir()
    cases = [{"id": "with-receipt", "native": "m/with-receipt/binding.n4a", "cppNative": {"archive": f"m/with-receipt/{receipt}"}},
             {"id": "without", "native": "m/without/binding.n4a"}]
    (root / "index.json").write_text(json.dumps({"m": {"cases": cases}, "other": {"cases": [
        {"id": "x", "native": "o/x/binding.n4a", "cppNative": {"archive": "o/x/native-cpp/run.n4a"}}]}}))
    return root


def archives(monkeypatch, runtime=None, outputs=None):
    sealed = {"run": {"scenario": "with-receipt", "runtime": runtime or {
                  "source_archive_sha256": SOURCE, "dataset_sha256": DATASET, "estimator_calls": [1]}},
              "datasetSha256": DATASET, "dataset": {}, "recipe": {"r": 1}, "result": {"outputs": outputs or ["o"]}}
    primary = {"sha256": SOURCE}
    monkeypatch.setattr(replay_module, "read_archives", lambda paths, *_: [sealed if "native-cpp" in str(paths[0]) else primary])
    monkeypatch.setattr(replay_module, "identify_build", lambda *_: {"library_path": "lib"})
    monkeypatch.setattr(replay_module, "runtime_versions", lambda _: (None, {}))
    return sealed


def args(tmp_path, kind="spectra", **change):
    return Namespace(preview=tmp_path / "preview", build_root=tmp_path, revision="e" * 40, core_sdk=Path("core"), node="node",
                     kind=kind, method=["m"], cpp_role_runner=Path("runner"), **change)


def run_spectral(outputs=("o",), recipe=None, calls=None):
    return lambda *_, **__: {"outputs": list(outputs), "recipe": recipe or {"r": 1},
                             "runtime": {"estimator_calls": calls or [1]}}


def test_a_spectra_archive_replays_exactly_and_only_the_selected_methods_with_a_receipt(tmp_path, monkeypatch):
    preview(tmp_path)
    archives(monkeypatch)
    monkeypatch.setattr(cpp_pipeline_spectral, "run_spectral_pipeline", run_spectral())
    assert replay_module.replay(args(tmp_path)) == [
        {"method": "m", "case": "with-receipt", "archive": "m/with-receipt/native-cpp/run.n4a", "replay": "exact"}]


@pytest.mark.parametrize("replayed", [run_spectral(outputs=("changed",)), run_spectral(recipe={"r": 2}),
                                      run_spectral(calls=[2])])
def test_a_spectra_replay_that_differs_in_outputs_recipe_or_estimator_calls_is_refused(tmp_path, monkeypatch, replayed):
    preview(tmp_path)
    archives(monkeypatch)
    monkeypatch.setattr(cpp_pipeline_spectral, "run_spectral_pipeline", replayed)
    with pytest.raises(ValueError, match="failed exact replay"):
        replay_module.replay(args(tmp_path))


def test_a_sealed_run_of_another_matched_archive_or_dataset_is_refused(tmp_path, monkeypatch):
    preview(tmp_path)
    monkeypatch.setattr(cpp_pipeline_spectral, "run_spectral_pipeline", lambda *_, **__: pytest.fail("no replay"))
    for runtime in ({"source_archive_sha256": "c" * 64, "dataset_sha256": DATASET, "estimator_calls": [1]},
                    {"source_archive_sha256": SOURCE, "dataset_sha256": "c" * 64, "estimator_calls": [1]},
                    {"dataset_sha256": DATASET, "estimator_calls": [1]}):
        archives(monkeypatch, runtime)
        with pytest.raises(ValueError, match="does not belong to its matched archive"):
            replay_module.replay(args(tmp_path))


def test_an_archive_outside_the_sealed_cpp_directory_is_refused(tmp_path, monkeypatch):
    preview(tmp_path, receipt="run.n4a")
    archives(monkeypatch)
    with pytest.raises(ValueError, match="is not a sealed C\\+\\+ archive"):
        replay_module.replay(args(tmp_path))


def test_a_diagnostics_archive_replays_with_the_runner_and_never_through_the_spectral_route(tmp_path, monkeypatch):
    preview(tmp_path)
    sealed = archives(monkeypatch)
    seen = []
    monkeypatch.setattr(cpp_pipeline_spectral, "run_spectral_pipeline", lambda *_, **__: pytest.fail("spectral route"))
    monkeypatch.setattr(cpp_pipeline_diagnostics, "verify_replay", lambda *call: seen.append(call))
    [row] = replay_module.replay(args(tmp_path, kind="diagnostics"))
    assert row["replay"] == "exact" and seen == [(sealed, tmp_path, "e" * 40, Path("runner"))]
    monkeypatch.setattr(cpp_pipeline_diagnostics, "verify_replay",
                        lambda *_: (_ for _ in ()).throw(ValueError("failed exact replay")))
    with pytest.raises(ValueError, match="failed exact replay"):
        replay_module.replay(args(tmp_path, kind="diagnostics"))
