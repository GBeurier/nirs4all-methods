"""Matched classifier cohorts attach the sealed linked Rust result beside the dynamic ones."""

import json
from pathlib import Path

import pytest

from benchmarks.cross_binding.stage_spectral_sdk_preview import classification_sources

METHOD = "models.classification.pls_lda"
SCENARIO = "holdout-1"
CASE = f"{SCENARIO}-matched-routes"
FOLDER = f"{SCENARIO}--pls_lda"
BUILDS = ("dev-release", "blas-on")


def write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return path


def sealed(root: Path, run_id: str, exit_code: str = "0") -> Path:
    write(root / "exit", exit_code)
    write(root / "sealed" / "comparison-index.json", {
        "method_id": METHOD, "cases": [{"id": f"{CASE}-rust-core", "runs": [{"id": run_id, "role": "binding"}]}]})
    return root / "sealed"


@pytest.fixture
def cohort(tmp_path):
    root, stage = tmp_path / "cohort", tmp_path / "stage"
    write(root / "full" / FOLDER / "evidence" / "comparison-index.json", {
        "method_id": METHOD, "cases": [{"id": CASE, "runs": []}]})
    write(root / "full" / FOLDER / "reference-evidence" / "comparison-index.json", {
        "method_id": METHOD, "cases": [{"id": f"{SCENARIO}-reference", "runs": [{"id": "python-reference"}]}]})
    write(root / "host-sweep" / "wasm-replay" / FOLDER / "replay.json", {"sourceArchiveSha256": "a" * 64})
    write(stage / METHOD / "comparison-index.json", {
        "method_id": METHOD, "cases": [{"id": SCENARIO, "runs": [{"id": "python-binding"}, {"id": "other"}]}]})
    for build in BUILDS:
        sealed(root / "host-sweep" / "rust" / FOLDER / build, f"rust-core-dynamic-{build}")
    return root, stage


def rust_runs(hosts):
    return sorted(run["id"] for _, _, control in hosts[(METHOD, CASE)] for run in control["runs"]
                  if run["id"].startswith("rust-core-"))


def test_the_dynamic_result_of_every_build_is_attached_without_a_linked_sweep(cohort):
    root, stage = cohort
    sources, hosts, replays = classification_sources(root, stage)
    assert [(source[1], source[2]["id"]) for source in sources] == [(METHOD, CASE)]
    assert rust_runs(hosts) == ["rust-core-dynamic-blas-on", "rust-core-dynamic-dev-release"]
    assert list(replays) == ["a" * 64]


def test_the_sealed_linked_result_is_attached_beside_the_dynamic_ones(cohort):
    root, stage = cohort
    sealed(root / "host-sweep" / "rust-linked" / FOLDER, "rust-core-linked-dev-release")
    _, hosts, _ = classification_sources(root, stage)
    assert rust_runs(hosts) == ["rust-core-dynamic-blas-on", "rust-core-dynamic-dev-release",
                                "rust-core-linked-dev-release"]
    folders = {Path(folder).parent.parent.name for folder, _, control in hosts[(METHOD, CASE)]
               if control["runs"][0]["id"] == "rust-core-linked-dev-release"}
    assert folders == {"rust-linked"}


def test_a_linked_run_that_did_not_exit_cleanly_is_refused(cohort):
    root, stage = cohort
    sealed(root / "host-sweep" / "rust-linked" / FOLDER, "rust-core-linked-dev-release", exit_code="1")
    with pytest.raises(ValueError, match="did not exit cleanly"):
        classification_sources(root, stage)
