"""Select archived Python SDK regressions for a host replay and attest their estimator inputs."""

import json
from argparse import Namespace

import pytest

from benchmarks.cross_binding import archived_prediction_sources as sources
from benchmarks.cross_binding.archived_prediction_sources import (
    archived_cases,
    attest_effective_inputs,
)

METHOD = "aom_pop.aom_pls"
DIGESTS = {"x_train": "a" * 64, "y_train": "b" * 64, "x_eval": "c" * 64}
SDK = {"sdk_git_commit": "d5376646"}


def case(identifier, native, **extra):
    return {"id": identifier, "kind": "prediction", "native": native, "matchedReceipt": None, **extra}


def index():
    return {
        METHOD: {"cases": [
            case("sdk", "python-binding.n4a"),
            case("matched", "python-dev-release.n4a", matchedReceipt="r.json"),
            case("bare", "python-dev-release.n4a"),
            case("build", "python-dev-release-builds-e1168a37.n4a", kind="builds"),
            case("untyped", "python-binding.n4a", kind=None),
            case("class", "python-binding.n4a", kind="classification"),
        ]},
        "other.method": {"cases": [case("sdk", "python-binding.n4a")]},
    }


def selected(**options):
    return [(method, item["id"]) for method, item in archived_cases(index(), **options)]


def test_default_selection_is_the_matched_portable_cohort():
    assert selected() == [(METHOD, "matched")]


def test_a_staged_sdk_archive_is_selected_by_its_run_name_without_a_matched_receipt():
    assert selected(source_run="python-binding", matched=False) == [("aom_pop.aom_pls", "sdk"), ("other.method", "sdk")]
    assert selected(source_run="python-dev-release", matched=False) == [(METHOD, "matched"), (METHOD, "bare")]


def test_selection_filters_by_method_and_case_and_never_takes_another_kind():
    options = {"source_run": "python-binding", "matched": False}
    assert selected(methods={METHOD}, **options) == [(METHOD, "sdk")]
    assert selected(cases=["other.method/sdk"], **options) == [("other.method", "sdk")]
    assert selected(kinds=("classification",), **options) == [(METHOD, "class")]
    assert ("aom_pop.aom_pls", "build") not in selected(source_run="python-dev-release-builds-e1168a37", matched=False)


def test_r_matrix_selection_skips_absent_catalog_entries_without_requested_scopes(tmp_path):
    from benchmarks.cross_binding.run_r_matched_predictions import source_cases

    scope = {"id": "sdk", "operation": "prediction", "host": "Python",
             "bindings": {"r": {"status": "missing"}},
             "primary": {"path": "python-binding.n4a", "sha256": "a" * 64}}
    matrix = {"errors": [], "release_sha": "candidate", "methods": {
        "model_selection.fanova": {"scopes": []},
        METHOD: {"scopes": [scope]},
    }}
    path = tmp_path / "matrix.json"
    path.write_text(json.dumps(matrix))
    args = Namespace(case=[f"{METHOD}/sdk"], method=None, matrix=path, revision="candidate")
    assert list(source_cases(args, index())) == [(METHOD, case("sdk", "python-binding.n4a"), "a" * 64)]
    with pytest.raises(ValueError, match="no matching case in the SDK preview"):
        list(source_cases(args, {}))


def source(recorded=None):
    runtime = {"sdk": "nirs4all.run", "sdk_source_revision": "d5376646"}
    if recorded is not None:
        runtime["effective_input_sha256"] = recorded
    return {"run": {"scenario": "synthetic-tall", "runtime": runtime}, "sha256": "e" * 64, "datasetSha256": "f" * 64}


def test_recorded_inputs_are_checked_without_a_replay(monkeypatch):
    monkeypatch.setattr("benchmarks.cross_binding.cpp_pipeline_prediction.replay_sdk_prediction_source",
                        lambda *_: pytest.fail("the archive recorded its inputs"))
    assert attest_effective_inputs(source(DIGESTS), {}, None, DIGESTS) is None
    with pytest.raises(ValueError, match="did not record the same estimator inputs"):
        attest_effective_inputs(source(DIGESTS), {}, None, {**DIGESTS, "x_eval": "0" * 64})


def test_cpp_prediction_rejects_a_different_sdk_even_with_recorded_estimator_inputs(monkeypatch):
    from benchmarks.cross_binding import cpp_pipeline_prediction as cpp

    archive = {**source(DIGESTS), "recipe": {}}
    archive["run"]["runtime"].update(python="3.11.15", numpy="2.4.6")
    active_sdk = {
        **SDK, "sdk": "nirs4all", "python": "3.11.14", "numpy": "1.26.4", "sdk_source_dirty": False,
    }

    def unexpected_fit(*_):
        pytest.fail("the C++ learner must not run in a different SDK environment")

    monkeypatch.setattr(cpp, "_sdk_predictions", unexpected_fit)
    with pytest.raises(ValueError, match="requires the recorded SDK"):
        cpp.run_prediction(METHOD, archive, None, {}, {"metadata": {}}, active_sdk)


def test_an_archive_without_recorded_inputs_needs_the_pinned_runtime():
    with pytest.raises(ValueError, match="provide the pinned Python SDK runtime"):
        attest_effective_inputs(source(), {}, None, DIGESTS)


def test_the_python_refit_is_the_proof_of_an_archive_without_recorded_inputs(monkeypatch):
    calls = []

    def replay(archive, data, runtime):
        calls.append((archive, data, runtime))
        return {"effective_input_sha256": DIGESTS}

    monkeypatch.setattr("benchmarks.cross_binding.cpp_pipeline_prediction.replay_sdk_prediction_source", replay)
    archive = source()
    assert attest_effective_inputs(archive, {"fit": 1}, SDK, DIGESTS) == {
        "source_archive_sha256": "e" * 64, "sdk_git_commit": "d5376646",
        "dataset_sha256": "f" * 64, "effective_input_sha256": DIGESTS}
    assert calls == [(archive, {"fit": 1}, SDK)]
    assert not sources.REPLAY_LOCK.locked()
    with pytest.raises(ValueError, match="differ from the archived Python refit"):
        attest_effective_inputs(archive, {}, SDK, {**DIGESTS, "y_train": "0" * 64})
