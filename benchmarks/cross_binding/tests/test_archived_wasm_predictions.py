"""Check how archived Python SDK regressions map to the Core WASM prediction route."""

import json
from argparse import Namespace

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.qualify_predict import digest, encode_array
from benchmarks.cross_binding.run_archived_wasm_predictions import (
    HOST,
    SOURCE,
    controls,
    host_case,
    plan,
    source_cases,
)

METHOD = "models.pls.pls_regression"
OPERATOR = "n4m.roles.PLSRegression"
REVISION = "r" * 40
MANIFEST = {
    METHOD: {
        "params": [{"name": "n_components"}],
        "roles": ["regressor"],
        "capabilities": ["predict"],
        "inputs": {"y": "required", "blocks": "none"},
    }
}
DATA = {
    "fit": {
        "sample_ids": ["a", "b"],
        "x": [[1.0, 2.0], [3.0, 4.0]],
        "y": [[0.1], [0.2]],
    },
    "evaluate": {"sample_ids": ["e"], "x": [[5.0, 6.0]]},
}


def effective(data):
    arrays = {
        "x_train": np.asarray(data["fit"]["x"], dtype="<f8"),
        "y_train": np.asarray(data["fit"]["y"], dtype="<f4").astype("<f8"),
        "x_eval": np.asarray(data["evaluate"]["x"], dtype="<f8"),
    }
    return {key: digest(encode_array(values)) for key, values in arrays.items()}


def source(revision=REVISION, recipe=None, fingerprints=None):
    return {
        "sha256": "a" * 64,
        "datasetSha256": "b" * 64,
        "run": {
            "method": METHOD,
            "mode": "in-n4a",
            "role": "binding",
            "scenario": "case-matched-routes",
            "runtime": {
                "library_revision": revision,
                "effective_input_sha256": fingerprints or effective(DATA),
            },
        },
        "recipe": recipe
        or {
            "language": "Python",
            "engine": "legacy",
            "pipeline": [
                {
                    "operator": "sklearn.model_selection.KFold",
                    "params": {"n_splits": 2},
                },
                {"operator": OPERATOR, "params": {"n_components": 1}, "id": "learner"},
            ],
        },
        "result": {
            "outputs": [{"name": "prediction", "sample_ids": ["e"], "values": [[1.0]]}]
        },
    }


def run_plan(archived, manifest=MANIFEST):
    return plan(METHOD, archived, DATA, manifest, {OPERATOR: METHOD}, REVISION)


def test_archived_regression_maps_to_the_estimator_inputs_and_the_owner_role():
    gap, detail = run_plan(source())
    assert gap is None
    assert detail["learner"]["params"] == {"n_components": 1}
    assert detail["effective"] == effective(DATA)
    # Binary32 targets enter the binary64 fit.
    assert detail["arrays"]["y_train"].tolist() == [
        [float(np.float32(0.1))],
        [float(np.float32(0.2))],
    ]


def test_other_revisions_are_filtered_not_replayed():
    assert run_plan(source(revision="o" * 40)) == (
        "other_revision",
        {"library_revision": "o" * 40},
    )


def test_fit_inputs_beyond_x_and_y_are_reported_as_owner_limitations():
    archived = source()
    archived["recipe"]["fit_influence"] = True
    gap, detail = run_plan(archived)
    assert gap == "core_role_limitation"
    assert "sample_weight" in detail["reason"]
    needs_blocks = {
        METHOD: {**MANIFEST[METHOD], "inputs": {"y": "required", "blocks": "required"}}
    }
    assert "blocks" in run_plan(source(), needs_blocks)[1]["reason"]


@pytest.mark.parametrize(
    ("archived", "message"),
    [
        (
            source(fingerprints={**effective(DATA), "y_train": "0" * 64}),
            "same estimator inputs",
        ),
        (
            source(recipe={"language": "Python", "engine": "legacy", "pipeline": []}),
            "final fit",
        ),
        (
            source(recipe={"language": "R", "engine": "legacy", "pipeline": []}),
            "binding run",
        ),
    ],
)
def test_unexpected_archives_are_refused(archived, message):
    with pytest.raises(ValueError, match=message):
        run_plan(archived)


def test_unknown_parameters_are_refused():
    archived = source()
    archived["recipe"]["pipeline"][1]["params"] = {"window": 3}
    with pytest.raises(ValueError, match="not in the manifest"):
        run_plan(archived)


def wasm_run(values=(1.0,), revision=REVISION, ids=("e",)):
    return {
        "id": "wasm-core-sdk",
        "role": "binding",
        "mode": "in-n4a",
        "runtime": {"methods_revision": revision},
        "outputs": [
            {"name": "prediction", "sample_ids": list(ids), "values": list(values)}
        ],
    }


def test_host_case_names_the_source_archive_and_stores_one_response_as_a_column():
    archived = source()
    case = host_case(archived, DATA, wasm_run(), effective(DATA), REVISION)
    (run,) = case["runs"]
    (check,) = case["comparisons"]
    assert case["id"] == "case-matched-routes-core-wasm" and run["id"] == HOST
    assert run["outputs"][0]["values"] == [[1.0]]
    assert run["runtime"]["input_archive_sha256"] == archived["sha256"]
    assert run["runtime"]["effective_input_sha256"] == effective(DATA)
    assert (check["left"], check["right"], check["status"]) == (HOST, SOURCE, "pass")
    assert check["right_archive_sha256"] == archived["sha256"]
    assert check["dataset_sha256"] == archived["datasetSha256"]
    assert (
        host_case(archived, DATA, wasm_run((1.5,)), effective(DATA), REVISION)[
            "comparisons"
        ][0]["status"]
        == "fail"
    )


@pytest.mark.parametrize("run", [wasm_run(revision="o" * 40), wasm_run(ids=("x",))])
def test_host_case_requires_the_candidate_build_and_the_ordered_held_out_rows(run):
    with pytest.raises(ValueError, match="candidate build"):
        host_case(source(), DATA, run, effective(DATA), REVISION)


def test_controls_recompute_the_reference_and_bind_the_standalone_operand():
    archived = source()
    case = {"tolerance": 1e-8}
    run = {"outputs": [{"name": "prediction", "sample_ids": ["e"], "values": [[1.0]]}]}
    reference = {
        "result": {
            "outputs": [
                {"name": "prediction", "sample_ids": ["e"], "values": [[1.0 + 1e-10]]}
            ]
        }
    }
    direct = {
        "id": "cpp-dev-release",
        "mode": "out-n4a",
        "runtime": {
            "dataset_sha256": archived["datasetSha256"],
            "library_revision": REVISION,
            "effective_input_sha256": effective(DATA),
        },
        "outputs": [{"name": "prediction", "sample_ids": ["e"], "values": [[1.0]]}],
    }
    matched = {"case": {"runs": [{"id": SOURCE, "mode": "in-n4a"}, direct]}}
    rows = controls(
        run, case, matched, archived, reference, Namespace(revision=REVISION)
    )
    assert [(row["comparison_kind"], row["right"], row["status"]) for row in rows] == [
        ("wasm_vs_reference", "reference", "pass"),
        ("wasm_vs_standalone", "cpp-dev-release", "pass"),
    ]
    direct["runtime"]["library_revision"] = "o" * 40
    with pytest.raises(ValueError, match="another build"):
        controls(run, case, matched, archived, reference, Namespace(revision=REVISION))


def test_source_cases_select_portable_matched_regressions(tmp_path):
    for name in ("python-dev-release.n4a", "python-blas-on.n4a", "classifier.n4a"):
        (tmp_path / name).write_bytes(b"")

    def case(identifier, native, **extra):
        return {
            "id": identifier,
            "kind": "prediction",
            "matchedReceipt": "r.json",
            "native": native,
            **extra,
        }

    index = {
        METHOD: {
            "cases": [
                case("kept", "python-dev-release.n4a"),
                case("variant", "python-blas-on.n4a"),
                case("unmatched", "python-dev-release.n4a", matchedReceipt=None),
                case("class", "classifier.n4a", kind="classification"),
            ]
        }
    }
    (tmp_path / "index.json").write_text(json.dumps(index))
    args = Namespace(preview=tmp_path, method=None, case=None)
    assert [(m, c["id"]) for m, c, _ in source_cases(args)] == [(METHOD, "kept")]
    args.case = [f"{METHOD}/kept", f"{METHOD}/absent"]
    with pytest.raises(ValueError, match="absent"):
        source_cases(args)
