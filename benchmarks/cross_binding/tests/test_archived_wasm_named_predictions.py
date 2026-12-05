"""Check how archived Python SDK regressions map to the Core WASM named-fit-input route."""

import copy
import json
import zipfile
from argparse import Namespace

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding import run_archived_wasm_named_predictions as named
from benchmarks.cross_binding import run_prediction_qualification
from benchmarks.cross_binding.qualify_predict import digest, encode_array
from benchmarks.cross_binding.run_archived_wasm_named_predictions import (
    ATTESTED,
    WEIGHT_POLICY,
    named_plan,
    plan_case,
    sealed_cases,
    stage_imported,
)

METHOD = "models.multiblock.mb_pls"
OPERATOR = "n4m.roles.MBPLS"
REVISION = "r" * 40
FIT_X = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.5, 2.5, 3.5, 4.5]]
EVAL_X = [[2.0, 3.0, 4.0, 5.0]]
INPUTS = {
    "y": "required",
    "blocks": "none",
    "feature_groups": "none",
    "sample_weight": "none",
    "target_domain": "none",
}


def manifest(**consumed):
    return {
        METHOD: {
            "params": [{"name": "n_components"}],
            "roles": ["regressor"],
            "capabilities": ["predict"],
            "inputs": {**INPUTS, **consumed},
        }
    }


def dataset(fit_x=FIT_X, eval_x=EVAL_X, **extra):
    return {
        "fit": {
            "sample_ids": ["f1", "f2", "f3"],
            "x": fit_x,
            "y": [[0.1], [0.2], [0.3]],
        },
        "evaluate": {"sample_ids": ["e1"], "x": eval_x},
        **extra,
    }


def effective(data):
    arrays = {
        "x_train": np.asarray(data["fit"]["x"], dtype="<f8"),
        "y_train": np.asarray(data["fit"]["y"], dtype="<f4").astype("<f8"),
        "x_eval": np.asarray(data["evaluate"]["x"], dtype="<f8"),
    }
    return {key: digest(encode_array(values)) for key, values in arrays.items()}


def source(data=None, params=None, revision=REVISION, fingerprints=None, **recipe):
    data = data or dataset()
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
                "effective_input_sha256": fingerprints or effective(data),
            },
        },
        "recipe": {
            "language": "Python",
            "engine": "legacy",
            "pipeline": [
                {
                    "operator": "sklearn.model_selection.KFold",
                    "params": {"n_splits": 2},
                },
                {
                    "operator": OPERATOR,
                    "params": {"n_components": 1, **(params or {})},
                    "id": "learner",
                },
            ],
            **recipe,
        },
        "result": {
            "outputs": [{"name": "prediction", "sample_ids": ["e1"], "values": [[1.0]]}]
        },
    }


def plan(archived, data=None, entries=None):
    return named_plan(
        METHOD,
        archived,
        data or dataset(),
        entries or manifest(),
        {OPERATOR: METHOD},
        REVISION,
    )


def test_blocks_move_from_the_archived_params_to_the_fit_inputs_only_when_consumed():
    gap, detail = plan(
        source(params={"blocks": [2, 2]}), entries=manifest(blocks="required")
    )
    assert gap is None
    assert detail["recipe"]["fit_inputs"] == {"blocks": [2, 2]}
    assert detail["recipe"]["pipeline"] == [
        {"class": f"n4m:{METHOD}", "params": {"n_components": 1}}
    ]
    assert detail["fit_hashes"] == {
        "blocks": named.sha(np.asarray([2, 2], dtype="<f8").tobytes())
    }
    assert detail["effective"] == effective(dataset())
    # Binary32 targets enter the binary64 fit.
    assert detail["arrays"]["y_train"].ravel().tolist() == [
        float(np.float32(v)) for v in (0.1, 0.2, 0.3)
    ]
    gap, detail = plan(source(params={"blocks": [2, 2]}))
    assert gap == "named_input_capability_gap"
    assert "neither a" in detail["reason"] and "blocks" in detail["reason"]


def test_feature_groups_move_to_the_fit_inputs():
    gap, detail = plan(
        source(params={"feature_groups": [0, 0, 1, 1]}),
        entries=manifest(feature_groups="required"),
    )
    assert gap is None and detail["recipe"]["fit_inputs"] == {
        "feature_groups": [0, 0, 1, 1]
    }


def test_a_required_fit_input_that_the_archive_does_not_hold_is_reported_not_invented():
    gap, detail = plan(source(), entries=manifest(blocks="required"))
    assert (
        gap == "named_input_capability_gap" and "unarchived blocks" in detail["reason"]
    )


def test_unknown_params_and_other_revisions_are_not_mapped():
    gap, detail = plan(source(params={"window": 3}))
    assert gap == "named_input_capability_gap" and "'window'" in detail["reason"]
    assert plan(source(revision="o" * 40)) == (
        "other_revision",
        {"library_revision": "o" * 40},
    )


def test_sample_weights_are_the_attested_refit_weights_never_derived_from_sample_ids(
    monkeypatch,
):
    calls = []

    def refit(archived, data):
        calls.append(archived["sha256"])
        # Not 1 / count: the harness must take what the archived estimator received.
        return [0.5, 0.25, 0.25], {
            "archive_sha256": archived["sha256"],
            "sample_weight_sha256": "w" * 64,
        }

    monkeypatch.setattr(
        run_prediction_qualification, "archived_refit_sample_weight", refit
    )
    data = dataset(physical_sample_ids=["p1", "p1", "p2"])
    gap, detail = plan(
        source(data, fit_influence=copy.deepcopy(WEIGHT_POLICY)),
        data,
        manifest(sample_weight="optional"),
    )
    assert gap is None and calls == ["a" * 64]
    assert detail["recipe"]["fit_inputs"] == {"sample_weight": [0.5, 0.25, 0.25]}
    assert detail["attestation"]["sample_weight_sha256"] == "w" * 64
    assert set(ATTESTED) >= {"archive_sha256", "sample_weight_sha256"}
    other = {**WEIGHT_POLICY, "mode": "inverse_variance"}
    gap, detail = plan(
        source(data, fit_influence=other), data, manifest(sample_weight="optional")
    )
    assert (
        gap == "named_input_capability_gap"
        and "unsupported fit influence" in detail["reason"]
    )
    assert calls == ["a" * 64]
    gap, _ = plan(source(data, fit_influence=copy.deepcopy(WEIGHT_POLICY)), data)
    assert gap == "named_input_capability_gap" and calls == ["a" * 64]


def test_the_target_domain_is_the_archived_calibration_sidecar():
    sidecar = {
        "sample_ids": ["t1", "t2"],
        "x": [[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]],
    }
    data = dataset(target_domain=sidecar)
    gap, detail = plan(
        source(data, target_domain="calibration_sidecar"),
        data,
        manifest(target_domain="required"),
    )
    assert gap is None
    assert detail["recipe"]["fit_inputs"] == {"X_target": "target_domain"}
    assert detail["fit_hashes"]["X_target"] == named.sha(
        np.asarray(sidecar["x"], dtype="<f8").tobytes()
    )
    gap, detail = plan(
        source(target_domain="calibration_sidecar"),
        entries=manifest(target_domain="required"),
    )
    assert (
        gap == "named_input_capability_gap"
        and "no archived calibration_sidecar" in detail["reason"]
    )
    with pytest.raises(ValueError, match="does not use"):
        plan(source(data), data, manifest(target_domain="required"))
    rounded = dataset(
        target_domain={**sidecar, "x": [[0.1, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]]}
    )
    with pytest.raises(ValueError, match="binary32"):
        plan(
            source(rounded, target_domain="calibration_sidecar"),
            rounded,
            manifest(target_domain="required"),
        )


def test_missing_values_are_nan_only_under_the_archived_ignore_policy():
    holes = dataset(
        fit_x=[[1.0, None, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0], [1.5, 2.5, 3.5, 4.5]]
    )
    gap, detail = plan(source(holes, na_policy="ignore"), holes)
    assert gap is None and detail["recipe"]["na_policy"] == "ignore"
    assert np.isnan(detail["arrays"]["x_train"]).sum() == 1
    with pytest.raises(ValueError, match="na_policy ignore"):
        plan(source(holes), holes)
    with pytest.raises(ValueError, match="na_policy ignore"):
        plan(source(na_policy="ignore"))
    gap, detail = plan(source(holes, na_policy="drop"), holes)
    assert (
        gap == "named_input_capability_gap"
        and "missing-value policy drop" in detail["reason"]
    )


@pytest.mark.parametrize(
    ("archived", "message"),
    [
        (
            source(fingerprints={**effective(dataset()), "y_train": "0" * 64}),
            "same estimator inputs",
        ),
        (
            {
                **source(),
                "recipe": {"language": "Python", "engine": "legacy", "pipeline": []},
            },
            "final fit",
        ),
        ({**source(), "recipe": {**source()["recipe"], "language": "R"}}, "final fit"),
        (
            {**source(), "recipe": {**source()["recipe"], "unaudited": True}},
            "final fit",
        ),
    ],
)
def test_unexpected_archives_are_refused(archived, message):
    with pytest.raises(ValueError, match=message):
        plan(archived)


def stage(tmp_path, data, recipe_extra=None):
    archive = tmp_path / "python-dev-release.n4a"
    raw = json.dumps(data).encode()
    with zipfile.ZipFile(archive, "w") as package:
        package.writestr("dataset.json", raw)
    archived = {**source(data, **(recipe_extra or {})), "datasetSha256": named.sha(raw)}
    reference = {
        "datasetSha256": archived["datasetSha256"],
        "run": {
            "method": METHOD,
            "scenario": "case-matched-routes",
            "role": "reference",
        },
    }
    return archive, archived, reference


def test_only_cases_that_the_existing_route_refuses_are_planned(tmp_path, monkeypatch):
    archive, archived, reference = stage(
        tmp_path, dataset(), {"params": {"blocks": [2, 2]}}
    )
    args = Namespace(revision=REVISION)
    roles = {OPERATOR: METHOD}
    # With blocks required, the Core role pipelines cannot carry the case and the named route can.
    _, status, detail = plan_case(
        METHOD,
        {},
        archive,
        archived,
        reference,
        manifest(blocks="required"),
        roles,
        args,
    )
    assert status is None and detail["recipe"]["fit_inputs"] == {"blocks": [2, 2]}
    # Without a required fit input the existing route keeps the case and nothing is mapped.
    archive, archived, reference = stage(tmp_path, dataset())
    _, status, detail = plan_case(
        METHOD, {}, archive, archived, reference, manifest(), roles, args
    )
    assert (status, detail) == ("existing_route", {})
    reference["run"]["role"] = "binding"
    with pytest.raises(ValueError, match="differ from the source archive"):
        plan_case(METHOD, {}, archive, archived, reference, manifest(), roles, args)


def sealed_run(tmp_path, **overrides):
    """Write an earlier run root of the named profile with one sealed case."""
    root = tmp_path / "earlier"
    folder = root / "evidence" / METHOD / "case-matched-routes-core-wasm"
    folder.mkdir(parents=True)
    (folder / "core-wasm-sdk.n4a").write_bytes(b"archive")
    (folder / "core-wasm-sdk.receipt.json").write_bytes(b"{}")
    indexed = {"id": "case-matched-routes-core-wasm", "runs": [], "comparisons": []}
    (root / "evidence" / METHOD / "comparison-index.json").write_text(
        json.dumps({"method_id": METHOD, "cases": [indexed]})
    )
    runtime = {
        "core_sdk_module_sha256": "c" * 64,
        "core_revision": "987d3e8",
        "methods_wasm_module_sha256": "d" * 64,
        "methods_wasm_sha256": "e" * 64,
        "named_driver_sha256": named.sha(named.DRIVER.read_bytes()),
        "named_replay_sha256": named.sha(named.REPLAY.read_bytes()),
        "named_operations_sha256": named.sha(named.OPERATIONS.read_bytes()),
    }
    summary = {
        "profile": named.PROFILE,
        "revision": REVISION,
        "failures": [],
        "execution_errors": [],
        "environment": {**runtime, **overrides.pop("environment", {})},
        "replays": [
            {
                "method": METHOD,
                "case": "case-matched-routes",
                "route": named.ROUTE,
                "status": "pass",
            }
        ],
        "named_input_verifications": [
            {
                "method": METHOD,
                "case": "case-matched-routes",
                "checks": {"replay": True},
            }
        ],
        **overrides,
    }
    (root / "summary.json").write_text(json.dumps(summary))
    return root


def pinned(tmp_path):
    core, methods = tmp_path / "core.js", tmp_path / "index.js"
    core.write_bytes(b"core")
    methods.write_bytes(b"methods")
    methods.with_name("n4m.wasm").write_bytes(b"wasm")
    return Namespace(
        revision=REVISION, core_sdk=core, core_revision="987d3e8", methods_sdk=methods
    )


def test_earlier_runs_are_imported_only_on_the_same_pinned_runtime(tmp_path):
    args = pinned(tmp_path)
    environment = {
        "core_sdk_module_sha256": named.sha(args.core_sdk.read_bytes()),
        "methods_wasm_module_sha256": named.sha(args.methods_sdk.read_bytes()),
        "methods_wasm_sha256": named.sha(
            args.methods_sdk.with_name("n4m.wasm").read_bytes()
        ),
    }
    root = sealed_run(tmp_path, environment=environment)
    ((key, item),) = sealed_cases([root], args).items()
    assert key == (METHOD, "case-matched-routes")
    assert item["indexed"]["id"] == "case-matched-routes-core-wasm"
    for number, broken in enumerate(
        (
            {"environment": {**environment, "core_revision": "other"}},
            {"environment": {**environment, "named_driver_sha256": "0" * 64}},
            {"failures": [{"status": "fail"}]},
            {"revision": "o" * 40},
            {"profile": "something-else"},
            {
                "named_input_verifications": [
                    {
                        "method": METHOD,
                        "case": "case-matched-routes",
                        "checks": {"replay": False},
                    }
                ]
            },
        )
    ):
        other = tmp_path / f"other{number}"
        other.mkdir()
        root = sealed_run(
            other, **copy.deepcopy({"environment": environment, **broken})
        )
        with pytest.raises(ValueError, match="clean run|single passing"):
            sealed_cases([root], args)


def test_imported_archives_keep_their_bytes_and_are_the_only_indexed_cases(tmp_path):
    args = pinned(tmp_path)
    environment = {
        "core_sdk_module_sha256": named.sha(args.core_sdk.read_bytes()),
        "methods_wasm_module_sha256": named.sha(args.methods_sdk.read_bytes()),
        "methods_wasm_sha256": named.sha(
            args.methods_sdk.with_name("n4m.wasm").read_bytes()
        ),
    }
    root = sealed_run(tmp_path, environment=environment)
    ((_, item),) = sealed_cases([root], args).items()
    target = tmp_path / "out" / METHOD
    provenance = stage_imported(target, [item])
    assert (
        target / "case-matched-routes-core-wasm" / "core-wasm-sdk.n4a"
    ).read_bytes() == b"archive"
    index = json.loads((target / "comparison-index.json").read_bytes())
    assert [case["id"] for case in index["cases"]] == ["case-matched-routes-core-wasm"]
    assert provenance[0]["files"]["core-wasm-sdk.n4a"] == named.sha(b"archive")
    assert provenance[0]["source_summary_sha256"] == item["summary_sha256"]
