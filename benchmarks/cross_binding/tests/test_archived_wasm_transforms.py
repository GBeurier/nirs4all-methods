"""Check how archived Python SDK transform cases map to the Core WASM SDK route."""

import json
import subprocess
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_archived_wasm_transforms import (
    HOST,
    PAIRED_PROFILE,
    PROFILE,
    REPLAY,
    SOURCE,
    host_case,
    plan,
    replay,
    run_replay,
)
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL, digest

ROLES = {
    "n4m.roles.SNV": "preprocessing.scatter.snv",
    "n4m.roles.DS": "models.transfer.ds",
}
NONE = {name: "none" for name in ("axis", "target_domain")}
MANIFEST = {
    "preprocessing.scatter.snv": {
        "params": [{"name": "ddof"}],
        "inputs": {**NONE, "y": "optional"},
        "capabilities": ["transform", "column_aligned"],
    },
    "preprocessing.alignment.xcorr_align": {
        "params": [{"name": "max_shift"}],
        "inputs": {**NONE, "y": "optional"},
        "capabilities": ["transform"],
    },
    "models.transfer.ds": {
        "params": [],
        "inputs": {**NONE, "target_domain": "required"},
        "capabilities": ["transform"],
    },
}
PARTITION = {
    "sample_ids": ["a"],
    "x": [[1.0, 2.0]],
    "x_dtype": "float32",
    "axis": [1.0, 2.0],
    "axis_unit": "nm",
}


def source(operator, params=None, dataset=None, output=None):
    step = {"operator": operator, "params": params or {}, "id": "transform"}
    return {
        "recipe": {
            "language": "Python",
            "pipeline": [
                step,
                {"id": "observer", "operator": "qualification_capture_spectra"},
            ],
        },
        "dataset": dataset or {"fit": PARTITION, "evaluate": PARTITION},
        "result": {"outputs": [output or {"name": "spectra"}]},
    }


def test_role_step_maps_to_the_same_owner_method_and_parameters():
    gap, detail = plan(
        "preprocessing.scatter.snv",
        source("n4m.roles.SNV", {"ddof": 1}),
        MANIFEST,
        ROLES,
    )
    assert gap is None
    assert detail["recipe"] == {
        "language": "JavaScript",
        "inputProfile": PROFILE,
        "pipeline": [
            {"class": "n4m:preprocessing.scatter.snv", "params": {"ddof": 1}},
            WASM_TERMINAL,
        ],
    }


def test_unknown_parameters_are_refused():
    with pytest.raises(ValueError, match="not in the manifest"):
        plan(
            "preprocessing.scatter.snv",
            source("n4m.roles.SNV", {"window": 3}),
            MANIFEST,
            ROLES,
        )


@pytest.mark.parametrize(
    ("method", "case", "expected"),
    [
        (
            "preprocessing.scatter.snv",
            source(
                "n4m.roles.SNV",
                output={"name": "spectra", "partition": "generated_calibration"},
            ),
            "generated_calibration_output",
        ),
        (
            "models.transfer.ds",
            source(
                "n4m.roles.DS",
                dataset={"fit": PARTITION, "evaluate": PARTITION, "target_domain": {}},
            ),
            "unsupported_fit_input_profile",
        ),
        ("preprocessing.scatter.snv", source("MethodsSdkSnv"), "no_owner_role_recipe"),
        (
            "preprocessing.alignment.xcorr_align",
            source("n4m.roles.SNV"),
            "no_owner_role_recipe",
        ),
    ],
)
def test_unsupported_cases_are_classified(method, case, expected):
    assert plan(method, case, MANIFEST, ROLES)[0] == expected


def test_paired_transfer_keeps_its_named_calibration_input():
    archived = source("n4m.roles.DS", dataset={"fit": PARTITION, "evaluate": PARTITION, "target_domain": {}})
    archived["recipe"]["pipeline"][0]["controller"] = "qualification_paired_calibration"

    gap, detail = plan("models.transfer.ds", archived, MANIFEST, ROLES)

    assert gap is None
    assert detail["recipe"]["inputProfile"] == PAIRED_PROFILE
    assert detail["recipe"]["pipeline"][0]["class"] == "n4m:models.transfer.ds"


def test_archived_aom_axis_profile_covers_the_witness_operator_bank():
    method = "aom_pop.aom_preprocessing"
    operator = "n4m.roles.AOMPreprocessing"
    params = {"op_kinds": [0, 15], "param_offsets": [0, 0, 1], "op_params": [1], "gating_mode": "hard"}
    manifest = {method: {"params": [{"name": name} for name in params], "inputs": NONE,
                         "capabilities": ["transform"]}}

    assert plan(method, source(operator, params), manifest, {operator: method})[0] is None
    other_bank = {**params, "op_kinds": [0, 7]}
    assert plan(method, source(operator, other_bank), manifest, {operator: method})[0] == "owner_not_column_aligned"


def test_missing_column_alignment_keeps_the_recipe_for_the_observed_refusal():
    roles = {
        **ROLES,
        "n4m.roles.CrossCorrelationAlignment": "preprocessing.alignment.xcorr_align",
    }
    gap, detail = plan(
        "preprocessing.alignment.xcorr_align",
        source("n4m.roles.CrossCorrelationAlignment"),
        MANIFEST,
        roles,
    )
    assert gap == "owner_not_column_aligned"
    assert (
        detail["recipe"]["pipeline"][0]["class"]
        == "n4m:preprocessing.alignment.xcorr_align"
    )


def wasm_run(values, y_digest):
    fit = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    evaluate = np.asarray([[5.0, 6.0]])
    return {
        "id": "javascript",
        "role": "binding",
        "mode": "in-n4a",
        "runtime": {
            "methods_revision": "r",
            "effective_input_raw_f64le_sha256": {
                "x_train": digest(fit),
                "y_train": y_digest,
                "x_eval": digest(evaluate),
            },
        },
        "outputs": [
            {
                "name": "spectra",
                "sample_ids": ["e"],
                "axis": [1.0, 2.0],
                "axis_unit": "nm",
                "values": values,
            }
        ],
    }


@pytest.mark.parametrize(
    ("targets", "y"),
    [
        (None, [[0.0], [1.0]]),
        ([0.1, 0.2], np.float32([[0.1], [0.2]]).astype(float).tolist()),
    ],
)
def test_host_case_rounds_wasm_spectra_and_names_the_source_archive(targets, y):
    fit = {"sample_ids": ["a", "b"], "x": [[1.0, 2.0], [3.0, 4.0]]}
    if targets is not None:
        fit["y"] = targets
    record = {
        "sha256": "source-archive",
        "datasetSha256": "source-dataset",
        "dataset": {"fit": fit, "evaluate": {"sample_ids": ["e"], "x": [[5.0, 6.0]]}},
        "result": {
            "outputs": [
                {
                    "name": "spectra",
                    "sample_ids": ["e"],
                    "axis": [1.0, 2.0],
                    "axis_unit": "nm",
                    "values": [[float(np.float32(0.1)), 2.0]],
                }
            ]
        },
    }

    class Args:
        revision = "r"

    case = host_case(
        record, wasm_run([[0.1, 2.0]], digest(np.asarray(y))), "case", Args
    )
    (check,) = case["comparisons"]
    assert (check["left"], check["right"], check["status"]) == (SOURCE, HOST, "pass")
    assert (
        check["left_archive_sha256"]
        == case["runs"][0]["runtime"]["input_archive_sha256"]
    )
    with pytest.raises(ValueError, match="archived inputs"):
        host_case(
            record, wasm_run([[0.1, 2.0]], digest(np.zeros((2, 1)) + 7)), "case", Args
        )


def replayed(tmp_path, monkeypatch, status=0):
    """Capture the command of a Core replay and answer with a passing receipt."""
    commands = []
    receipt = {
        "sourceArchiveSha256": "a" * 64,
        "datasetSha256": "b" * 64,
        "runtime": {"methods_revision": "r"},
        "comparisons": [{"maxAbsoluteDifference": 0.0, "passed": True}],
    }

    def run(command, **options):
        commands.append((command, options))
        return subprocess.CompletedProcess(
            command, status, json.dumps(receipt), "boom"
        )

    monkeypatch.setattr(subprocess, "run", run)
    args = Namespace(
        node="node",
        core_sdk=Path("core.js"),
        methods_sdk=Path("methods.js"),
        output=tmp_path,
    )
    return commands, args


def test_the_existing_replay_command_and_row_are_unchanged(tmp_path, monkeypatch):
    commands, args = replayed(tmp_path, monkeypatch)
    row = replay(tmp_path / "x" / "core-wasm-sdk.n4a", args, operation="predict")
    ((command, options),) = commands
    assert command == [
        "node",
        str(REPLAY),
        "--core-sdk",
        "core.js",
        "--methods-sdk",
        "methods.js",
        "--archive",
        str(tmp_path / "x" / "core-wasm-sdk.n4a"),
        "--tolerance",
        "0",
        "--operation",
        "predict",
    ]
    assert options["timeout"] == 600
    assert row == {
        "archive": "x/core-wasm-sdk.n4a",
        "archive_sha256": "a" * 64,
        "dataset_sha256": "b" * 64,
        "methods_revision": "r",
        "max_abs_error": 0.0,
        "status": "pass",
    }


def test_another_replay_script_runs_with_the_same_exact_arguments(
    tmp_path, monkeypatch
):
    commands, args = replayed(tmp_path, monkeypatch)
    run_replay(Path("other.mjs"), tmp_path / "a.n4a", args)
    ((command, _),) = commands
    assert command[:2] == ["node", "other.mjs"] and command[-2:] == ["--tolerance", "0"]
    # Exit 1 is a failed comparison that the receipt reports; anything else is an error.
    commands, args = replayed(tmp_path, monkeypatch, status=2)
    with pytest.raises(RuntimeError, match="WASM replay failed"):
        run_replay(REPLAY, tmp_path / "a.n4a", args)
