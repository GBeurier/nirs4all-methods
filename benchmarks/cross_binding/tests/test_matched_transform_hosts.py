"""Check the identity checks and comparisons of the R and Octave transform hosts."""

import json

import numpy as np
import pytest

pytest.importorskip("nirs4all")

from benchmarks.cross_binding.run_matched_transform_hosts import (
    DIRECT,
    LIVE,
    SOURCE,
    WASM,
    comparisons,
    host_run,
    stage,
)
from benchmarks.cross_binding.run_matched_transform_routes import WASM_TERMINAL, digest
from benchmarks.cross_binding.run_transform_qualification import spectra

IDS = ["evaluate-1", "evaluate-2"]
AXIS = [4100.0, 4101.0, 4102.0]
FIT = np.asarray([[0.1, 0.2, 0.3], [1.5, -2.25, 3.0]])
EVALUATE = np.asarray([[0.5, 0.25, -1.0], [2.0, 4.0, 8.0]])
Y = [[1.0], [2.5]]
STEPS = [
    {"class": "n4m:preprocessing.smoothing.gaussian", "params": {"sigma": 0.6}},
    WASM_TERMINAL,
]


def case() -> dict:
    dataset = {
        "fit": {
            "sample_ids": ["fit-1", "fit-2"],
            "x": FIT.tolist(),
            "y": Y,
            "axis": AXIS,
        },
        "evaluate": {"sample_ids": IDS, "x": EVALUATE.tolist(), "y": Y, "axis": AXIS},
    }
    values = EVALUATE * 2.0
    operand = {"outputs": [spectra(IDS, AXIS, values, "test")]}
    inputs = {"x_train": FIT, "y_train": np.asarray(Y), "x_eval": EVALUATE}
    return {
        "method": "preprocessing.smoothing.gaussian",
        "id": "case",
        "dataset": dataset,
        "steps": STEPS,
        "source": {
            "sha256": "a",
            "datasetSha256": "b",
            "result": {
                "outputs": [spectra(IDS, AXIS, values.astype(np.float32), "test")]
            },
        },
        "wasm": {"sha256": "c", "result": operand},
        "direct": {"id": DIRECT, **operand},
        "live": {"id": LIVE, **operand},
        "inputs": {
            "sha256": {key: digest(value) for key, value in inputs.items()},
            "shapes": {key: list(value.shape) for key, value in inputs.items()},
        },
    }


def result(values: np.ndarray, prediction: str = "p") -> dict:
    item = case()
    return {
        "effective_input_raw_f64le_sha256": item["inputs"]["sha256"],
        "effective_input_shapes": item["inputs"]["shapes"],
        "sample_ids": IDS,
        "shape": [2, 3],
        "steps": [
            {"method_id": "preprocessing.smoothing.gaussian", "role": "transformer"},
            {"method_id": "models.regularized.ridge", "role": "regressor"},
        ],
        "fitted_state_replay_exact": True,
        "terminal_prediction_raw_f64le_sha256": prediction,
        "values": [f"{value:.17g}" for value in values.ravel()],
    }


class Args:
    revision = "r"
    library_sha = "l"


def test_hosts_pass_exactly_and_detect_one_ulp():
    item = case()
    exact = EVALUATE * 2.0
    runs = {
        "r": host_run("r", item, result(exact), {}, Args),
        "octave": host_run("octave", item, result(exact), {}, Args),
    }
    checks = comparisons(item, runs)
    assert {check["status"] for check in checks} == {"pass"}
    assert {(check["left"], check["right"]) for check in checks} >= {
        ("r-sdk-role-pipeline", DIRECT),
        ("octave-mex-role-pipeline", WASM),
        (SOURCE, "r-sdk-role-pipeline"),
        ("r-sdk-role-pipeline", LIVE),
    }
    shifted = exact.copy()
    shifted[0, 0] = np.nextafter(shifted[0, 0], np.inf)
    runs["octave"] = host_run("octave", item, result(shifted), {}, Args)
    failed = {
        c["comparison_kind"] for c in comparisons(item, runs) if c["status"] != "pass"
    }
    assert failed == {"octave_vs_standalone", "octave_vs_core_wasm_sdk", "r_vs_octave"}


def test_terminal_prediction_control_and_input_identity():
    item = case()
    values = EVALUATE * 2.0
    runs = {
        "r": host_run("r", item, result(values, "p"), {}, Args),
        "octave": host_run("octave", item, result(values, "q"), {}, Args),
    }
    (cross,) = [
        c for c in comparisons(item, runs) if c["comparison_kind"] == "r_vs_octave"
    ]
    assert cross["status"] == "fail" and not cross["terminal_prediction_digest_equal"]
    perturbed = result(values)
    perturbed["effective_input_raw_f64le_sha256"] = {
        **perturbed["effective_input_raw_f64le_sha256"],
        "x_eval": digest(np.nextafter(EVALUATE, np.inf)),
    }
    with pytest.raises(ValueError, match="host inputs"):
        host_run("r", item, perturbed, {}, Args)
    echoed = {
        **result(values),
        "numeric_parameters": [{"sigma": "0.60000000000000009"}, {}],
    }
    with pytest.raises(ValueError, match="parsed parameters"):
        host_run("octave", item, echoed, {}, Args)


def test_octave_stage_writes_exact_binary64_inputs(tmp_path):
    long_decimal = 0.10636458545923233
    dataset = case()["dataset"]
    dataset["fit"]["x"][0][0] = long_decimal
    data, recipe = stage(
        tmp_path, "case", "octave", json.dumps(dataset).encode(), STEPS
    )
    staged = np.fromfile(data.parent / "x_train.f64", "<f8").reshape(FIT.shape)
    assert staged[0, 0] == long_decimal
    assert np.array_equal(staged[1], FIT[1])
    assert json.loads(recipe.read_text())["language"] == "Octave"
