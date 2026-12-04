"""Verify final estimator fingerprints through a fresh Python SDK run."""

import numpy as np
import pytest

from benchmarks.cross_binding.qualification_scenarios import ANCHOR_SCENARIOS, generate
from benchmarks.cross_binding.qualify_predict import digest, encode_array


def test_simpls_records_the_final_calibration_and_heldout_estimator_inputs():
    pytest.importorskip("n4m")
    pytest.importorskip("nirs4all.controllers")
    from benchmarks.cross_binding.run_prediction_qualification import (
        prediction_recipes,
        sdk_predictions,
    )

    scenario = ANCHOR_SCENARIOS[0]
    arrays = generate(scenario)
    inputs = {}
    for role, suffix in (("fit", "train"), ("evaluate", "eval")):
        x = arrays[f"x_{suffix}"].astype(np.float32)
        inputs[role] = {
            "x_dtype": "float32",
            "x": x.tolist(),
            "y": arrays[f"y_{suffix}"].tolist(),
            "sample_ids": [f"{role}-{row}" for row in range(len(x))],
        }
    _, binding = prediction_recipes(
        scenario.method, scenario.components, scenario.features
    )
    result = sdk_predictions(
        scenario.id, inputs, binding["recipe"], record_refit_inputs=True
    )
    expected = {
        key: digest(encode_array(arrays[key].astype(np.float32)))
        for key in ("x_train", "y_train", "x_eval")
    }
    assert expected["y_train"] != digest(encode_array(arrays["y_train"]))
    assert result["effective_input_sha256"] == expected
    assert result["engine_receipt"]["engine"] == "legacy"
    assert result["outputs"][0]["sample_ids"] == inputs["evaluate"]["sample_ids"]
