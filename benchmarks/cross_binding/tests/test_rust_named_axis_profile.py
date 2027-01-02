"""The Core Rust route of the strict archived named-axis profile: shared verifier, collector and stager."""


import numpy as np
import pytest

from benchmarks.cross_binding.spectral_replay_evidence import (
    NAMED_AXIS_PROFILE,
    RUST_NAMED_AXIS_API,
    RUST_NAMED_AXIS_FIT_INPUT,
    WASM_TERMINAL,
    digest,
    named_axis_inputs,
    published_axis,
    verify_named_axis_run,
)

METHOD = "preprocessing.resampling.axis_unit_conversion"
RAW = [1242.2360248447205, 1449.2753623188405, 1694.915254237288]
PARAMS = {"source_unit": "cm-1", "target_unit": "nm", "spectral_density": False}
STEP = {"operator": "n4m.roles.AxisUnitConversion", "id": "transform", "params": PARAMS}


def partition(ids, rows):
    return {"sample_ids": ids, "x": rows, "x_dtype": "float32", "axis": [4100.0, 4800.0, 5900.0], "axis_unit": "cm-1"}


def dataset():
    return {"fit": partition(["f1", "f2"], [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]),
            "evaluate": partition(["e1", "e2"], [[0.75, 0.5, 0.25], [8.0, 4.0, 2.0]])}


def output():
    return {"name": "spectra", "sample_ids": ["e1", "e2"], "axis": published_axis(RAW), "raw_fitted_axis": RAW,
            "axis_unit": "nm", "dtype": "float32", "shape": [2, 3], "values": [[0.5, 0.25, 0.125], [1.0, 2.0, 4.0]]}


def native():
    return {"recipe": {"language": "Python", "pipeline": [STEP, {"id": "observer",
                                                                 "operator": "qualification_capture_spectra"}]},
            "dataset": dataset(), "result": {"outputs": [output()]}}


def rust_record():
    inputs = named_axis_inputs(dataset(), output())
    return {
        "recipe": {"language": "Rust", "engine": "nirs4all-core-role-pipeline", "compute_dtype": "float64",
                   "input_profile": NAMED_AXIS_PROFILE, "fit_inputs": {"axis": RUST_NAMED_AXIS_FIT_INPUT},
                   "pipeline": [{"id": "transform", "operator": f"n4m:{METHOD}", "params": PARAMS},
                                {"id": "terminal", "operator": WASM_TERMINAL["class"],
                                 "params": WASM_TERMINAL["params"]}]},
        "run": {"runtime": {"execution_api": RUST_NAMED_AXIS_API, "calibration_target": "row_ordinal",
                            "effective_input_raw_f64le_sha256": {k: digest(v) for k, v in inputs.items()},
                            "axis_steps": [{"step": 0, "method_id": METHOD, "basis": "owner_fit_result",
                                            "fit_axis_verified": True}]}},
        "result": {"outputs": [{**output(), "axis": list(RAW), "dtype": "float64"}]},
    }


COMPARISON = {"axis_basis": "raw_fitted_axis"}


def refused(record, check, comparison=COMPARISON):
    with pytest.raises(ValueError, match=check):
        verify_named_axis_run(METHOD, native(), record, comparison, WASM_TERMINAL)


def test_the_shared_verifier_reads_the_rust_receipt_form():
    verify_named_axis_run(METHOD, native(), rust_record(), COMPARISON, WASM_TERMINAL)
    for change in ({"input_profile": None}, {"inputProfile": NAMED_AXIS_PROFILE, "input_profile": None},
                   {"pipeline": [{"id": "transform", "operator": f"n4m:{METHOD}",
                                  "params": {**PARAMS, "spectral_density": True}}]}):
        record = rust_record()
        record["recipe"].update(change)
        refused(record, "the named-axis recipe")
    record = rust_record()
    record["run"]["runtime"]["effective_input_raw_f64le_sha256"] = {"axis": "0" * 64}
    refused(record, "the archived binary64 inputs and axis")
    for step in ({"basis": "owner_fit_result", "fit_axis_verified": False},
                 {"basis": "owner_fit_result", "fitAxisVerified": True},  # the WASM key is not the Rust one
                 {"basis": "owner_axis", "fit_axis_verified": True}):  # the R basis is not a Core basis
        record = rust_record()
        record["run"]["runtime"]["axis_steps"] = [step]
        refused(record, "owner-verified axis steps")
    shifted = rust_record()
    shifted["result"]["outputs"][0]["axis"] = [*RAW[:2], float(np.nextafter(RAW[2], np.inf))]
    refused(shifted, "the owner-stated output axis and unit")
    relabelled = rust_record()
    relabelled["result"]["outputs"][0]["axis_unit"] = "cm-1"
    refused(relabelled, "the owner-stated output axis and unit")
    refused(rust_record(), "the recorded axis basis", {"axis_basis": "archived_axis"})
