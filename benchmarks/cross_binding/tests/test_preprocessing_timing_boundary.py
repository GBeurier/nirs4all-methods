# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Check the direct preprocessing phase boundary and the SDK recipe envelope."""

import numpy as np
import pytest
from sklearn.preprocessing import FunctionTransformer

pytest.importorskip("n4m")
pytest.importorskip("nirs4all")

from benchmarks.cross_binding import remeasure_preprocessing_timings as timing


def test_repeated_fitted_calls_construct_and_capture_outside_clock(monkeypatch):
    events = []
    ticks = iter((0, 1000, 2000, 5000))

    def estimator():
        events.append("construct")
        return object()

    def calculate(model):
        events.append("fit-transform")
        return model

    def capture(values):
        events.append("capture")
        return values

    def clock():
        events.append("clock")
        return next(ticks)

    monkeypatch.setattr(timing, "perf_counter_ns", clock)
    _, elapsed = timing.reference_trials(estimator, calculate, capture, repeats=2)
    assert events == [
        "construct",
        "clock",
        "fit-transform",
        "clock",
        "construct",
        "clock",
        "fit-transform",
        "clock",
        "capture",
    ]
    assert elapsed == 0.002


def test_stateless_reference_receives_only_held_out_spectra(monkeypatch):
    def transform(values):
        return values + 1

    def forbidden(*args, **kwargs):
        pytest.fail("The stateless CLI reference clock must only execute the callable")

    monkeypatch.setattr(FunctionTransformer, "fit", forbidden)
    monkeypatch.setattr(FunctionTransformer, "transform", forbidden)
    monkeypatch.setattr(
        timing,
        "transform_estimator",
        lambda operator, params: FunctionTransformer(transform),
    )
    inputs = {
        "fit": {"x": [[9, 8]], "axis": [10, 11], "x_dtype": "float32"},
        "evaluate": {
            "x": [[1, 2]],
            "axis": [10, 11],
            "axis_unit": "nm",
            "x_dtype": "float32",
            "sample_ids": ["held-out"],
        },
    }
    recipe = {"pipeline": [{"operator": "call", "params": {}}, {}]}
    stateless, factory, calculate, capture = timing.prepared_spectral(inputs, recipe)
    assert stateless
    output = capture(calculate(factory()))
    np.testing.assert_array_equal(output["values"], [[2, 3]])
    assert output["sample_ids"] == ["held-out"]


def test_sdk_envelope_preserves_following_pipeline_steps():
    binding = {
        "language": "Python",
        "engine": "legacy",
        "pipeline": [
            {"operator": "n4m.roles.BEADS", "params": {"max_iter": 29}},
            {"operator": "ridge"},
        ],
    }
    reference = {
        **binding,
        "pipeline": [{"operator": "beads", "params": {}}],
    }
    assert timing.sdk_envelope(binding) != timing.sdk_envelope(reference)
    reference["pipeline"].append({"operator": "ridge"})
    assert timing.sdk_envelope(binding) == timing.sdk_envelope(reference)
