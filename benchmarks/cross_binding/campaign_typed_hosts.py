# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Typed direct-host requests for archived spectral and affine stack fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from benchmarks.cross_binding.run_matched_direct_spectral_hosts import host_output
from benchmarks.cross_binding.run_reference_transform_fixtures import matrix

AFFINE_STACK = "aom_pop.linear_stack_compress"
AXIS_TRANSFORMS = {
    "preprocessing.signal_conversion.splice_correction",
    "preprocessing.resampling.resampler",
}
TYPED_METHODS = AXIS_TRANSFORMS | {AFFINE_STACK}


def operands(method: str, data: dict, params: dict) -> tuple[dict, dict, dict]:
    """Recover the exact operator inputs and the held-out prediction or transform rows."""
    fit, query = data["fit"], data["evaluate"]
    parameters = dict(params)
    if method == AFFINE_STACK:
        base = np.asarray(parameters.pop("base_coefficients"), dtype=np.float64)
        parameters["meta_weights"] = (
            np.asarray(parameters["meta_weights"], dtype=np.float64).ravel().tolist()
        )
        parameters["meta_intercept"] = (
            np.asarray(parameters["meta_intercept"]).ravel().tolist()
        )
        # The archived portable prediction runner reads float32 fixture X.
        evaluation = np.asarray(query["x"], dtype=np.float32).astype(np.float64)
        return (
            {"X": base, "X_eval": evaluation},
            parameters,
            {
                "operation": "affine_stack_prediction",
                "source_training_samples": len(fit["x"]),
            },
        )
    if method not in AXIS_TRANSFORMS:
        raise ValueError(f"No typed archived transport for {method}")
    axis = np.asarray(fit["axis"], dtype=np.float64)
    if not np.array_equal(axis, np.asarray(query["axis"], dtype=np.float64)):
        raise ValueError("Archived calibration and evaluation axes differ")
    if (
        parameters["axis_unit"] != fit["axis_unit"]
        or fit["axis_unit"] != query["axis_unit"]
    ):
        raise ValueError(
            "Archived calibration and evaluation axis units differ from the parameters"
        )
    return (
        {"X": matrix(fit), "X_eval": matrix(query), "axis": axis},
        parameters,
        {
            "operation": "transform",
            "observe_axis": method == "preprocessing.resampling.resampler",
        },
    )


def output(
    method: str, entry: dict | None, path: Path, data: dict, identity: dict
) -> dict | str:
    """Read the typed host output, retaining the archived evaluation sample identity."""
    result = host_output(entry, path)
    if isinstance(result, str):
        return result
    query = data["evaluate"]
    if len(result) != len(query["sample_ids"]):
        raise ValueError("The typed host output has a different number of rows")
    observed = {
        "values": result.tolist(),
        "dtype": result.dtype.name,
        "sample_ids": query["sample_ids"],
    }
    if "name" in identity:
        observed["name"] = identity["name"]
    if method == "preprocessing.resampling.resampler":
        axis = np.fromfile(str(path) + ".axis", dtype="<f8")
        unit = entry.get("axis_unit")
        if isinstance(unit, list) and len(unit) == 1:
            unit = unit[0]
    elif method in AXIS_TRANSFORMS:
        axis, unit = np.asarray(query["axis"]), query["axis_unit"]
    else:
        return observed
    if axis.size != result.shape[1] or not isinstance(unit, str):
        raise ValueError("The typed host output has an incompatible spectral axis")
    return {**observed, "axis": axis.tolist(), "axis_unit": unit}
