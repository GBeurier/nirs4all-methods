# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify selected native spectral witnesses on the same binary64 inputs in Core WASM SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.cross_binding.run_archived_wasm_transforms import execute
from benchmarks.cross_binding.spectral_estimator_probe import (
    find_probe,
    probe_transform,
)
from benchmarks.cross_binding.spectral_live_evidence import canonical_scores
from benchmarks.cross_binding.spectral_replay_evidence import WASM_TERMINAL

PROFILE = "native-binary64-spectra-v1"
POSITIONAL_PROFILE = "native-binary64-positional-v1"
NAMED_AXIS_PROFILE = "native-binary64-named-axis-v1"
PREFIX = "preprocessing."
REPORT = "native-sdk-spectral-v1.json"


def retained(cell: dict) -> bool:
    """Select additional properties missing from the archived SDK fixture coverage."""
    parts = cell["scenario"]["id"].split("/")
    _, method, distribution, variant = parts[:4]
    params = cell["scenario"]["parameters"]
    if method == PREFIX + "baselines.beads":
        return distribution in {"laplace", "uniform"}
    if method == PREFIX + "scaling.row_l2_normalize":
        return variant == "heldout-with-zero"
    if method == PREFIX + "resampling.axis_unit_conversion":
        return "um" in (params["source_unit"], params["target_unit"])
    if method == PREFIX + "resampling.resampler":
        return params["method"] in {"nearest", "cubic"}
    if method == PREFIX + "baselines.detrend":
        return params.get("polyorder") == 2
    if method == PREFIX + "derivatives.derivate":
        return (
            params["order"] == 4 or params["order"] == 2 and distribution == "gaussian"
        )
    if method == PREFIX + "feature_selection.flexible_svd":
        return params["n_components"] == 0.85
    if method == PREFIX + "resampling.crop":
        return (
            params["end"] < 0
            or params["end"] > cell["scenario"]["inputs"]["X"]["shape"][1]
        )
    return False


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary64(values: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(values, dtype="<f8").tobytes()
    ).hexdigest()


def compared(left: np.ndarray, right: np.ndarray, tolerance: dict) -> dict:
    same_shape = left.shape == right.shape
    return {
        "status": "pass"
        if same_shape and np.allclose(left, right, **tolerance)
        else "divergence",
        "max_abs_error": float(np.max(np.abs(left - right))) if same_shape else None,
        "left_shape": list(left.shape),
        "right_shape": list(right.shape),
        **tolerance,
    }


def measure(
    cell: dict, archive: Path, probe: Path, library_sha: str, args, work: Path
) -> dict:
    scenario = cell["scenario"]
    case = scenario["id"]
    method = cell["method"]
    params = scenario["parameters"]
    refs = cell["scenario"]["inputs"]
    fit = read_output(archive, refs["X"])
    evaluate = read_output(archive, refs.get("X_eval", refs["X"]))
    fit_axis = read_output(archive, refs["axis"]) if "axis" in refs else None
    axis = (
        fit_axis.tolist() if fit_axis is not None else list(range(1, fit.shape[1] + 1))
    )
    unit = params.get("source_unit", params.get("axis_unit", "index"))
    data = {
        label: {
            "sample_ids": [f"{label}-{row + 1}" for row in range(len(values))],
            "x": values.tolist(),
            "x_dtype": "float64",
            "axis": axis,
            "axis_unit": unit,
        }
        for label, values in (("fit", fit), ("evaluate", evaluate))
    }
    output_kind = {
        PREFIX + "derivatives.derivate": "positional_features",
        PREFIX + "feature_selection.flexible_svd": "component_scores",
        PREFIX + "resampling.crop": "positional_features",
    }.get(method)
    profile = (
        NAMED_AXIS_PROFILE
        if fit_axis is not None
        else POSITIONAL_PROFILE
        if output_kind
        else PROFILE
    )
    recipe = {
        "language": "JavaScript",
        "inputProfile": profile,
        "pipeline": [{"class": f"n4m:{method}", "params": params}, WASM_TERMINAL],
    }
    if output_kind:
        recipe["outputKind"] = output_kind

    archived_native, reference = (
        cell["operands"][source] for source in ("native_c_abi", "spectral_reference")
    )
    if archived_native["library_sha256"] != library_sha:
        raise ValueError(f"{case}: native library differs from the archived operand")
    edge = next(
        c
        for c in cell["comparisons"]
        if c.get("left") == "native_c_abi"
        and c.get("right") == "spectral_reference"
        and c.get("output") == "output"
    )
    tolerance = {key: edge[key] for key in ("rtol", "atol")}
    expected_inputs = {
        "x_train": binary64(fit),
        "x_eval": binary64(evaluate),
        "y_train": binary64(np.arange(len(fit))),
    }
    if fit_axis is not None:
        expected_inputs["axis"] = binary64(fit_axis)

    native_value, native_ms = probe_transform(
        probe,
        args.library,
        archived_native["library_revision"],
        archived_native["library_version"],
        method,
        params,
        fit,
        evaluate,
        None,
        fit_axis,
        fit_axis is not None,
    )
    native_axis = None
    if fit_axis is not None:
        native_value, native_axis = native_value
    aligned = canonical_scores if output_kind == "component_scores" else np.asarray
    native_result = aligned(native_value)
    oracle = read_output(archive, reference["output"])
    native_archive_result = read_output(archive, archived_native["output"])
    native_reference = compared(native_result, oracle, tolerance)
    if native_reference["status"] != edge["status"]:
        raise ValueError(f"{case}: native rerun changed the archived verdict")
    if not np.array_equal(native_result, native_archive_result):
        raise ValueError(f"{case}: native rerun differs from the archived result")
    native_archive_axis = None
    if native_axis is not None:
        native_archive_axis = read_output(archive, archived_native["axis"])
        if not np.array_equal(native_axis, native_archive_axis):
            raise ValueError(f"{case}: native rerun changed the archived output axis")

    receipt = {
        "id": case,
        "cli_scenario": scenario,
        "archive_native": archived_native,
        "independent_reference": reference,
        "sdk_recipe": recipe,
        "sdk_input_f64le_sha256": expected_inputs,
        "native_output": native_value.tolist(),
        "native_ms": native_ms,
        "native_matches_archive": True,
        "native_vs_reference": native_reference,
    }
    if native_axis is not None:
        receipt["native_axis"] = native_axis.tolist()

    run, error = execute(
        recipe, json.dumps(data, allow_nan=False).encode(), method, case, work, args
    )
    if not run:
        return {**receipt, "status": "sdk_refused", "reason": error}
    runtime = run["runtime"]
    if runtime["effective_input_raw_f64le_sha256"] != expected_inputs:
        raise ValueError(f"{case}: SDK changed estimator inputs")
    if runtime["methods_revision"] != archived_native["library_revision"]:
        raise ValueError(f"{case}: SDK and native Methods revisions differ")
    (output,) = run["outputs"]
    if output["sample_ids"] != data["evaluate"]["sample_ids"]:
        raise ValueError(f"{case}: SDK changed evaluation sample order or identities")
    sdk_result = aligned(np.asarray(output["values"]))
    sdk_native = compared(sdk_result, native_result, tolerance)
    sdk_reference = compared(sdk_result, oracle, tolerance)
    receipt.update(
        sdk_run=run,
        sdk_vs_native=sdk_native,
        sdk_vs_reference=sdk_reference,
        sdk_matches_native_exactly=bool(np.array_equal(sdk_result, native_result)),
        status=sdk_native["status"],
    )
    if output_kind == "component_scores":
        receipt["comparison_orientation"] = (
            "One sign per component, anchored on the largest absolute held-out score."
        )
    if native_axis is not None:
        axis_tolerance = {"rtol": 0.0, "atol": 1e-10}
        sdk_axis = np.asarray(output["axis"])
        target_unit = params.get("target_unit", unit)
        sdk_native_axis = compared(sdk_axis, native_archive_axis, axis_tolerance)
        sdk_reference_axis = compared(
            sdk_axis, read_output(archive, reference["axis"]), axis_tolerance
        )
        receipt.update(
            sdk_vs_native_axis=sdk_native_axis, sdk_vs_reference_axis=sdk_reference_axis
        )
        if output["axis_unit"] != target_unit or sdk_native_axis["status"] != "pass":
            receipt["status"] = "divergence"
    elif not output_kind and (output["axis"] != axis or output["axis_unit"] != unit):
        receipt["status"] = "divergence"
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--methods-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--method", action="append", default=[])
    args = parser.parse_args()
    args.library = args.library.resolve(strict=True)
    evidence = args.archive / "live-spectral-v1.json"
    archived = json.loads(evidence.read_bytes())
    probe = find_probe(args.library)
    library_sha = sha(args.library)
    if (
        library_sha != archived["native_library_sha256"]
        or sha(probe) != archived["native_probe_sha256"]
    ):
        raise ValueError("The native probe and library must match the archived build")
    selected = [
        cell
        for cell in archived["cells"]
        if retained(cell) and (not args.method or cell["method"] in args.method)
    ]
    if not selected:
        raise ValueError("No retained cases match the supplied methods")
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "nirs4all-methods.native-sdk-spectral.v1",
        "cli_report_sha256": sha(evidence),
        "native_probe_sha256": sha(probe),
        "native_library_sha256": library_sha,
        "cases": [],
    }
    with TemporaryDirectory(dir=args.out) as temp:
        for cell in selected:
            try:
                receipt = measure(
                    cell, args.archive, probe, library_sha, args, Path(temp)
                )
            except (KeyError, ValueError, RuntimeError) as error:
                receipt = {
                    "id": cell["scenario"]["id"],
                    "status": "error",
                    "reason": str(error),
                }
            print(
                receipt["id"], receipt["status"], receipt.get("reason", ""), flush=True
            )
            report["cases"].append(receipt)
    (args.out / REPORT).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(any(cell["status"] != "pass" for cell in report["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
