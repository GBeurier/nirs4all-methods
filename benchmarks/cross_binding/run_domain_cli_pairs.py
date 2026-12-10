# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure standalone domain transforms on the same fixtures as fresh SDK results."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.run_domain_transform_qualification import (
    AXIS_CONVERSION,
    ENCODING,
    EXTERNAL,
    PAIRED,
    aligned_values,
    domain_estimator,
)
from benchmarks.cross_binding.run_transform_qualification import compare
from benchmarks.cross_binding.spectral_replay_evidence import positional_output


def unpack(path: Path) -> tuple[dict, dict, dict, str]:
    with ZipFile(path) as archive:
        dataset = archive.read("dataset.json")
        [output] = json.loads(archive.read("result.json"))["outputs"]
        return (
            json.loads(dataset),
            json.loads(archive.read("recipe.json")),
            output,
            hashlib.sha256(dataset).hexdigest(),
        )


def direct(inputs: dict, recipe: dict, *, native_probe=None) -> tuple[dict, float]:
    step = recipe["pipeline"][0]
    profile = step["controller"]
    fit, evaluate = (inputs[part] for part in ("fit", "evaluate"))
    train, query = (
        np.asarray(part["x"], dtype=np.float32).astype(np.float64)
        for part in (fit, evaluate)
    )
    started = perf_counter()
    estimator = domain_estimator(step, profile, native_probe=native_probe)
    axis, unit = evaluate["axis"], evaluate["axis_unit"]
    actual_axis = None
    if profile == AXIS_CONVERSION:
        estimator.fit(train, axis=np.asarray(fit["axis"]))
        values = estimator.transform(query)
        actual_axis = np.asarray(estimator.fit_result_["axis"]).ravel()
        axis, unit = (
            [float(f"{value:.12g}") for value in actual_axis],
            step["params"]["target_unit"],
        )
    elif profile == ENCODING:
        try:
            estimator.fit(train)
            values = estimator.transform(query)
            if (
                step["operator"] in {"n4m.decomposition.LVSE", "n4m.roles.LVSE"}
                or type(estimator).__name__ == "LocalVarianceReference"
                or step.get("encoding_kind") == 0
            ):
                cal = estimator.transform(train)
                peak = cal[np.argmax(np.abs(cal), axis=0), np.arange(cal.shape[1])]
                values *= np.copysign(1, peak)
        finally:
            if hasattr(estimator, "close"):
                estimator.close()
    elif profile == PAIRED:
        target = aligned_values(fit["sample_ids"], inputs["target_domain"], "x")
        values = estimator.fit(train, X_target=target).transform(query)
    elif profile == EXTERNAL:
        d_fit = aligned_values(fit["sample_ids"], inputs["calibration_d"], "values")
        d_all = aligned_values(
            fit["sample_ids"] + evaluate["sample_ids"], inputs["all_d"], "values"
        )
        d_eval = d_all[len(train) :]
        if not np.array_equal(d_all[: len(train)], d_fit):
            raise ValueError("Calibration rows changed their measured d")
        values = estimator.fit(train, d_fit).transform_with_d(query, d_eval)
    else:
        raise ValueError(f"Unknown domain transform profile {profile}")
    elapsed = (perf_counter() - started) * 1000
    values = np.asarray(values, dtype=np.float32)
    if profile == ENCODING:
        return positional_output(
            "component_scores", evaluate["sample_ids"], values
        ), elapsed
    output = {
        "name": "spectra",
        "sample_ids": evaluate["sample_ids"],
        "axis": axis,
        "axis_unit": unit,
        "shape": list(values.shape),
        "values": values.tolist(),
        "dtype": "float32",
    }
    if actual_axis is not None:
        output["raw_fitted_axis"] = actual_axis.tolist()
    return output, elapsed


def routes(source):
    for path in sorted(source.glob("*/comparison-index.json")):
        index = json.loads(path.read_bytes())
        for record in index["cases"]:
            yield index["method_id"], record


def checks(measurements: dict, tolerance: float) -> list:
    edges = []
    for left, right in (
        ("cli-methods", "cli-reference"),
        ("sdk-methods", "sdk-reference"),
        ("cli-methods", "sdk-methods"),
        ("cli-reference", "sdk-reference"),
    ):
        a, b = [measurements[arm][0] for arm in (left, right)]
        edge = compare(
            a, b, "calibration and held-out projection", tolerance, record_failure=True
        )
        edges.append({**edge, "left": left, "right": right, "tolerance": tolerance})
        if "raw_fitted_axis" in a:
            x, y = (np.asarray(result["raw_fitted_axis"]) for result in (a, b))
            delta = float(np.max(np.abs(x - y)))
            status = "pass" if np.allclose(x, y, rtol=2e-15, atol=0) else "fail"
            edges.append(
                {
                    "left": left,
                    "right": right,
                    "field": "raw fitted coordinates",
                    "max_abs_error": delta,
                    "rtol": 2e-15,
                    "status": status,
                }
            )
    return edges


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cli", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    planned = list(routes(args.source))
    if args.cli:
        results = []
        for method, case in planned:
            record = {}
            for run in case["runs"]:
                data, recipe, _, checksum = unpack(
                    args.source / method / run["archive"]
                )
                arm = "methods" if run["role"] == "binding" else "reference"
                record[f"cli-{arm}"] = (*direct(data, recipe), checksum)
            results.append(record)
        write_json(args.out, results)
        return 0
    args.out.mkdir(parents=True)
    cli_path = args.out / "cli.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            __spec__.name,
            "--source",
            str(args.source),
            "--out",
            str(cli_path),
            "--cli",
        ],
        check=True,
    )
    rows = []
    for (method, case), cli in zip(
        planned, json.loads(cli_path.read_bytes()), strict=True
    ):
        measurements = dict(cli)
        for run in case["runs"]:
            _, _, output, checksum = unpack(args.source / method / run["archive"])
            arm = "methods" if run["role"] == "binding" else "reference"
            measurements[f"sdk-{arm}"] = (
                output,
                run["runtime"]["elapsed_ms"],
                checksum,
            )
        [digest] = {rec[-1] for rec in measurements.values()}
        edges = checks(measurements, 5e-7)
        status = "pass" if all(edge["status"] == "pass" for edge in edges) else "fail"
        rows.append(
            {
                "method": method,
                "scenario": case["id"],
                "operation": "spectra",
                "status": status,
                "fixture_sha256": digest,
                "comparisons": edges,
                "elapsed_ms": {arm: result[1] for arm, result in measurements.items()},
                "timing_scope": "CLI calibration and evaluation. SDK pipeline dispatch, fit and projection",
            }
        )
        print(method, case["id"], status, flush=True)
    counts = dict(Counter(row["status"] for row in rows))
    write_json(args.out / "summary.json", {"counts": counts, "observations": rows})
    return int(set(counts) != {"pass"})


if __name__ == "__main__":
    raise SystemExit(main())
