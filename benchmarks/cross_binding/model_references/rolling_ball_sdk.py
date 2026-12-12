# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare rolling-ball routes inside strict nirs4all.run callbacks."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from benchmarks.cross_binding.model_references.common import compare, py_version
from benchmarks.cross_binding.model_references.rolling_ball import baseline_rolling_ball
from benchmarks.cross_binding.pipeline_qualification import run_sdk_strict
from benchmarks.cross_binding.published_references.baselines import pybaselines_baseline
from benchmarks.cross_binding.published_references.scenarios import scenario_data


class RollingBallCapture(TransformerMixin, BaseEstimator):
    """Run one reconstructible transformer and capture its input and result."""

    def __init__(
        self, route="native", directory="", half_window=5, smooth_half_window=3
    ):
        self.route = route
        self.directory = directory
        self.half_window = half_window
        self.smooth_half_window = smooth_half_window

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=np.float64)
        params = {
            "half_window": self.half_window,
            "smooth_half_window": self.smooth_half_window,
        }
        if self.route == "baseline":
            output, versions = baseline_rolling_ball(values, **params)
        elif self.route == "pybaselines":
            output = pybaselines_baseline("rolling_ball", values, **params)
            versions = {"pybaselines": py_version("pybaselines")}
        else:
            from n4m import roles, version

            if self.route == "native_extrapolate":
                params["edge_mode"] = "linear_extrapolate"
            else:
                params["profile"] = "liland_2010"
            output = roles.RollingBall(**params).fit_transform(values)
            versions = {"n4m": version()}
        key = hashlib.sha256(values.tobytes()).hexdigest()
        with tempfile.NamedTemporaryFile(
            dir=self.directory, suffix=".npz", delete=False
        ) as file:
            np.savez(file, key=key, output=output, versions=json.dumps(versions))
        return output


def _snapshots(directory: Path):
    records = {}
    versions = {}
    for path in directory.glob("*.npz"):
        with np.load(path) as capture:
            key = capture["key"].item()
            output = capture["output"]
            if key in records:
                np.testing.assert_array_equal(records[key], output)
            records[key] = output
            versions.update(json.loads(capture["versions"].item()))
    if not records:
        raise ValueError(f"No transform callbacks captured in {directory}")
    return records, versions


def run(scenario, half_window, smooth_half_window):
    from nirs4all.data import SpectroDataset

    fit, query = scenario_data(scenario)
    operators = {}
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for route in ("native", "baseline", "native_extrapolate", "pybaselines"):
            directory = root / route
            directory.mkdir()
            dataset = SpectroDataset(f"rolling-ball-{route}")
            for partition, values in (("train", fit), ("test", query)):
                dataset.add_samples(values, indexes={"partition": partition})
                dataset.add_targets(np.linspace(0.01, 1.2, len(values)))
            pipeline = [
                RollingBallCapture(
                    route, str(directory), half_window, smooth_half_window
                ),
                KFold(n_splits=3),
                {"model": Ridge(alpha=1.0)},
            ]
            _, receipt = run_sdk_strict(
                pipeline,
                dataset,
                workspace_path=str(root / f"work-{route}"),
                save_artifacts=False,
                save_charts=False,
                refit=False,
                verbose=0,
            )
            values, versions = _snapshots(directory)
            operators[route] = (values, versions, receipt)
    comparisons = []
    for native, reference in (
        ("native", "baseline"),
        ("native_extrapolate", "pybaselines"),
    ):
        native_values, native_versions, native_receipt = operators[native]
        reference_values, reference_versions, reference_receipt = operators[reference]
        if native_values.keys() != reference_values.keys():
            raise ValueError(f"Different callback input matrices for {reference}")
        for key, expected in sorted(reference_values.items()):
            actual = native_values[key]
            result = compare(expected, actual)
            if not np.isfinite(result["max_rel_diff"]):
                result["max_rel_diff"] = None
            comparisons.append(
                {
                    "reference": reference,
                    "input_sha256": key,
                    "shape": list(expected.shape),
                    "native_versions": native_versions,
                    "reference_versions": reference_versions,
                    "native_receipt": native_receipt,
                    "reference_receipt": reference_receipt,
                    **result,
                }
            )
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenario", default="pls-normal-tall-v1")
    parser.add_argument("--half-window", type=int, default=5)
    parser.add_argument("--smooth-half-window", type=int, default=3)
    args = parser.parse_args()
    comparisons = run(args.scenario, args.half_window, args.smooth_half_window)
    args.out.write_text(
        json.dumps(
            {
                "mode": "in-n4a",
                "scenario": args.scenario,
                "half_window": args.half_window,
                "smooth_half_window": args.smooth_half_window,
                "comparisons": comparisons,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    return int(
        any(
            not row["within_budget"]
            for row in comparisons
            if row["reference"] == "baseline"
        )
    )


if __name__ == "__main__":
    # Keep the callback class importable by the DAG-ML worker.
    from benchmarks.cross_binding.model_references.rolling_ball_sdk import (
        main as run_main,
    )

    raise SystemExit(run_main())
