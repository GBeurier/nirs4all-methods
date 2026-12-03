# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare training-only sample augmentation in paired Python SDK recipes."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nirs4all
import numpy as np
from n4m import roles
from n4m._ffi import library_path
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from sklearn.base import BaseEstimator, TransformerMixin

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    recipe_alternatives,
)
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
from benchmarks.cross_binding.run_transform_qualification import (
    UNIT,
    compare,
    runtime_versions,
    sdk_run_runtime,
    spectra,
)

CAPTURE = "qualification_capture_augmented_calibration"

# The NumPy recipe uses the same explicit PCG64 seed and full-batch draw shape.
PROFILES = {
    "augmentation.noise.gaussian_noise": ("GaussianNoise", {"sigma": 0.19}),
    "augmentation.noise.hetero_noise": (
        "HeteroNoise",
        {"noise_base": 0.13, "noise_signal_dep": 0.07},
    ),
    "augmentation.noise.multiplicative_noise": (
        "MultiplicativeNoise",
        {"sigma_gain": 0.1},
    ),
    "augmentation.drift.path_length": (
        "PathLength",
        {"path_length_std": 0.5, "min_path_length": 0.9},
    ),
    "augmentation.drift.linear_drift": (
        "LinearDrift",
        {"offset_min": -0.2, "offset_max": 0.5, "slope_min": -0.13, "slope_max": 0.02},
    ),
    "augmentation.drift.poly_drift": (
        "PolyDrift",
        {"coeff_min": [-0.3, -0.7, 0.1, -0.2], "coeff_max": [0.2, -0.1, 0.5, 0.3]},
    ),
}


class AugmentationReference(TransformerMixin, BaseEstimator):
    """Match the named augmentation equation with NumPy's random generator."""

    def __init__(self, symbol, parameters):
        self.symbol = symbol
        self.parameters = parameters

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        rows, cols = X.shape
        params = dict(self.parameters)
        rng = np.random.Generator(np.random.PCG64(params.pop("seed")))
        if self.symbol == "GaussianNoise":
            return X + params["sigma"] * X.std(
                axis=1, keepdims=True
            ) * rng.standard_normal(X.shape)
        if self.symbol == "HeteroNoise":
            sigma = params["noise_base"] + params["noise_signal_dep"] * np.abs(X)
            return X + sigma * rng.standard_normal(X.shape)
        if self.symbol == "MultiplicativeNoise":
            return X * (1 + params["sigma_gain"] * rng.standard_normal((rows, 1)))
        if self.symbol == "PathLength":
            path_length = rng.normal(1, params["path_length_std"], (rows, 1))
            return X * np.maximum(params["min_path_length"], path_length)
        if self.symbol == "LinearDrift":
            offset = rng.uniform(params["offset_min"], params["offset_max"], (rows, 1))
            slope = rng.uniform(params["slope_min"], params["slope_max"], (rows, 1))
            return X + offset + slope * (np.arange(cols) - (cols - 1) / 2)
        if self.symbol == "PolyDrift":
            low, high = np.asarray(params["coeff_min"]), np.asarray(params["coeff_max"])
            coefficients = rng.uniform(low[:, None], high[:, None], (len(low), rows))
            return X + np.polynomial.polynomial.polyval(
                np.linspace(-1, 1, cols), coefficients
            )
        raise ValueError(f"Unknown independent augmentation equation {self.symbol!r}")


@register_controller
class CaptureAugmentedCalibration(OperatorController):
    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        train = {"partition": "train"}
        test = {"partition": "test"}
        # The SDK persists row and origin IDs together in its dataset index.
        indexer = dataset._indexer
        rows = indexer.x_indices(train)
        origins = indexer.y_indices(train)
        generated = rows != origins
        origin_labels = dataset.metadata(train, columns=["sample_id"])[
            "sample_id"
        ].to_list()
        if dataset.header_unit(0) != UNIT:
            raise ValueError(f"Expected augmented spectra in {UNIT}")
        output = spectra(
            [f"sample:{row}" for row in rows[generated]],
            dataset.wavelengths_cm1(),
            dataset.x(train)[generated],
            "SDK SpectroDataset.wavelengths_cm1()",
        )
        output.update(
            partition="generated_calibration",
            origin_ids=[
                label
                for label, keep in zip(origin_labels, generated, strict=True)
                if keep
            ],
            origin_sample_indices=origins[generated].tolist(),
            y=dataset.y(train)[generated].reshape(-1).tolist(),
        )
        type(self).captured = (
            output,
            dataset.x(train, include_augmented=False),
            dataset.x(test),
            dataset.metadata(test, columns=["sample_id"])["sample_id"].to_list(),
            dataset.y(test).reshape(-1),
        )
        return context, None


def sdk_augmentation(
    scenario: str, inputs: dict, recipe: dict
) -> tuple[dict, dict, float]:
    data = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        data.add_samples(
            np.asarray(block["x"], dtype=np.float32),
            indexes={"partition": partition},
            headers=[str(v) for v in block["axis"]],
            header_unit=block["axis_unit"],
        )
        data.add_targets(np.asarray(block["y"], dtype=float))
        data.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])
    control, transform, observer = recipe["pipeline"]
    namespace, _, symbol = transform["operator"].rpartition(".")
    if namespace == "n4m.roles":
        allowed = {name for name, _ in PROFILES.values()}
        if symbol not in allowed:
            raise ValueError(f"Unknown native augmentation {symbol!r}")
        estimator = getattr(roles, symbol)(**transform["params"])
    elif namespace == "numpy_reference":
        estimator = AugmentationReference(symbol, transform["params"])
    else:
        raise ValueError(f"Unknown augmentation namespace {namespace!r}")
    CaptureAugmentedCalibration.captured = None
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        start = perf_counter()
        nirs4all.run(
            [
                {
                    control["operator"]: {
                        "transformers": [estimator],
                        **control["params"],
                    }
                },
                {observer["operator"]: True},
            ],
            data,
            engine=recipe["engine"],
            workspace_path=work,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed = (perf_counter() - start) * 1000
    receipts = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    if (
        len(receipts) != 1
        or receipts[0]["engine"] != "legacy"
        or CaptureAugmentedCalibration.captured is None
    ):
        raise ValueError("The explicit legacy SDK route did not capture augmented rows")
    output, base, test, test_ids, test_y = CaptureAugmentedCalibration.captured
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    if (
        Counter(output["origin_ids"]) != Counter(fit["sample_ids"])
        or output["axis"] != fit["axis"]
        or output["axis_unit"] != fit["axis_unit"]
        or not np.array_equal(base, fit["x"])
        or not np.array_equal(test, evaluate["x"])
        or test_ids != evaluate["sample_ids"]
        or not np.array_equal(test_y, evaluate["y"])
    ):
        raise ValueError(
            f"{scenario}: augmentation changed base rows, held-out rows or calibration origins"
        )
    fit_targets = dict(zip(fit["sample_ids"], fit["y"], strict=True))
    for origin, target in zip(output["origin_ids"], output["y"], strict=True):
        if target != fit_targets[origin]:
            raise ValueError(
                f"{scenario}: augmented target does not belong to origin {origin}"
            )
    return output, receipts[0], elapsed


def compare_augmentation(left: dict, right: dict, label: str, tolerance: float) -> dict:
    for key in ("partition", "origin_ids", "origin_sample_indices", "y"):
        if left[key] != right[key]:
            raise ValueError(f"{label}: generated output {key} differs")
    return compare(left, right, label, tolerance)


def collect_profiles(output: Path, core_sdk: Path, node: str) -> None:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    output.mkdir(parents=True, exist_ok=False)
    for method, (symbol, params) in PROFILES.items():
        template = {
            "language": "Python",
            "engine": "legacy",
            "compute_dtype": "float64",
            "pipeline": [
                {
                    "id": "sample-control",
                    "operator": "sample_augmentation",
                    "params": {
                        "count": 1,
                        "selection": "all",
                        "variation_scope": "batch",
                    },
                },
                {"id": "augmenter"},
                {"id": "observer", "operator": CAPTURE},
            ],
        }
        cases = []
        for seed, scenario in zip((107, 619, 719), SCENARIOS[:3], strict=True):
            design = generate(scenario)
            case = f"{scenario.id}-augmentation-seed{seed}"
            inputs = {
                role: {
                    "sample_ids": [
                        f"{case}-{role}-{i + 1}"
                        for i in range(len(design[f"x_{suffix}"]))
                    ],
                    "x": design[f"x_{suffix}"].astype(np.float32).tolist(),
                    "y": design[f"y_{suffix}"][:, 0].astype(np.float32).tolist(),
                    "x_dtype": "float32",
                    "axis": np.linspace(4100.0, 6200.0, scenario.features).tolist(),
                    "axis_unit": UNIT,
                }
                for role, suffix in (("fit", "train"), ("evaluate", "eval"))
            }
            runs = []
            for planned in recipe_alternatives(
                template,
                "augmenter",
                [
                    {
                        "id": f"python-{role}",
                        "role": role,
                        "implementation": {
                            "operator": f"{namespace}.{symbol}",
                            "params": {**params, "seed": seed},
                        },
                    }
                    for role, namespace in (
                        ("reference", "numpy_reference"),
                        ("binding", "n4m.roles"),
                    )
                ],
            ):
                result, receipt, elapsed = sdk_augmentation(
                    case, inputs, planned["recipe"]
                )
                runtime = {**sdk, **(native if planned["role"] == "binding" else {})}
                runs.append(
                    {
                        **planned,
                        "mode": "in-n4a",
                        "outputs": [result],
                        "runtime": {
                            **sdk_run_runtime(runtime, receipt, elapsed),
                            "seed": seed,
                        },
                    }
                )
            reference, binding = (run["outputs"][0] for run in runs)
            check = compare_augmentation(
                binding, reference, "Methods and independent NumPy PCG64 equation", 5e-7
            )
            cases.append(
                {"id": case, "inputs": inputs, "runs": runs, "comparisons": [check]}
            )
        collect(
            {"method_id": method, "cases": cases},
            "augmenter",
            output / method,
            core_sdk,
            node,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            evidence = read_archive(archive, args.core_sdk, args.node)
            run = evidence["run"]
            fresh, _, _ = sdk_augmentation(
                run["scenario"], evidence["dataset"], evidence["recipe"]
            )
            (saved,) = evidence["result"]["outputs"]
            check = compare_augmentation(
                fresh, saved, "Python SDK augmentation replay", 0
            )
            report.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": evidence["sha256"],
                    **check,
                }
            )
        print(json.dumps(report, indent=2))
    else:
        collect_profiles(args.out, args.core_sdk, args.node)


if __name__ == "__main__":
    main()
