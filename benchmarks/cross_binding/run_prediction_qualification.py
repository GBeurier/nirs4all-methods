# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Fit paired regression recipes in the Python SDK and seal measured results with Core."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import n4m
import nirs4all
import numpy as np
from n4m import roles
from n4m._ffi import lib, library_path
from nirs4all.data import SpectroDataset
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

from benchmarks.cross_binding.pipeline_qualification import collect, recipe_alternatives
from benchmarks.cross_binding.qualification_scenarios import (
    SCENARIOS,
    Scenario,
    generate,
)
from benchmarks.cross_binding.qualify_predict import CATALOG_IDS, REFERENCE_TOLERANCE
from benchmarks.parity_timing._comparator import reference_parity

METHOD_IDS = {
    **CATALOG_IDS,
    "ridge": "models.regularized.ridge",
    "simple_pls": "models.pls.pls_fit_simple",
}
SDK_SCENARIOS = (
    *SCENARIOS,
    *(
        replace(case, method=method, id=f"{method}-{case.id.removeprefix('pls-')}")
        for method in ("ridge", "simple_pls")
        for case in SCENARIOS
        if case.method == "pls"
    ),
)


def prediction_recipes(method: str, components: int) -> list[dict]:
    template = {
        "language": "Python",
        "engine": "legacy",
        "compute_dtype": "float64",
        "pipeline": [
            {
                "id": "folds",
                "operator": "sklearn.model_selection.KFold",
                "params": {"n_splits": 2},
            },
            {"id": "learner"},
        ],
    }
    if method == "ridge":
        reference = {
            "operator": "sklearn.linear_model.Ridge",
            "params": {"alpha": 0.75, "solver": "svd"},
        }
        binding = {
            "operator": "n4m.roles.Ridge",
            "params": {"alpha": 0.75, "scale_x": False},
        }
    elif method in {"pls", "simple_pls"}:
        reference = {
            "operator": "sklearn.cross_decomposition.PLSRegression",
            "params": {"n_components": components, "scale": method == "simple_pls"},
        }
        binding = {
            "operator": "n4m.roles.PLSRegression",
            "params": {
                "n_components": components,
                "solver": "simpls",
                "center_x": True,
                "scale_x": False,
                "center_y": True,
                "scale_y": False,
            },
        }
        if method == "simple_pls":
            binding = {
                "operator": "n4m.roles.SimplePLS",
                "params": {"n_components": components},
            }
    else:
        reference = {
            "operator": "sklearn.pipeline.Pipeline",
            "params": {
                "pca": {"n_components": components, "svd_solver": "full"},
                "linear_regression": {"fit_intercept": True},
            },
        }
        binding = {
            "operator": "n4m.roles.PCR",
            "params": {
                "n_components": components,
                "center_x": True,
                "scale_x": False,
                "center_y": True,
                "scale_y": False,
            },
        }
    return recipe_alternatives(
        template,
        "learner",
        [
            {
                "id": "python-reference",
                "role": "reference",
                "implementation": reference,
            },
            {"id": "python-binding", "role": "binding", "implementation": binding},
        ],
    )


def sdk_model(step: dict):
    operator, parameters = step["operator"], step["params"]
    if operator == "sklearn.pipeline.Pipeline":
        return make_pipeline(
            PCA(**parameters["pca"]),
            LinearRegression(**parameters["linear_regression"]),
        )
    model = {
        "sklearn.cross_decomposition.PLSRegression": PLSRegression,
        "sklearn.linear_model.Ridge": Ridge,
        "n4m.roles.PLSRegression": roles.PLSRegression,
        "n4m.roles.PCR": roles.PCR,
        "n4m.roles.Ridge": roles.Ridge,
        "n4m.roles.SimplePLS": roles.SimplePLS,
    }[operator]
    return model(**parameters)


class Float64Regressor(RegressorMixin, BaseEstimator):
    """Run both estimators with binary64 arithmetic on the same SDK input."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(
            np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        )
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X, dtype=np.float64))


def sdk_predictions(case: str, inputs: dict, recipe: dict) -> dict:
    """Return only the full-calibration refit prediction, joined by recorded sample IDs."""
    data = SpectroDataset(case)
    sample_ids: list[str] = []
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        block = inputs[role]
        if block["x_dtype"] != "float32":
            raise ValueError(f"{case}: this SDK protocol requires float32 storage")
        values = np.asarray(block["x"], dtype=np.float32)
        data.add_samples(values, indexes={"partition": partition})
        data.add_targets(np.asarray(block["y"]))
        data.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])
        sample_ids.extend(block["sample_ids"])
        stored = data.x({"partition": partition})
        if stored.dtype != values.dtype or not np.array_equal(stored, values):
            raise ValueError(f"{case}: SDK changed the {role} input values or dtype")

    folds, learner = recipe["pipeline"]
    if recipe["compute_dtype"] != "float64":
        raise ValueError(
            f"{case}: this SDK protocol requires binary64 estimator arithmetic"
        )
    with TemporaryDirectory() as work, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = nirs4all.run(
            [KFold(**folds["params"]), {"model": Float64Regressor(sdk_model(learner))}],
            data,
            engine=recipe["engine"],
            workspace_path=work,
            save_artifacts=False,
            save_charts=False,
            refit=True,
            verbose=0,
        )
        records = result.predictions.filter_predictions(
            partition="test", fold_id="final"
        )
    engine_receipts = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    if (
        len(engine_receipts) != 1
        or engine_receipts[0]["engine"] != "legacy"
        or len(records) != 1
    ):
        raise ValueError(
            f"{case}: expected one full-calibration refit from the requested SDK route"
        )
    record = records[0]
    indices = record["sample_indices"]
    expected_ids = inputs["evaluate"]["sample_ids"]
    if (
        len(indices) != len(expected_ids)
        or len(set(indices)) != len(indices)
        or any(index < 0 or index >= len(sample_ids) for index in indices)
    ):
        raise ValueError(f"{case}: the SDK returned invalid evaluation indices")
    mapped_ids = [sample_ids[index] for index in indices]
    if set(mapped_ids) != set(expected_ids):
        raise ValueError(
            f"{case}: the SDK returned rows outside the evaluation partition"
        )
    row_by_id = {key: position for position, key in enumerate(mapped_ids)}
    values = np.asarray(record["y_pred"]).reshape(len(mapped_ids), -1)
    ordered = values[[row_by_id[key] for key in expected_ids]]
    expected = np.asarray(inputs["evaluate"]["y"])
    if ordered.shape != expected.shape or not np.isfinite(ordered).all():
        raise ValueError(f"{case}: unusable SDK prediction shape or values")
    residuals = ordered - expected
    return {
        "outputs": [
            {
                "name": "prediction",
                "sample_ids": expected_ids,
                "values": ordered.tolist(),
            }
        ],
        "metrics": {"heldout_rmse": float(np.sqrt(np.mean(np.square(residuals))))},
        "engine_receipt": engine_receipts[0],
    }


def evaluate_scenario(scenario: Scenario, runtime: dict) -> dict:
    arrays = generate(scenario)
    inputs = {
        role: {
            "x": arrays[f"x_{suffix}"].astype(np.float32).tolist(),
            "x_dtype": "float32",
            "y": arrays[f"y_{suffix}"].tolist(),
            "sample_ids": [
                f"{scenario.id}-{role}-{i + 1}"
                for i in range(len(arrays[f"x_{suffix}"]))
            ],
        }
        for role, suffix in (("fit", "train"), ("evaluate", "eval"))
    }
    runs = []
    for route in prediction_recipes(scenario.method, scenario.components):
        result = sdk_predictions(scenario.id, inputs, route["recipe"])
        receipt = result.pop("engine_receipt")
        runs.append(
            {
                **route,
                **result,
                "mode": "in-n4a",
                "runtime": {**runtime, "engine_receipt": receipt},
            }
        )
    reference, binding = (np.asarray(run["outputs"][0]["values"]) for run in runs)
    comparison = reference_parity(binding, reference, REFERENCE_TOLERANCE)
    return {
        "id": scenario.id,
        "inputs": inputs,
        "runs": runs,
        "comparisons": [
            {
                "left": "python-binding",
                "right": "python-reference",
                "metric": "rmse_rel",
                "value": comparison.rmse_rel,
                "tolerance": REFERENCE_TOLERANCE,
                "status": "pass" if comparison.ok else "fail",
                "max_absolute_difference": float(np.max(np.abs(binding - reference))),
            }
        ],
    }


def replay_archive(archive: Path, core_sdk: Path, node: str) -> dict:
    """Verify all archived members with Core and rerun the recorded SDK recipe."""
    reader = r"""
        import { readFile } from "node:fs/promises";
        import { pathToFileURL } from "node:url";
        const [readerPath, sdkPath, archivePath] = process.argv.slice(1);
        const { readEvidence } = await import(pathToFileURL(readerPath));
        const { openN4aContainer } = await import(pathToFileURL(sdkPath));
        console.log(JSON.stringify(await readEvidence(openN4aContainer, await readFile(archivePath))));
    """
    evidence = json.loads(
        subprocess.check_output(
            [
                node,
                "--input-type=module",
                "-e",
                reader,
                str(
                    Path(__file__).with_name("pipeline_archive_evidence.mjs").resolve()
                ),
                str(core_sdk.resolve()),
                str(archive.resolve()),
            ],
            text=True,
        )
    )
    run = evidence["run"]
    fresh = sdk_predictions(run["scenario"], evidence["dataset"], evidence["recipe"])[
        "outputs"
    ][0]
    (saved,) = evidence["result"]["outputs"]
    if saved["name"] != fresh["name"] or saved["sample_ids"] != fresh["sample_ids"]:
        raise ValueError(
            f"{archive.name}: saved and replayed predictions have different identities"
        )
    saved_values = np.asarray(saved["values"])
    fresh_values = np.asarray(fresh["values"])
    if saved_values.shape != fresh_values.shape or not np.isfinite(saved_values).all():
        raise ValueError(f"{archive.name}: invalid stored prediction matrix")
    delta = float(np.max(np.abs(fresh_values - saved_values)))
    return {
        "method": run["method"],
        "scenario": run["scenario"],
        "role": run["role"],
        "archive_sha256": evidence["sha256"],
        "sample_count": len(fresh["sample_ids"]),
        "max_absolute_difference": delta,
        "exact_replay": delta == 0,
    }


def preview_index(by_method: dict, runtime: dict) -> dict:
    """Project the paired receipts to the local catalog without copying result arrays."""
    catalog = {}
    for method, runs in by_method.items():
        scenarios, archives = [], []
        for case in runs:
            (comparison,) = case["comparisons"]
            reference, binding = case["runs"]
            label = case["id"]
            archive_dir = f"{method}/{label}"
            scenarios.append(
                {
                    "id": label,
                    "label": label,
                    "comparisonProtocol": "python-sdk-prediction-v1",
                    "reference": {
                        "name": reference["recipe"]["pipeline"][-1]["operator"],
                        "language": "Python",
                        "version": runtime["scikit_learn"],
                        "status": "measured",
                        "score": {
                            "value": reference["metrics"]["heldout_rmse"],
                            "metric": "Held-out RMSE",
                        },
                    },
                    "native": {
                        "name": "n4m (Python SDK)",
                        "language": "Python",
                        "version": runtime["methods_version"],
                        "status": "measured",
                        "referenceCheck": comparison["status"],
                        "referenceDelta": {
                            "metric": "Relative RMSE",
                            "value": comparison["value"],
                            "tolerance": comparison["tolerance"],
                        },
                        "score": {
                            "value": binding["metrics"]["heldout_rmse"],
                            "metric": "Held-out RMSE",
                        },
                    },
                    "libraries": [],
                    "variants": [],
                    "basisNote": "Both Python SDK recipes refit on the same calibration rows using binary64 estimator arithmetic. The difference covers all held-out outputs.",
                }
            )
            archives.append(
                {
                    "id": label,
                    "label": label,
                    "native": f"{archive_dir}/python-binding.n4a",
                    "reference": f"{archive_dir}/python-reference.n4a",
                    "language": "Python",
                    "tolerance": comparison["tolerance"],
                    "comparison": comparison,
                }
            )
        catalog[method] = {"name": method, "scenarios": scenarios, "cases": archives}
    return catalog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument(
        "--replay",
        type=Path,
        action="append",
        help="Repeat to verify several archives.",
    )
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--scenario", action="append", choices=[s.id for s in SDK_SCENARIOS]
    )
    args = parser.parse_args()
    if args.replay:
        if args.scenario:
            parser.error(
                "--scenario selects fresh runs. An archive already identifies its scenario."
            )
        outcomes = [
            replay_archive(archive, args.core_sdk, args.node) for archive in args.replay
        ]
        print(json.dumps(outcomes[0] if len(outcomes) == 1 else outcomes, indent=2))
        return int(any(not item["exact_replay"] for item in outcomes))
    args.out.mkdir(parents=True, exist_ok=False)

    sdk_root = Path(nirs4all.__file__).resolve().parents[1]
    head = subprocess.run(
        ["git", "-C", str(sdk_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    runtime = {
        "python": platform.python_version(),
        "sdk": "nirs4all.run",
        "sdk_version": version("nirs4all"),
        "sdk_source_revision": head.stdout.strip() if head.returncode == 0 else None,
        "scikit_learn": version("scikit-learn"),
        "numpy": version("numpy"),
        "methods_version": n4m.version(),
        "methods_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "methods_library_sha256": hashlib.sha256(
            Path(library_path()).read_bytes()
        ).hexdigest(),
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "core_archive_module_sha256": hashlib.sha256(
            args.core_sdk.read_bytes()
        ).hexdigest(),
    }
    by_method = defaultdict(list)
    observations = []
    for scenario in SDK_SCENARIOS:
        if (args.scenario and scenario.id not in args.scenario) or (
            not args.scenario and "release" not in scenario.profiles
        ):
            continue
        method_id = METHOD_IDS[scenario.method]
        observation = {"method": method_id, "scenario": scenario.id}
        if scenario.refusal or scenario.train_rows // 2 < 2:
            observation.update(
                status="outside_profile",
                reason="The SDK profile requires a valid learner and two nontrivial calibration folds.",
            )
        else:
            try:
                details = evaluate_scenario(scenario, runtime)
                by_method[method_id].append(details)
                observation.update(details["comparisons"][0])
            except (ArithmeticError, RuntimeError, TypeError, ValueError) as error:
                observation.update(
                    status="execution_error", reason=f"{type(error).__name__}: {error}"
                )
        observations.append(observation)
        print(f"{scenario.id}: {observation['status']}", file=sys.stderr, flush=True)

    for method, cases in by_method.items():
        collect(
            {"method_id": method, "cases": cases},
            "learner",
            args.out / method,
            args.core_sdk,
            args.node,
        )
    counts = dict(Counter(row["status"] for row in observations))
    (args.out / "index.json").write_text(
        json.dumps(preview_index(by_method, runtime), allow_nan=False) + "\n"
    )
    (args.out / "sdk-prediction-campaign-v1.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runtime": runtime,
                "status_counts": counts,
                "methods_with_archives": sorted(by_method),
                "observations": observations,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(counts)
    return int(
        any(row["status"] in {"fail", "execution_error"} for row in observations)
    )


if __name__ == "__main__":
    raise SystemExit(main())
