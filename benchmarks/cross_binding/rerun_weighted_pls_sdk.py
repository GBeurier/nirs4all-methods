# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify the weighted PLS witness with consistent physical specimens in Python."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from nirs4all.operators.models.multimodal import MultimodalRegressor
from nirs4all.pipeline.config.component_serialization import serialize_component
from nirs4all_io import MultimodalDataset, TensorSource
from nirs4all_io.public_dataset import Dataset
from sklearn.model_selection import GroupKFold, KFold

from benchmarks.cross_binding.pipeline_qualification import SDK_ENGINE, run_sdk_strict
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.rerun_prediction_fixtures import load_fixture
from benchmarks.cross_binding.run_prediction_qualification import (
    _REFIT_RECEIPT,
    _WEIGHT_RECEIPTS,
    Float64Regressor,
    prediction_fit_fingerprints,
    sdk_model,
)
from benchmarks.cross_binding.run_reference_regression_cli import run_direct_pair

METHOD = "models.regularized.weighted_pls"


def qualify_case(fixtures: Path, case: dict, output: Path, build: dict, revision: str) -> dict:
    """Keep the original input design and refit the two pipelines from exact JSON."""
    label = case["id"].removesuffix("-v1") + "-signed-specimens-v2"
    directory = output / label
    directory.mkdir()
    dataset, recipes = load_fixture(fixtures, case)
    splitter, _ = recipes["binding"]["pipeline"]
    fit, query = (dataset[key] for key in ("fit", "evaluate"))
    n_fit = len(fit["sample_ids"])
    split = KFold(**splitter["params"])
    if splitter["operator"] != "sklearn.model_selection.KFold" or split.n_splits != 2:
        raise ValueError(f"{label}: expected two calibration folds")
    groups = [""] * n_fit
    for fold, (_, validation) in enumerate(split.split(fit["sample_ids"])):
        for index in validation:
            groups[index] = f"fold-{fold}"
    ids = fit["sample_ids"] + query["sample_ids"]
    units = [
        f"{sample}.sign-{index % 2}" for index, sample in enumerate(fit["physical_sample_ids"])
    ] + query["physical_sample_ids"]
    x = np.asarray(fit["x"] + query["x"], dtype=np.float32)
    y = np.asarray(fit["y"] + query["y"], dtype=np.float32)
    cohort = MultimodalDataset(
        {"spectra": TensorSource(x, ids, representation_id="signal_1d")},
        sample_ids=ids,
        y=y,
        task_type="regression",
        target_names=["y"],
        partitions=["train"] * n_fit + ["test"] * len(query["sample_ids"]),
        groups=groups + ["test"] * len(query["sample_ids"]),
        independent_unit_ids=units,
        repetition_ids=[f"scan.{index}" for index in range(len(ids))],
        name=label,
    )
    dataset_bytes = json.dumps(Dataset(cohort).to_dict()).encode()
    (directory / "dataset.json").write_bytes(dataset_bytes)
    arrays = {"x_train": x[:n_fit].astype(np.float64), "y_train": y[:n_fit].astype(np.float64).reshape(n_fit, -1),
              "x_eval": x[n_fit:].astype(np.float64)}
    fingerprints = prediction_fit_fingerprints(arrays)
    outputs = {}
    runs = {}
    learners = {}
    weights = {}
    splits = list(GroupKFold(2).split(x[:n_fit], groups=groups))
    expected_weights = {}
    for training, _ in splits + [(np.arange(n_fit), np.empty(0, dtype=int))]:
        populations = Counter(units[row] for row in training)
        expected_weights[tuple(training)] = tuple(1.0 / populations[units[row]] for row in training)
    for role, recipe in (("native", recipes["binding"]), ("reference", recipes["reference"])):
        observed_splitter, learner = recipe["pipeline"]
        if observed_splitter != splitter:
            raise ValueError(f"{label}/{role}: different calibration folds")
        learners[role] = learner
        model = MultimodalRegressor({"spectra": "passthrough"}, Float64Regressor(sdk_model(learner), {}))
        pipeline = directory / f"{role}.pipeline.json"
        recipe_bytes = json.dumps(serialize_component([GroupKFold(2), {"model": model}]), allow_nan=False).encode()
        pipeline.write_bytes(recipe_bytes)
        receipt = {"fit_rows": n_fit, "eval_rows": len(ids) - n_fit, "inputs": {}, "predictions": []}
        token = _REFIT_RECEIPT.set(receipt)
        observed_weights = []
        weight_token = _WEIGHT_RECEIPTS.set(observed_weights)
        started = perf_counter()
        try:
            result, receipt = run_sdk_strict(
                str(pipeline), cohort, engine=SDK_ENGINE, workspace_path=directory / role,
                save_artifacts=True, save_charts=False, verbose=0,
            )
        finally:
            _REFIT_RECEIPT.reset(token)
            _WEIGHT_RECEIPTS.reset(weight_token)
        elapsed_ms = (perf_counter() - started) * 1000
        if (receipt["inputs"] != {key: fingerprints[key] for key in ("x_train", "y_train")}
                or not any(digest == fingerprints["x_eval"] for digest, _ in receipt["predictions"])):
            raise ValueError(f"{label}/{role}: SDK used different calibration or query operands")
        if Counter(observed_weights) != Counter(expected_weights.values()):
            raise ValueError(f"{label}/{role}: unexpected SDK fit weights across calibration folds")
        weights[role] = np.asarray(receipt["sample_weight"])
        archive_path = directory / f"{role}.n4a"
        result.export(archive_path)
        (prediction,) = result.predictions.filter_predictions(partition="test", fold_id="final")
        by_id = dict(zip([ids[index] for index in prediction["sample_indices"]], prediction["y_pred"], strict=True))
        if len(by_id) != len(query["sample_ids"]) or set(by_id) != set(query["sample_ids"]):
            raise ValueError(f"{label}/{role}: changed held-out identities")
        values = np.asarray([by_id[sample] for sample in query["sample_ids"]]).reshape(len(by_id), -1)
        outputs[role] = values
        with archive_path.open("rb") as archive_file:
            archive_sha256 = hashlib.file_digest(archive_file, "sha256").hexdigest()
        runs[role] = {
            "elapsed_ms": elapsed_ms,
            "entry_point": "nirs4all.run",
            "execution_engine": receipt["engine"],
            "operator": learner["operator"],
            "pipeline": pipeline.name,
            "pipeline_sha256": hashlib.sha256(recipe_bytes).hexdigest(),
            "archive": archive_path.name,
            "archive_sha256": archive_sha256,
            "output": values.tolist(),
        }
    if not np.array_equal(weights["native"], weights["reference"]):
        raise ValueError(f"{label}: different specimen weights in the two SDK fits")
    arrays["sample_weight"] = weights["native"]
    cli_native, cli_reference, native_ms, reference_ms = run_direct_pair(
        METHOD, learners["native"]["params"], learners["reference"], arrays, build, revision,
    )
    checks = {
        "sdk_method_vs_sdk_reference": reference_parity(outputs["native"], outputs["reference"], case["tolerance"]),
        "cli_method_vs_cli_reference": reference_parity(cli_native, cli_reference, case["tolerance"]),
        "cli_method_vs_sdk_method": reference_parity(cli_native, outputs["native"], case["tolerance"]),
        "cli_reference_vs_sdk_reference": reference_parity(cli_reference, outputs["reference"], case["tolerance"]),
    }
    folds = []
    for training, validation in splits:
        fold_arrays = {"x_train": arrays["x_train"][training], "y_train": arrays["y_train"][training],
                       "x_eval": arrays["x_train"][validation],
                       "sample_weight": np.asarray(expected_weights[tuple(training)])}
        left, right, fold_native_ms, fold_reference_ms = run_direct_pair(
            METHOD, learners["native"]["params"], learners["reference"], fold_arrays, build, revision,
        )
        native_ms += fold_native_ms
        reference_ms += fold_reference_ms
        comparison = reference_parity(left, right, case["tolerance"])
        folds.append({"fit_ids": [ids[row] for row in training], "validation_ids": [ids[row] for row in validation],
                      "inputs_sha256": prediction_fit_fingerprints(fold_arrays),
                      "relative_rmse": comparison.rmse_rel, "status": "pass" if comparison.ok else "fail"})
    return {
        "scenario": label,
        "source_fixture": case["id"],
        "source_dataset_sha256": case["dataset_sha256"],
        "fixture_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "elapsed_ms": {"cli-methods": native_ms, "cli-reference": reference_ms,
                       "sdk-methods": runs["native"]["elapsed_ms"], "sdk-reference": runs["reference"]["elapsed_ms"]},
        "heldout_ids": query["sample_ids"],
        "runs": runs,
        "effective_input_sha256": prediction_fit_fingerprints(arrays),
        "relative_rmse": {name: check.rmse_rel for name, check in checks.items()},
        "folds": folds,
        "tolerance": case["tolerance"],
        "status": "pass" if all(check.ok for check in checks.values()) and all(
            fold["status"] == "pass" for fold in folds
        ) else "fail",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    cases = json.loads((args.fixtures / "index.json").read_bytes())[METHOD]["cases"]
    build = identify_build(args.build, "native_c_abi", "dev-release", args.revision)
    observations = []
    for case in cases:
        observation = qualify_case(args.fixtures, case, args.out, build, args.revision)
        observations.append(observation)
        print(observation["scenario"], observation["status"], observation["relative_rmse"])
    (args.out / "summary.json").write_text(json.dumps(observations, indent=2) + "\n", encoding="utf-8")
    return int(any(observation["status"] != "pass" for observation in observations))


if __name__ == "__main__":
    raise SystemExit(main())
