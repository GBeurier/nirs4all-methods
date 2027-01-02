# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Supervised Mixup and LocalMixup as a step of a Core recipe.

``nirs4all_core.run_pipeline`` runs a recipe whose only step is the augmenter of Methods. Core mixes the training rows once
and records each generated row with both parents, the primary weight and the mixed target. ``nirs4all.run`` gives the
generator an own seed and does not return the parents, so it cannot give this observation.

With the C++ operator, the final model of a ``nirs4all.run`` receives the calibration rows of the SDK and makes one call of
the standalone C ABI role runner. The matrices it passed are checked against the archived rows.
"""

from __future__ import annotations

import hashlib
import json
from time import perf_counter

import numpy as np
from n4m import roles
from sklearn.base import BaseEstimator, RegressorMixin

from benchmarks.cross_binding import python_sdk
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    MIXED_CALIBRATION,
)
from benchmarks.cross_binding.pipeline_qualification import (
    SDK_MIXTURE_CAPTURE as CAPTURE,
)
from benchmarks.cross_binding.run_standalone_originals import (
    mat,
    matrix_of,
    run_role_request,
)
from benchmarks.cross_binding.run_transform_qualification import spectra

CONTROL = {"count": 1, "selection": "all", "variation_scope": "batch"}
METHODS = ("augmentation.mixup.mixup", "augmentation.mixup.local_mixup")


class RunnerMixture(RegressorMixin, BaseEstimator):
    """Mix the ``rows`` of the whole calibration cohort with one call of the standalone C++ role runner."""

    calls: list[dict] = []
    captured = None

    def __init__(self, method, params, runner, rows):
        self.method = method
        self.params = params
        self.runner = runner
        self.rows = rows

    def fit(self, X, y, sample_ids=None):
        if len(X) == self.rows:
            target = y.reshape(-1, 1)
            self.calls.append({
                "call": "mixture", "params": {**self.params, "return_lineage": True},
                "x_shape": list(X.shape), "y_shape": list(target.shape),
                "x_raw_f64le_sha256": raw_sha256(X), "y_raw_f64le_sha256": raw_sha256(target),
            })
            type(self).captured = list(sample_ids), runner_lineage(self.runner, self.method, self.params, X, target)
        return self

    def predict(self, X):
        return np.zeros(len(X))


def mixture_ids(scenario: str, count: int) -> list[str]:
    return [f"{scenario}-mixture-{i + 1}" for i in range(count)]


def raw_sha256(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def runner_lineage(runner: dict, method: str, params: dict, x: np.ndarray, y: np.ndarray) -> dict:
    """One standalone C ABI role-runner call with lineage, in the shape the n4m role returns."""
    request = {"id": method, "op": "procedure", "method_id": method,
               "params": {**params, "return_lineage": True}, "inputs": {"X": mat(x), "Y": mat(y)}}
    result = run_role_request(runner, request)["result"]
    kinds = {name: entry["kind"] for name, entry in result.items()}
    if kinds != {"X": "double_matrix", "Y": "double_matrix", "partner_indices": "int64_vector",
                 "primary_weights": "double_matrix"}:
        raise ValueError(f"{method}: unexpected C++ mixture entries {kinds}")
    return {"X": matrix_of(result["X"]["value"]), "Y": matrix_of(result["Y"]["value"]),
            "partner_indices": np.asarray(result["partner_indices"]["value"], dtype=np.int64),
            "primary_weights": matrix_of(result["primary_weights"]["value"])}


def sdk_mixture(scenario: str, inputs: dict, recipe: dict, *, native_runner: dict | None = None):
    """Run the recipe; return the mixture, engine receipt, time and role calls."""
    if [node["id"] for node in recipe["pipeline"]] != [
        "sample-control", "augmenter", "observer"
    ]:
        raise ValueError(f"{scenario}: unexpected SDK recipe")
    control, transform, observer = recipe["pipeline"]
    method = transform["method"]
    factory = roles.method_class(method)
    cpp = transform["operator"] == CPP_AUGMENTATION_OPERATOR
    if (method not in METHODS or control["operator"] != "sample_augmentation" or control["params"] != CONTROL
            or observer["operator"] != CAPTURE
            or transform["operator"] not in {f"n4m.roles.{factory.__name__}", CPP_AUGMENTATION_OPERATOR}):
        raise ValueError(f"{scenario}: the recipe is not the supported supervised mixture step")
    if cpp and native_runner is None:
        raise ValueError(f"{scenario}: the C++ mixture requires the standalone role runner")
    fit = inputs["fit"]
    params = transform["params"]
    if cpp:
        data = python_sdk.dataset(scenario, inputs)
        RunnerMixture.calls, RunnerMixture.captured = [], None
        model = RunnerMixture(method, params, native_runner, len(fit["x"]))
        _, receipt, elapsed = python_sdk.run([python_sdk.one_fold(data), model], data, engine=recipe["engine"], random_state=0)
        calls = RunnerMixture.calls
        ids, result = RunnerMixture.captured
        x, y = np.asarray(fit["x"], dtype=np.float64), np.asarray(fit["y"], dtype=np.float64).reshape(-1, 1)
        if [(call["x_raw_f64le_sha256"], call["y_raw_f64le_sha256"]) for call in calls] != [(raw_sha256(x), raw_sha256(y))]:
            raise ValueError(f"{scenario}: the SDK passed other calibration rows or targets than the archive")
        mixed, targets, weights = result["X"], result["Y"], result["primary_weights"]
        partners = result["partner_indices"]
    else:
        calls = []
        ids, mixed, targets, partners, weights, receipt, elapsed = core_mixture(fit, method, params)
    if ids != fit["sample_ids"]:
        raise ValueError(f"{scenario}: the SDK step changed the order of the fit rows")
    output = lineage_output(scenario, inputs, mixed, targets, partners, weights, "Calibration input spectral axis")
    return output, receipt, elapsed, calls


def core_mixture(fit: dict, method: str, params: dict) -> tuple:
    """Run the augmenter in a Core recipe and read the generated rows, their parents and their weights."""
    import nirs4all_core

    ids = fit["sample_ids"]
    step = {"method_id": method, "role": "augmenter", "params": params,
            "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}
    recipe = {"steps": [step], "candidates": [{}]}
    x = np.asarray(fit["x"], dtype=np.float64)
    data = nirs4all_core.dataset({"spectra": x}, y=np.asarray(fit["y"], dtype=np.float64), sample_ids=ids, task_type="regression")
    fold = {"fold_id": "fold0", "train_sample_ids": ids[1:], "validation_sample_ids": ids[:1]}
    start = perf_counter()
    run = nirs4all_core.run_pipeline(data, recipe, folds=[fold])
    elapsed = (perf_counter() - start) * 1000
    block = run.to_dict()["blocks"][-1]
    size = len(ids)
    if (block["phase"] != "REFIT" or block["parents"] != ids or len(block["values"]) != 2 * size
            or not np.array_equal(block["values"][:size], x)):
        raise ValueError(f"{method}: the Core step changed the original fit rows")
    text = json.dumps(recipe, allow_nan=False)
    receipt = {
        "engine": "dag-ml", "execution_profile": "strict",
        "sdk_execution": {"entry_point": "nirs4all_core.run_pipeline", "recipe_format": "json", "recipe": text,
                          "recipe_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
    }
    partners = [ids.index(row["partner"]) for row in block["mixing"]]
    weights = [row["primary_weight"] for row in block["mixing"]]
    return (block["sample_ids"][:size], np.asarray(block["values"][size:]), np.asarray(block["targets"][size:]),
            partners, weights, receipt, elapsed)


def lineage_output(scenario: str, inputs: dict, mixed, targets, partners, weights, provenance: str) -> dict:
    """A mixture computed outside the SDK, keyed by the archived calibration IDs."""
    fit = inputs["fit"]
    ids = fit["sample_ids"]
    output = spectra(mixture_ids(scenario, len(ids)), fit["axis"], mixed, provenance)
    output.update(
        axis_unit=fit["axis_unit"],
        partition=MIXED_CALIBRATION,
        parent_ids=[[ids[i], ids[int(p)]] for i, p in enumerate(partners)],
        parent_weights=[[float(w), 1 - float(w)] for w in np.asarray(weights).ravel()],
        y=np.asarray(targets, dtype=np.float64).ravel().tolist(),
    )
    return output


def standalone_mixture(scenario: str, inputs: dict, method: str, params: dict, runner: dict) -> dict:
    """The C++ role runner called directly on the archived calibration rows (no SDK)."""
    fit = inputs["fit"]
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    y = np.asarray(fit["y"], dtype=np.float32).astype(np.float64)[:, None]
    result = runner_lineage(runner, method, params, x, y)
    return lineage_output(scenario, inputs, result["X"], result["Y"], result["partner_indices"],
                          result["primary_weights"], "Recorded calibration axis")
