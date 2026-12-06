# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify AOM staged-selection bindings against the archived C++ DAG run."""

import hashlib

import numpy as np

from benchmarks.cross_binding.qualify_portable_aom import (
    METHODS,
    compare,
    observed_output,
)
from benchmarks.cross_binding.qualify_predict import encode_array

PROFILE = "dag-ml-staged-selection-host-v1"
BINDINGS = {"r": ("R", None), "octave": ("Octave", None), "wasm": ("JavaScript", None),
            "rust-linked": ("Rust", "linked"), "rust-dynamic": ("Rust", "dynamic")}
BINDING_ROUTES = {"r": "r", "octave": "octave", "wasm": "js_wasm", "rust-linked": "rust_linked", "rust-dynamic": "rust_dynamic"}


def effective_inputs(data: dict) -> tuple[dict, dict, dict]:
    fit, evaluate = data["fit"], data["evaluate"]
    arrays = {"x_train": np.asarray(fit["x"], dtype="<f8"),
              "y_train": np.asarray(fit["y"], dtype="<f4").astype("<f8"),
              "x_eval": np.asarray(evaluate["x"], dtype="<f8")}
    encoded = {key: hashlib.sha256(encode_array(value)).hexdigest() for key, value in arrays.items()}
    raw = {key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()}
    return arrays, encoded, raw


def campaign_fixture(method: str, primary: dict, cpp: dict) -> dict:
    """Recover the DAG request and effective feature values of an attested C++ run."""
    run, base = cpp["run"], primary["run"]
    source, runtime = base["runtime"], run["runtime"]
    request = cpp["recipe"]["pipeline"][-1]["dag_recipe"]
    data = primary["dataset"]
    arrays, effective, _ = effective_inputs(data)
    fit_ids = request["fold_set"]["sample_ids"]
    result, = cpp["result"]["outputs"]
    if (method not in METHODS or run["method"] != method or base["method"] != method or run["scenario"] != base["scenario"]
            or runtime["original_workflow"] != "dag-ml-staged-selection" or request["method_id"] != method
            or runtime["input_replay"]["sourceArchiveSha256"] != primary["sha256"]
            or cpp["datasetSha256"] != primary["datasetSha256"] or runtime["effective_input_sha256"] != effective
            or runtime["methods_library_sha256"] != source["native_library_sha256"]
            or runtime["methods_revision"] != source["library_revision"]
            or len(fit_ids) != len(data["fit"]["sample_ids"]) or len(set(fit_ids)) != len(fit_ids)
            or result["sample_ids"] != data["evaluate"]["sample_ids"]):
        raise ValueError(f"{method}/{base['scenario']}: the C++ DAG receipt does not replay the archived source")
    return {"calibration_ids": fit_ids, "request": request, "x": arrays["x_train"].tolist(),
            "y": arrays["y_train"].ravel().tolist(), "holdout": arrays["x_eval"].tolist(),
            "outcome": runtime["dag_result"], "predictions": np.asarray(result["values"]).ravel().tolist()}


def observation(report: dict) -> tuple[dict, list]:
    """Read the DAG result without the fitted model handle."""
    outcome = report.get("outcome", report)
    predicted = report["predictions"]
    normalized = observed_output(outcome, predicted)
    return {key: value for key, value in normalized.items() if key != "predictions"}, normalized["predictions"]


def verify_campaign_host(method: str, item: dict, primary: dict, cpp: dict, record: dict) -> dict:
    """Recompute the selection and prediction comparisons from the sealed archives."""
    fixture = campaign_fixture(method, primary, cpp)
    _, effective, raw = effective_inputs(primary["dataset"])
    run, recipe = record["run"], record["recipe"]
    runtime = run["runtime"]
    library = cpp["run"]["runtime"]
    route = runtime["staged_aom_route"]
    language, linkage = BINDINGS[route]
    actual, = record["result"]["outputs"]
    if (run["role"] != "binding" or recipe["language"] != language or recipe["profile"] != PROFILE
            or (run["method"], run["scenario"], run["mode"]) != (method, item["id"], "in-n4a")
            or runtime.get("methods_binding_linkage") != linkage or not runtime.get("cold_replay")
            or runtime["methods_revision"] != library["methods_revision"]
            or runtime["methods_version"] != library["methods_version"]
            or (route != "wasm" and runtime["native_library_sha256"] != library["methods_library_sha256"])
            or runtime["dataset_sha256"] != record["datasetSha256"] or record["datasetSha256"] != primary["datasetSha256"]
            or runtime["effective_input_sha256"] != effective or runtime["effective_input_raw_f64le_sha256"] != raw
            or runtime["cpp_archive_sha256"] != cpp["sha256"] or runtime["input_archive_sha256"] != primary["sha256"]
            or recipe["pipeline"][:-1] != primary["recipe"]["pipeline"][:-1]
            or recipe["pipeline"][-1]["params"] != primary["recipe"]["pipeline"][-1]["params"]
            or recipe["pipeline"][-1]["dag_recipe"] != fixture["request"]
            or actual["sample_ids"] != primary["dataset"]["evaluate"]["sample_ids"]):
        raise ValueError(f"{method}/{item['id']}: the {route} run does not match the archived campaign")
    reference = observed_output(fixture["outcome"], fixture["predictions"])
    observed = observed_output(record["result"]["metrics"]["campaign"], actual["values"])
    deltas = compare(observed, reference)
    if deltas["heldout_prediction_max_abs"] > item["tolerance"]:
        raise ValueError(f"{method}/{item['id']}: the {route} predictions exceed the declared tolerance")
    return deltas
