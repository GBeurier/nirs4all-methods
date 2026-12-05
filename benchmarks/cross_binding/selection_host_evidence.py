# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Archived Python SDK selector scopes reproduced by the R SDK, Core WASM, Core Rust and Octave DAG hosts.

One archived scope is a ``python-binding`` archive: calibration and held-out spectra on a physical axis, the selector
recipe (one Methods selector, then the selection observer) and one ``selected-spectra`` output. A host receives the
exact archived dataset member and the same Methods selector with its parameters, then the fixed terminal ridge every
role pipeline needs. It must state

* the selected columns, read from the Methods N4ME state of its fitted selector step, in native order;
* the held-out spectra its fitted pipeline projects on those columns (binary64, exactly the held-out input columns);
* the terminal learner's held-out predictions.

``host_run`` types one host result as a sealed run, ``host_comparison`` compares it exactly with the archived
selection and ``verify_selection_run`` re-derives every identity of a sealed run from the archived dataset bytes. The
fold vector of a selector that declares the ``fold_ids`` fit input is passed to hosts that have the input.
"""

from __future__ import annotations

import json
from hashlib import sha256

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import selection_edge
from benchmarks.cross_binding.method_operations import role_method
from benchmarks.cross_binding.spectral_replay_evidence import WASM_TERMINAL

SOURCE_ROUTE = "python-binding"
SELECTION_OBSERVER = "qualification_capture_selection"
SELECTION_PROFILES = frozenset({"python-sdk-supervised-selection-v1", "python-sdk-column-filter-v1"})
COMPARISON_KIND = "pipeline_binding_vs_portable"
HOSTS_TERMINAL = WASM_TERMINAL
OCTAVE_FOLD_GAP = ("owner contract: the DAG-ML Octave Methods adapter accepts only block_sizes, feature_groups, X_target "
                   "and sample_weight as additional fit inputs, so the archived fold_ids fit input of this selector "
                   "cannot be transported")
SCOPE = "calibration fit, selected columns and ordered held-out spectra and predictions"
AXIS_PROVENANCE = ("Archived physical input coordinates indexed by the selected columns read from the host's "
                   "fitted Methods selector state")
# What each host reads the selected columns with: the owner binding of the host's own language.
READERS = {
    "r": "n4m::n4m_role_pipeline_export, n4m::n4m_estimator_import and n4m::n4m_selected_indices (R binding)",
    "wasm": "NativeEstimator.fromN4me(...).selectedIndexArray() on the exported N4ME selector state (Methods WASM)",
    "rust": "n4m::roles::Estimator::from_n4me(...).selected_indices() on the exported N4ME selector state (Rust binding)",
    "octave": "n4m.roles.NativeEstimator.from_n4me on the exported DAG REFIT selector state (Python binding, same Methods "
              "library): the Octave Methods controller returns predictions only and the MEX role pipeline has no "
              "selected-index accessor",
}
HOSTS = {
    "r": {"id": "r-sdk-selection-role-pipeline", "language": "R", "engine": "nirs4all-r-sdk",
          "semantic_role": "r_sdk_selection_role_pipeline", "reader": "r"},
    "wasm": {"id": "core-wasm-selection-role-pipeline", "language": "JavaScript", "engine": "core-wasm-sdk",
             "semantic_role": "core_wasm_selection_role_pipeline", "reader": "wasm"},
    "rust-linked": {"id": "rust-core-linked-dev-release", "language": "Rust", "engine": "nirs4all-core-role-pipeline",
                    "semantic_role": "core_rust_linked_selection_role_pipeline", "reader": "rust"},
    "rust-dynamic": {"id": "rust-core-dynamic-dev-release", "language": "Rust", "engine": "nirs4all-core-role-pipeline",
                     "semantic_role": "core_rust_dynamic_selection_role_pipeline", "reader": "rust"},
    "octave": {"id": "octave-dag-mex-selection", "language": "Octave", "engine": "dag-ml-octave",
               "semantic_role": "octave_dag_selection_role_pipeline", "reader": "octave"},
}


def digest(values) -> str:
    """SHA-256 of the little-endian binary64 bytes of a row-major array."""
    return sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


def recipe_steps(recipe: dict) -> list[dict]:
    """The ordered role steps of a sealed host recipe as {class, params}, whatever the host's recipe layout."""
    steps = recipe["pipeline"]
    if recipe["language"] == "Octave":
        (node,) = steps
        return [{"class": f"n4m:{step['methodId']}", "params": step["params"]} for step in node["steps"]]
    return [{"class": step.get("class", step.get("operator")), "params": step.get("params")} for step in steps]


def host_steps(method: str, params: dict) -> list[dict]:
    """The Methods role recipe of one archived scope: its selector, then the fixed terminal ridge."""
    return [{"class": f"n4m:{method}", "params": params}, WASM_TERMINAL]


def expected_inputs(dataset: dict, with_folds: bool) -> dict:
    """The effective-input fingerprints and shapes every host must report for this dataset."""
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    x_train = np.asarray(fit["x"], dtype="<f8")
    y_train = np.asarray(fit["y"], dtype="<f8").reshape(len(x_train), -1)
    x_eval = np.asarray(evaluate["x"], dtype="<f8")
    sha = {"x_train": digest(x_train), "y_train": digest(y_train), "x_eval": digest(x_eval)}
    shapes = {"x_train": list(x_train.shape), "y_train": list(y_train.shape), "x_eval": list(x_eval.shape)}
    if with_folds:
        folds = np.asarray(fit["fold_ids"], dtype="<f8")
        sha["fold_ids"], shapes["fold_ids"] = digest(folds), list(folds.shape)
    return {"sha256": sha, "shapes": shapes}


def selection_outputs(dataset: dict, result: dict) -> list[dict]:
    """Type one host's observation as the selected-spectra and prediction outputs of a sealed run."""
    evaluate = dataset["evaluate"]
    order = [int(index) for index in result["selection_order"]]
    columns = sorted(order)
    width = len(evaluate["axis"])
    values = np.asarray([float(value) for value in result["values"]], dtype=np.float64)
    values = values.reshape(len(evaluate["sample_ids"]), len(order))
    prediction = np.asarray([float(value) for value in result["prediction"]], dtype=np.float64)
    if (len(set(order)) != len(order) or not order or columns[0] < 0 or columns[-1] >= width
            or result["sample_ids"] != evaluate["sample_ids"] or list(result["shape"]) != list(values.shape)
            or prediction.shape != (len(evaluate["sample_ids"]),)):
        raise ValueError("the host observation does not describe the held-out rows and selected columns")
    mask = [1 if index in set(columns) else 0 for index in range(width)]
    held_out = np.asarray(evaluate["x"], dtype=np.float64)[:, columns]
    if not np.array_equal(values, held_out):
        raise ValueError("the host's projected spectra are not the held-out values of its selected columns")
    return [
        {"name": "selected-spectra", "sample_ids": evaluate["sample_ids"], "values": values.tolist(),
         "dtype": "float64", "selected_columns": columns, "selection_order": order, "selection_mask": mask,
         "selected_axis": [evaluate["axis"][index] for index in columns],
         "selected_axis_unit": evaluate["axis_unit"], "axis_provenance": AXIS_PROVENANCE,
         "selector_state_sha256": result["selector_state_sha256"]},
        {"name": "prediction", "sample_ids": evaluate["sample_ids"],
         "values": [[value] for value in prediction.tolist()]},
    ]


def host_run(host: str, scope: dict, result: dict, runtime: dict, recipe: dict, args) -> dict:
    """Verify one host observation against its archived scope and type it as a sealed run.

    ``recipe`` is the host's own recipe; ``runtime`` the host runtime record. Every fingerprint the host reports is
    compared with the digest of the archived dataset member, so a host that fitted anything else is refused.
    """
    spec = HOSTS[host]
    expected = expected_inputs(scope["dataset"], scope["fold_ids"])
    if (result["effective_input_raw_f64le_sha256"] != expected["sha256"]
            or result["effective_input_shapes"] != expected["shapes"]
            or result["fitted_state_replay_exact"] is not True):
        raise ValueError(f"{host} {scope['method']}/{scope['id']}: host inputs or restored state differ")
    outputs = selection_outputs(scope["dataset"], result)
    prediction_sha = digest(np.asarray(outputs[1]["values"], dtype=np.float64).reshape(-1))
    if result.get("terminal_prediction_raw_f64le_sha256", prediction_sha) != prediction_sha:
        raise ValueError(f"{host} {scope['method']}/{scope['id']}: the reported predictions differ from their digest")
    native = scope["source"]
    return {
        "id": spec["id"], "role": "binding", "mode": "in-n4a", "recipe": recipe,
        "runtime": {
            **runtime,
            "effective_input_raw_f64le_sha256": expected["sha256"], "effective_input_shapes": expected["shapes"],
            "fitted_state_replay_exact": True,
            "fitted_envelope_sha256": result["fitted_envelope_sha256"],
            "selector_state_sha256": result["selector_state_sha256"],
            "terminal_prediction_raw_f64le_sha256": prediction_sha,
            "fold_ids_passed": scope["fold_ids"],
            "fold_ids_policy": scope["fold_policy"],
            "selection_reader": READERS[spec["reader"]],
            "library_revision": args.revision, "native_library_sha256": args.library_sha,
            "build_profile": "dev-release", "engine": spec["engine"], "semantic_role": spec["semantic_role"],
            "input_archive_sha256": native["sha256"], "source_archive_sha256": native["sha256"],
            "source_dataset_sha256": native["datasetSha256"], "dataset_sha256": native["datasetSha256"],
            "canonical_reference": scope["reference"], "scope": SCOPE,
        },
        "outputs": outputs,
    }


def host_comparison(host: str, scope: dict, run: dict) -> dict:
    """The exact comparison of one host's selection with the archived Python SDK selection."""
    native = scope["source"]
    operands = {SOURCE_ROUTE: {"outputs": native["result"]["outputs"]}, run["id"]: {"outputs": run["outputs"][:1]}}
    check = selection_edge(operands, SOURCE_ROUTE, run["id"], COMPARISON_KIND)
    return {**check, "left_archive_sha256": native["sha256"], "left_role": "portable_python_sdk",
            "right_role": HOSTS[host]["semantic_role"]}


def verify_selection_run(method: str, native: dict, dataset_raw: bytes, archived: dict, comparison: dict) -> None:
    """Re-derive every identity of a sealed selection host run from the archived dataset bytes (stager side).

    ``native`` is the Core-verified primary record, ``dataset_raw`` its stored dataset member, ``archived`` the
    Core-verified host record and ``comparison`` the receipt's verified comparison.
    """
    runtime, recipe = archived["run"]["runtime"], archived["recipe"]
    dataset = json.loads(dataset_raw)
    baseline = native["run"]["runtime"]
    primary_step = native["recipe"]["pipeline"][0]
    steps = recipe_steps(recipe)
    tested, params = steps[0]["class"], steps[0]["params"]
    folds = bool(runtime.get("fold_ids_passed"))
    expected = expected_inputs(dataset, folds)
    spec = next((value for value in HOSTS.values() if value["language"] == recipe["language"]), None)
    if spec is None:
        raise ValueError(f"{method}: no selection host for a {recipe['language']} recipe")
    if (sha256(dataset_raw).hexdigest() != native["datasetSha256"] or archived["datasetSha256"] != native["datasetSha256"]
            or native["recipe"].get("profile") not in SELECTION_PROFILES
            or native["recipe"]["pipeline"][1].get("operator") != SELECTION_OBSERVER
            or comparison["comparison_kind"] != COMPARISON_KIND or comparison["metric"] != "selection_exact"
            or archived["run"]["role"] != "binding" or archived["run"]["mode"] != "in-n4a"
            or tested != f"n4m:{role_method(method, primary_step)}" or params != primary_step["params"] or len(steps) != 2
            or steps[1] != WASM_TERMINAL
            or runtime.get("engine") != spec["engine"] or runtime.get("fitted_state_replay_exact") is not True
            or runtime.get("library_revision") != baseline.get("library_revision")
            or runtime.get("native_library_sha256") != baseline.get("native_library_sha256")
            or runtime.get("input_archive_sha256") != native["sha256"]
            or runtime.get("effective_input_raw_f64le_sha256") != expected["sha256"]
            or runtime.get("effective_input_shapes") != expected["shapes"]
            or runtime.get("selection_reader") != READERS[spec["reader"]]
            or (folds and "fold_ids" not in dataset["fit"])):
        raise ValueError(f"{method}/{native['run']['scenario']}: incompatible {spec['language']} selection host run")
    selected, prediction = archived["result"]["outputs"]
    evaluate = dataset["evaluate"]
    columns = selected["selected_columns"]
    held_out = np.asarray(evaluate["x"], dtype=np.float64)[:, columns]
    if (selected["name"] != "selected-spectra" or prediction["name"] != "prediction" or columns != sorted(selected["selection_order"])
            or not np.array_equal(np.asarray(selected["values"], dtype=np.float64), held_out)
            or selected["selected_axis"] != [evaluate["axis"][index] for index in columns]
            or selected["selected_axis_unit"] != evaluate["axis_unit"]
            or selected["sample_ids"] != evaluate["sample_ids"] or prediction["sample_ids"] != evaluate["sample_ids"]
            or digest(np.asarray(prediction["values"], dtype=np.float64).reshape(-1))
            != runtime["terminal_prediction_raw_f64le_sha256"]):
        raise ValueError(f"{method}/{native['run']['scenario']}: the host's selection output differs from its archive")
