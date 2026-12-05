# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify sealed R SDK sample-augmentation runs against the Python SDK archive of the same scope.

The R SDK seals its own sample-augmentation qualification archives (owner ``nirs4all-r``). Core
opens them like any container, and ``read_archives`` reads them under the R wire only when the
receipt names it. This module then holds the structural contract of such a run before the shared
host comparison (``sdk_generated_rows_vs_portable``) is displayed:

* the run is the R SDK's ``nirs4all_sample_augmentation`` step of the same method, parameters,
  explicit seed and control step as the Python SDK recipe, linked to that recipe by the digest of its
  archived member;
* the archive holds the exact dataset of the Python archive, the n4m build and revision of the
  Python archive, and a clean R SDK commit;
* the generated rows are one row per calibration row, in calibration order, appended under
  SDK-local IDs that are none of the dataset IDs, each with its origin row, inherited target and the
  dataset axis. The rows are matched to the Python SDK's by origin, never by generated ID;
* the R SDK's own observations (learner rows, untouched base and held-out rows, DAG-ML fold
  scope) hold and bind to the sealed outputs by digest.

It computes nothing new: the rows are the R SDK's and the comparison is the shared elementwise one.
This is an R SDK host route, not native DAG-ML parity: the generated rows live inside the R SDK.
"""

from __future__ import annotations

import json
import re
from hashlib import sha256

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    R_AUGMENTATION_WIRE,
)

R_SDK = "nirs4all-r"
AUGMENTATION_FUNCTION = "nirs4all_sample_augmentation"
LEARNER = {"id": "learner", "function": "nirs4all_controller", "name": "qualification_capture_augmented_rows"}
AUGMENTER_KEYS = {"id", "function", "method", "params", "variation_scope", "count", "selection", "axis"}
CONTROL = {"count": 1, "selection": "all", "variation_scope": "batch"}
DATASET_AXIS = "dataset.fit.axis"
OBSERVATIONS = ("learner_row_ids_are_base_then_generated", "base_rows_unchanged", "base_targets_unchanged",
                "generated_ids_are_lineage_ids", "generated_targets_are_origin_targets",
                "feature_names_unchanged", "predict_rows_are_heldout_rows")
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")


def _f64_digest(values) -> str:
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def verify_r_augmentation_run(method: str, native: dict, archived: dict, comparison: dict, route: str) -> dict:
    """Check one sealed R SDK augmentation run against its Python SDK binding archive.

    ``native`` and ``archived`` are Core-verified records. Returns the facts a displayed row states.
    """
    label = f"{method}/{native['run']['scenario']}"

    def need(condition, message):
        if not condition:
            raise ValueError(f"{label}: incompatible R SDK augmentation run ({message})")

    run, recipe, result = archived["run"], archived["recipe"], archived["result"]
    runtime, base = run["runtime"], native["run"]["runtime"]
    need(archived.get("wire") == R_AUGMENTATION_WIRE and native.get("wire", METHODS_WIRE) == METHODS_WIRE,
         "archive wires")
    need((run["method"], run["scenario"], run["mode"], run["role"])
         == (method, native["run"]["scenario"], "in-n4a", "binding"), "run identity")
    need(native["run"]["role"] == "binding" and native["recipe"]["language"] == "Python", "primary is not a Python SDK binding")
    need(archived["datasetSha256"] == native["datasetSha256"] and archived["dataset"] == native["dataset"],
         "dataset differs from the Python archive")
    dataset = native["dataset"]
    fit, held = dataset["fit"], dataset["evaluate"]

    # Which build and which SDK ran it.
    need(runtime.get("sdk") == R_SDK and recipe.get("sdk") == R_SDK and recipe.get("language") == "R", "not the R SDK")
    need(bool(HEX40.fullmatch(str(runtime.get("sdk_git_commit")))) and runtime.get("sdk_source_dirty") == "0",
         "the R SDK commit is not recorded clean")
    need(runtime.get("library_revision") == base.get("library_revision")
         and runtime.get("native_library_sha256") == base.get("native_library_sha256")
         and bool(HEX64.fullmatch(str(runtime.get("native_library_sha256")))), "Methods build differs")
    need(bool(HEX64.fullmatch(str(runtime.get("n4m_r_so_sha256"))))
         and bool(HEX40.fullmatch(str(runtime.get("n4m_r_source_commit")))), "n4m R binding is not identified")
    need(recipe.get("compute_dtype") == "float64", "compute dtype")

    # The recipe: the Python case's method, parameters, explicit seed and control step.
    steps = recipe["pipeline"]
    need(len(steps) == 2 and steps[1] == LEARNER, "pipeline shape")
    step = steps[0]
    need(set(step) == AUGMENTER_KEYS and step["id"] == "augmenter" and step["function"] == AUGMENTATION_FUNCTION
         and step["method"] == method, "augmenter step")
    python_steps = {item.get("id"): item for item in native["recipe"]["pipeline"]}
    python_step, control = python_steps.get("augmenter"), python_steps.get("sample-control")
    need(python_step is not None and control is not None
         and str(python_step.get("operator", "")).startswith("n4m.roles."), "Python recipe shape")
    need(step["params"] == python_step["params"], "parameters differ from the Python recipe")
    seed = step["params"].get("seed")
    need(type(seed) is int and seed >= 0, "no explicit seed")
    need(runtime.get("seed") == seed == base.get("seed") and result["observations"].get("seeds") == [seed],
         "seed differs between recipe, runtime and observations")
    need("random_state" not in json.dumps(recipe) and "random_state" not in json.dumps(native["recipe"]),
         "an SDK-derived random state")
    need((step["variation_scope"], step["count"], step["selection"]) == ("batch", 1, "all")
         and control["params"] == CONTROL, "scope, count or selection")
    need(recipe.get("source_case") == {"python_recipe_sha256": native["memberSha256"]["recipe"]},
         "recipe is not linked to the archived Python recipe")
    need(step["axis"] in (None, DATASET_AXIS) and (step["axis"] is None or fit["axis_unit"] == "nm"),
         "axis forwarding")

    # The generated rows: one per calibration row, origin lineage, SDK-local identities.
    (output,) = result["outputs"]
    rows, features = len(fit["sample_ids"]), len(fit["x"][0])
    ids = output["sample_ids"]
    need(output["name"] == "spectra" and output["partition"] == "generated_calibration"
         and output["dtype"] == "float64" and output["shape"] == [rows, features]
         and len(output["values"]) == rows, "generated row block")
    need(output["origin_ids"] == fit["sample_ids"]
         and output["origin_sample_indices"] == list(range(rows)) and output["y"] == fit["y"],
         "origins, origin order or inherited targets")
    need(output["axis"] == fit["axis"] and output["axis_unit"] == fit["axis_unit"], "axis or unit")
    need(len(ids) == len(set(ids)) == rows and not set(ids) & {*fit["sample_ids"], *held["sample_ids"]}
         and ids != output["origin_ids"], "generated identities")
    primary = native["result"]["outputs"][0]
    need(primary.get("dtype") == "float32" and primary.get("partition") == "generated_calibration",
         "the primary rows are not binary32 generated calibration rows")

    # The R SDK's observations, bound to the sealed rows by digest.
    observed = result["observations"]
    need(all(observed.get(key) is True for key in OBSERVATIONS), "R SDK observations")
    need(observed["augment_input"] == {"shape": [rows, features], "raw_f64le_sha256": _f64_digest(fit["x"])},
         "the augmenter did not receive the calibration rows")
    need(observed["generated_raw_f64le_sha256"] == _f64_digest(output["values"]),
         "observed generated rows differ from the sealed rows")
    dag, expected = observed["dag_cv"], recipe["dag_cv"]
    wire = dag["augmentation_wire"]
    need(len(wire) == 1 and set(wire[0]) == {"sample_augmentation"}
         and {key: wire[0]["sample_augmentation"].get(key) for key in
              ("method", "variation_scope", "count", "selection", "seed")}
         == {"method": method, "variation_scope": "batch", "count": 1, "selection": "all", "seed": seed},
         "DAG augmentation wire")
    folds = dag["folds"]
    need(len(folds) == dag["fit_cv_result_count"] == expected["folds"] and dag["refit_result_count"] == 1
         and dag["oof_ids_cover_calibration"] is True
         and all(fold["disjoint"] is True and fold["oof_equals_fold_local"] is True for fold in folds)
         and min(fold["max_abs_oof_minus_no_augmentation"] for fold in folds) > 0, "DAG fold scope")

    # The shared comparison: lineage, binary32 storage, no tolerance.
    need(comparison["comparison_kind"] == "sdk_generated_rows_vs_portable" and comparison["left"] == route
         and comparison["right"] == "r-sdk-binding" and comparison["metric"] == "elementwise_allclose"
         and comparison["atol"] == 0.0 and comparison["rtol"] == 0.0
         and comparison["right_rounded_to_binary32"] is True, "comparison")
    return {"seed": seed, "folds": len(folds), "axis": step["axis"], "rows": rows}


def r_augmentation_row(archived: dict, facts: dict, comparison: dict, delta: dict) -> tuple[str, dict]:
    """The displayed binding row of a verified R SDK augmentation run, and its binding route."""
    runtime = archived["run"]["runtime"]
    return "r", {
        "name": "R SDK", "symbol": AUGMENTATION_FUNCTION, "version": runtime["n4m_r_version"],
        "note": (f"nirs4all {runtime['sdk_version']} ({runtime['sdk_git_commit'][:8]}) · R {runtime['R']} · "
                 f"n4m R {runtime['n4m_r_version']} ({runtime['n4m_r_source_commit'][:8]}) · "
                 f"Methods library sha256 {runtime['native_library_sha256'][:12]} · explicit seed {facts['seed']}, "
                 "batch scope, one generated row per calibration row. Rows are matched to the Python SDK by origin row, "
                 "inherited target, axis and unit: generated IDs are SDK-local and differ by design. R SDK host route, "
                 "not native DAG-ML parity: the generated rows live inside the R SDK. The R SDK recorded that its DAG-ML "
                 f"CV out-of-fold predictions ({facts['folds']} folds) equal a fold-local R SDK refit."),
        "language": "R", "implementationType": "binding", "bindingRoute": "r", "status": "measured",
        "nativeCheck": comparison["status"], "nativeDelta": delta,
    }
