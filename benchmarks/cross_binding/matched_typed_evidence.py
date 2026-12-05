# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project typed matched cohorts: fold membership and generated calibration rows.

The comparators are the ones the cohort runners record. Verification reopens
every sealed archive through Core, checks its method, scenario, role, runtime
and dataset, and recomputes each recorded comparison and audit from the
archived outputs and observations. Projection reuses the existing fold and
generated-calibration catalog cases; it never creates a comparison.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from benchmarks.cross_binding.fold_host_evidence import HOSTS as FOLD_SDK_HOSTS
from benchmarks.cross_binding.fold_host_evidence import verify_fold_host
from benchmarks.cross_binding.matched_classification_evidence import (
    project_classification_case,
    verify_classification_case,
)
from benchmarks.cross_binding.matched_route_evidence import read_runs
from benchmarks.cross_binding.pipeline_qualification import compare_fold_outputs

FOLD_PROFILE = "sdk-fold-membership-v1"
GENERATED = "generated_calibration"
FOLD_PROTOCOL = "matched-sdk-fold-routes-v1"
GENERATED_PROTOCOL = "matched-sdk-generated-calibration-routes-v1"
# The R SDK's DAG-ML fold contract stores sorted IDs, so only its fold membership is compared. The exception belongs to
# the R SDK alone: the Octave DAG-ML route signs the Methods folds in native order under the same workflow name and is
# compared in order, like every other Methods route.
MEMBERSHIP_ONLY_WORKFLOWS = {"dag_cv_refit_predict"}


def membership_only(record: dict) -> bool:
    """Whether a sealed fold run stores sorted IDs and is therefore compared by membership only."""
    recipe = record["recipe"]
    return recipe["language"].lower() == "r" and recipe["pipeline"][0].get("workflow") in MEMBERSHIP_ONLY_WORKFLOWS


def compare(
    left: dict, right: dict, label: str, atol: float, *, record_failure: bool = False
) -> dict:
    for key in ("name", "axis", "axis_unit", "sample_ids", "shape"):
        if left[key] != right[key]:
            raise ValueError(f"{label}: different {key}")
    if not record_failure:
        np.testing.assert_allclose(left["values"], right["values"], atol=atol, rtol=0)
    error = np.asarray(left["values"]) - np.asarray(right["values"])
    return {
        "comparison": label,
        "atol": atol,
        "rtol": 0.0,
        "max_abs_error": float(np.max(np.abs(error))),
        "status": "pass" if np.all(np.abs(error) <= atol) else "fail",
        "axis_equal": True,
        "sample_ids_equal": True,
        "shape_equal": True,
    }


def fold_comparison(route: dict, owner: dict, other: dict) -> dict:
    outcome = compare_fold_outputs(other["outputs"], owner["outputs"])
    # Methods routes must reproduce the owner order. A reference may order rows
    # differently, and the DAG fold contract stores sorted IDs.
    membership_only = route["role"] == "reference" or route["id"] == "r-sdk-dag-cv"
    name = {
        "r-sdk-native-split": "Owner Methods vs R SDK native split",
        "r-sdk-dag-cv": "Owner Methods vs R SDK DAG-ML CV fold contract",
        "r-sdk-portable": "Owner Methods vs R SDK portable pipeline",
        "python-core-portable": "Owner Methods vs Core Python portable pipeline",
        # Direct Methods binding calls (execution mode out-n4a), not SDK routes.
        "js-wasm-split-native": "Owner Methods vs Methods JS/WASM splitNative",
        "js-wasm-role": "Owner Methods vs Methods JS/WASM role class",
        "octave-procedure": "Owner Methods vs Methods Octave n4m.procedure",
        "rust-linked-procedure": "Owner Methods vs Methods Rust crate, linked runtime",
        "rust-dynamic-procedure": "Owner Methods vs Methods Rust crate, dynamic runtime",
        # Core JS/WASM SDK pipelines (execution mode in-n4a): Methods folds signed by DAG-ML.
        "core-wasm-dag-cv": "Owner Methods vs Core JS/WASM SDK DAG-ML CV fold set",
        "core-wasm-dag-holdout": "Owner Methods vs Core JS/WASM SDK DAG-ML holdout",
        # Core Rust and GNU Octave SDK pipelines (execution mode in-n4a): Methods folds signed by DAG-ML, compared in order.
        "rust-core-linked-fold-sdk": "Owner Methods vs Core Rust SDK DAG-ML fold set, linked runtime",
        "rust-core-dynamic-fold-sdk": "Owner Methods vs Core Rust SDK DAG-ML fold set, dynamic runtime",
        "octave-dag-fold-sdk": "Owner Methods vs GNU Octave DAG-ML SDK fold set",
    }.get(route["id"])
    if route["role"] == "reference":
        runtime = other["runtime"]
        name = (
            f"Owner Methods vs {runtime['reference_kind']} reference "
            f"({runtime['reference_profile']})"
        )
    return {
        "name": name,
        "route": route["id"],
        "order_required": not membership_only,
        **outcome,
        "passed": outcome["passed"]
        and (membership_only or outcome["order_differences"] == 0),
    }


def fit_scope_audit(inputs: dict, output: dict, observations: dict) -> dict:
    """R learner saw the calibration cohort only; prediction saw held-out rows unchanged."""
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    checks = {
        "learner_rows_are_calibration_cohort_in_order": output["origin_ids"]
        == fit["sample_ids"],
        "learner_targets_follow_origins": output["y"] == fit["y"],
        "feature_names_follow_axis": output["axis"] == fit["axis"],
        "one_augmentation_in_fitted_recipe": observations["fitted_augmentations"] == 1,
        "prediction_ids_are_held_out_cohort": observations["predict_ids"]
        == evaluate["sample_ids"],
        "prediction_features_follow_axis": [
            float(name) for name in observations["predict_feature_names"]
        ]
        == evaluate["axis"],
        "held_out_rows_unchanged": observations["predict_values"] == evaluate["x"],
    }
    return {**checks, "passed": all(checks.values())}


def matched_comparison(owner: dict, other: dict) -> dict:
    """R float64 rows rounded to the owner's binary32 storage must be identical."""
    ordered = other["origin_ids"] == owner["origin_ids"]
    targets = other["y"] == owner["y"]
    axis = other["axis"] == owner["axis"]
    left = np.asarray(owner["values"], dtype=np.float32)
    right = np.asarray(other["values"], dtype=np.float64)
    shape = left.shape == right.shape
    rounded = shape and np.array_equal(left, right.astype(np.float32))
    return {
        "name": "Owner Python SDK vs R SDK learner rows (binary32 storage)",
        "route": "r-sdk-fit",
        "origin_order_equal": ordered,
        "targets_equal": targets,
        "axis_equal": axis,
        "shape_equal": shape,
        "atol": 0.0,
        "binary32_differences": int(
            np.count_nonzero(left != right.astype(np.float32)) if shape else -1
        ),
        "max_abs_error_float64_vs_binary32": float(np.max(np.abs(left - right)))
        if shape
        else None,
        "status": "pass" if ordered and targets and axis and rounded else "fail",
    }


def dag_output(inputs: dict, observations: dict) -> dict:
    ids = inputs["fit"]["sample_ids"]
    predictions = {}
    for fold in observations["folds"]:
        predictions.update(zip(fold["validation_ids"], fold["dag_oof"], strict=True))
    return {
        "name": "oof_predictions",
        "input_partition": "fit",
        "sample_ids": ids,
        "values": [predictions[sample] for sample in ids],
    }


def dag_audit(inputs: dict, node: dict, observations: dict) -> dict:
    """Fold partitions, training-only augmentation and leak detectability."""
    ids = inputs["fit"]["sample_ids"]
    validated = Counter()
    partitions = True
    maxima = {"no_augmentation": 0.0, "pre_split_augmentation": 0.0}
    local_differences = 0
    for fold in observations["folds"]:
        train, test = set(fold["train_ids"]), set(fold["validation_ids"])
        partitions &= not train & test and train | test == set(ids)
        validated.update(fold["validation_ids"])
        dag = np.asarray(fold["dag_oof"])
        local_differences += int(
            np.count_nonzero(dag != np.asarray(fold["fold_local"]))
        )
        for name, value in maxima.items():
            maxima[name] = max(
                value, float(np.max(np.abs(dag - np.asarray(fold[name]))))
            )
    (model,) = [
        step for step in observations["augmentation_wire"] if step["kind"] == "model"
    ]
    (wire,) = model["params"]["augmentations"]
    wire_values = (
        wire["params"] if isinstance(wire["params"], list) else [wire["params"]]
    )
    checks = {
        "folds_partition_cohort": partitions,
        "each_sample_validated_once": validated == Counter(ids),
        "oof_covers_cohort": sorted(observations["oof_sample_ids"]) == sorted(ids),
        "fit_cv_results_per_fold": observations["fit_cv_result_count"]
        == len(observations["folds"])
        == node["folds"],
        "dag_wire_matches_recipe": (wire["kind"], wire_values, wire["seed"])
        == (node["r_kind"], node["r_values"], node["seed"]),
        "oof_equals_fold_local_training_only_augmentation": local_differences == 0,
    }
    return {
        **checks,
        "fold_local_value_differences": local_differences,
        "max_abs_vs_no_augmentation": maxima["no_augmentation"],
        "max_abs_vs_pre_split_augmentation": maxima["pre_split_augmentation"],
        "augmentation_observable": maxima["no_augmentation"] > 0,
        "pre_split_leak_detectable": maxima["pre_split_augmentation"] > 0,
        "passed": all(checks.values()),
    }


def _one_dataset(label: str, records: dict) -> str:
    datasets = {record["datasetSha256"] for record in records.values()}
    if len(datasets) != 1:
        raise ValueError(f"{label}: sealed runs hold different datasets")
    (dataset,) = datasets
    return dataset


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _python_note(runtime: dict) -> str:
    engine = f" ({runtime['engine']} engine)" if "engine" in runtime else ""
    python = f" · Python {runtime['python']}" if "python" in runtime else ""
    return f"{runtime['sdk']} {runtime['sdk_version']}{engine}{python}"


def _r_note(runtime: dict) -> str:
    return (f"nirs4all R {runtime['sdk_version']} · R {runtime['R']} · n4m R {runtime['n4m_r_version']} · "
            f"Methods library sha256 {runtime['native_sha256'][:12]}")


def _js_note(runtime: dict) -> str:
    return (f"{runtime['sdk']} {runtime['sdk_version']} · Node {runtime['node']} · DAG-ML {runtime['dag_ml_version']} · "
            f"Methods WASM sha256 {runtime['methodsWasmSha256'][:12]}")


def _rust_note(runtime: dict) -> str:
    return (f"nirs4all-core-rust @ {runtime['core_git_commit'][:12]} · Methods {runtime['methods_version']}, "
            f"{runtime['methods_runtime_linkage']} library sha256 {runtime['native_library_sha256'][:12]} · "
            f"harness sha256 {runtime['harness_source_sha256'][:12]}")


def _octave_note(runtime: dict) -> str:
    return (f"{runtime['octave_version'].replace(', version', '')} · {runtime['dag_cli_version']} · DAG-ML source "
            f"{runtime['dag_source_commit'][:12]} · Methods {runtime['methods_version']}, library sha256 "
            f"{runtime['native_library_sha256'][:12]} · procedure MEX {runtime['procedure_mex_sha256'][:12]}")


def _owner_operand(record: dict, symbol: str, dataset: str) -> dict:
    runtime = record["run"]["runtime"]
    return {"name": "n4m (Python SDK)", "symbol": symbol, "version": runtime["methods_version"],
            "language": "Python", "status": "measured",
            "note": (f"{_python_note(runtime)} · Methods library sha256 {runtime['native_library_sha256'][:12]}"
                     f" · Dataset sha256 {dataset[:12]}")}


def _archive_links(folder: str, rows: list[tuple[str, dict]]) -> list[dict]:
    return [{"label": f"{row['name']} archive", "path": f"{folder}/{run_id}.n4a"} for run_id, row in rows]


# Fold membership


FOLD_HOSTS = {
    ("r", "native_split"): (
        "R SDK native split",
        "nirs4all_native_split computes the split with Methods in the R SDK.",
    ),
    ("r", "dag_cv_refit_predict"): (
        "R SDK DAG-ML CV fold set",
        ("Methods computes the folds inside nirs4all_dag_cv_refit_predict. DAG-ML then schedules CV, "
         "out-of-fold prediction and refit on that precomputed fold set. The DAG fold contract stores "
         "sorted IDs, so only membership is compared, and its learner predictions are not compared."),
    ),
    ("r", "portable_pipeline"): (
        "R SDK portable pipeline",
        "nirs4all_run_portable_pipeline runs the split, SNV and PLS steps. Only the split is compared.",
    ),
    ("python", "portable_pipeline"): (
        "Core Python portable pipeline",
        "nirs4all-core run_portable_pipeline runs the split, SNV and PLS steps. Only the split is compared.",
    ),
    ("javascript", "browser_cv_refit_replay"): (
        "Core JS/WASM SDK DAG-ML CV fold set",
        ("runBrowserPipeline computes the folds with the Methods WASM splitter and DAG-ML signs them as a precomputed "
         "fold set, then runs CV, out-of-fold selection and refit; the exported package is reloaded and replayed "
         "without a fit. The signed train and validation IDs are compared in order. Its learner statistics are recorded, "
         "not compared."),
    ),
    ("javascript", "browser_holdout_refit_replay"): (
        "Core JS/WASM SDK DAG-ML holdout",
        ("runBrowserHoldout computes the single split with the Methods WASM splitter. DAG-ML scores one fixed candidate "
         "on the held-out rows, refits on the training rows only and the package is replayed on the held-out rows "
         "without a fit. The signed train and validation IDs are compared in order. Its held-out statistics are "
         "recorded, not compared."),
    ),
    ("rust", "core_rust_methods_split_pipeline"): (
        "Core Rust SDK DAG-ML fold set ({linkage})",
        ("nirs4all::methods_split::run computes the folds with the Methods splitter through n4m::roles and DAG-ML signs "
         "them as a precomputed fold set. One fold scores one fixed candidate on the single holdout bank and refits on "
         "the training rows; several folds run CV, out-of-fold selection and refit. The signed train and validation IDs "
         "are compared in order, and the fit scopes, leakage audit and held-out evidence are checked. Its learner "
         "statistics and held-out predictions are recorded, not compared."),
    ),
    ("octave", "dag_cv_refit_predict"): (
        "GNU Octave DAG-ML SDK CV fold set",
        ("octave_methods_fold_set computes the folds with Methods n4m.procedure and DAG-ML signs them as a precomputed "
         "fold set, then dag-ml-cli runs FIT_CV, SELECT over one fixed candidate and REFIT, and a fresh target-free "
         "worker predicts the held-out rows. Unlike the R SDK DAG-ML route, the signed train and validation IDs keep the "
         "native order and are compared in order. Its learner statistics and held-out predictions are recorded, "
         "not compared."),
    ),
    ("octave", "dag_single_holdout_refit_predict"): (
        "GNU Octave DAG-ML SDK holdout",
        ("octave_methods_fold_set computes the single split with Methods n4m.procedure and DAG-ML signs it as a "
         "precomputed fold set. dag-ml-cli runs FIT_CV on that one fold with one fixed candidate, REFIT on the training "
         "rows only, and a fresh target-free worker predicts the held-out rows. The signed train and validation IDs are "
         "compared in order. Its held-out statistics and predictions are recorded, not compared."),
    ),
}
# Display language and release-matrix binding route of each host language; a Core Rust run names its linkage.
FOLD_BINDINGS = {"r": ("R", "r"), "python": ("Python", "python"), "javascript": ("JavaScript", "js_wasm"),
                 "rust": ("Rust", None), "octave": ("Octave", "octave")}
FOLD_REFERENCE_PACKAGES = {"prospectr": "prospectr", "twinning": "twinning", "scikit-learn": "scikit-learn",
                           "scipy": "SciPy", "numpy": "NumPy"}


def verify_fold_case(directory, method: str, case: dict, sdk, node, controls=(), replays=()) -> dict:
    """Verify every fold route of one splitter case against the owner Python SDK run."""
    label = f"{method}/{case['id']}"
    _require(not controls and not replays, f"{label}: fold cases take no separate controls or replays")
    runs, records = read_runs(directory, method, case, sdk, node)
    dataset = _one_dataset(label, records)
    _require(set(runs) == set(records), f"{label}: every fold route must be a sealed SDK run")
    routes = [row["route"] for row in case["comparisons"]]
    owners = set(records) - set(routes)
    _require(len(owners) == 1 and len(set(routes)) == len(routes) and set(routes) <= set(records),
             f"{label}: each route needs exactly one comparison with one owner run")
    (owner,) = owners
    owner_record = records[owner]
    owner_step = owner_record["recipe"]["pipeline"][0]
    _require(runs[owner]["role"] == "binding" and owner_record["run"]["runtime"]["sdk"] == "nirs4all"
             and owner_step["operator"].startswith("n4m.roles."), f"{label}: the owner must be the Python SDK")
    _require(sum(run["role"] == "reference" for run in runs.values()) == 1, f"{label}: expected one reference")
    scopes = {(record["recipe"]["profile"], record["recipe"]["comparison_scope"]) for record in records.values()}
    _require(scopes == {(FOLD_PROFILE, "matched")}, f"{label}: fold routes must share the matched profile")
    _require(all(record["run"]["runtime"]["leakage_audit"]["passed"] for record in records.values()),
             f"{label}: a recorded leakage audit failed")
    for row in case["comparisons"]:
        run = runs[row["route"]]
        record = records[row["route"]]
        # The DAG-ML CV workflow name belongs to the R SDK (membership only) and to the GNU Octave SDK (in order).
        language = record["recipe"]["language"].lower()
        _require((run["id"] == "r-sdk-dag-cv") == membership_only(record)
                 and (record["recipe"]["pipeline"][0].get("workflow") not in MEMBERSHIP_ONLY_WORKFLOWS
                      or language in {"r", "octave"}),
                 f"{label}: the membership-only DAG route must be the R SDK's archived DAG-ML CV workflow")
        # A Core Rust or GNU Octave SDK run is one of the registered host routes, audited against the owner run.
        sdk_host = FOLD_SDK_HOSTS.get(row["route"])
        _require((sdk_host is not None) == (record["recipe"]["language"].lower() in {"rust", "octave"}),
                 f"{label}/{row['route']}: a Rust or Octave fold route must be a registered SDK host route")
        if sdk_host is not None:
            verify_fold_host(label, sdk_host, run, record, owner_record, method)
        observed = fold_comparison(run, {"outputs": owner_record["result"]["outputs"]},
                                   {"outputs": record["result"]["outputs"], "runtime": record["run"]["runtime"]})
        _require(observed == row, f"{label}/{row['route']}: recorded fold comparison differs from the archives")
    return {"type": "folds", "case": case, "runs": runs, "records": records, "owner": owner,
            "dataset_sha256": dataset, "hosts": [], "replays": []}


def project_fold_case(verified: dict, method: str, identifier: str, hardware=None) -> tuple[dict, dict]:
    """Project a verified splitter case into the existing fold-membership catalog case."""
    case, runs, records, owner = verified["case"], verified["runs"], verified["records"], verified["owner"]
    folder = f"{method}/{identifier}"
    owner_record = records[owner]
    native = _owner_operand(owner_record, owner_record["recipe"]["pipeline"][0]["operator"],
                            verified["dataset_sha256"])
    (reference_row,) = (row for row in case["comparisons"] if runs[row["route"]]["role"] == "reference")
    reference_id = reference_row["route"]
    runtime = records[reference_id]["run"]["runtime"]
    versions = runtime["reference_versions"]
    package = next(key for key in FOLD_REFERENCE_PACKAGES if key in versions)
    kind = runtime["reference_kind"].replace("_", " ")
    reference = {
        "name": FOLD_REFERENCE_PACKAGES[package], "symbol": records[reference_id]["recipe"]["pipeline"][0]["operator"],
        "version": versions[package], "language": "R" if "R" in versions else "Python", "status": "measured",
        "note": f"Reference kind: {kind} · profile {runtime['reference_profile']} · {_python_note(runtime)}",
    }
    check = "pass" if reference_row["passed"] else "fail"
    native.update(referenceCheck=check, referenceDelta={
        "metric": "Different fold memberships", "value": reference_row["membership_differences"], "tolerance": 0})
    native["note"] += f" · Reference order differences (not required): {reference_row['order_differences']}"
    variants, links = [], []
    # The table and the release matrix present the first row of a binding route. The membership-only
    # DAG-ML fold set therefore comes after the routes that also reproduce the owner order.
    for row in sorted(case["comparisons"], key=lambda row: not row["order_required"]):
        if row["route"] == reference_id:
            continue
        record = records[row["route"]]
        step, run_runtime = record["recipe"]["pipeline"][0], record["run"]["runtime"]
        language = record["recipe"]["language"].lower()
        name, scope = FOLD_HOSTS[(language, step["workflow"])]
        linkage = step.get("methods_runtime_linkage", "")
        name = name.replace("{linkage}", linkage)
        ordered = row["order_required"]
        delta = ({"metric": "Different fold ranks vs Python SDK", "value": row["order_differences"], "tolerance": 0}
                 if ordered else
                 {"metric": "Different fold memberships vs Python SDK", "value": row["membership_differences"],
                  "tolerance": 0})
        display, binding_route = FOLD_BINDINGS[language]
        binding_route = binding_route or f"{language}_{linkage}"
        host = {"r": _r_note, "javascript": _js_note, "rust": _rust_note, "octave": _octave_note}.get(
            language, lambda runtime: (
                f"{_python_note(runtime)} · Methods library sha256 {runtime['native_library_sha256'][:12]}"))(run_runtime)
        observed = run_runtime.get("observations", {})
        if isinstance(observed, dict) and observed.get("split_kind"):
            scope += f" Recorded DAG fold set {observed['fold_set_id']} ({observed['split_kind']})."
        elif language == "rust":
            scope += f" Recorded DAG fold set {observed['fold_set_id']} ({observed['partition_mode']})."
        variants.append({
            "name": name, "symbol": step["operator"],
            "version": run_runtime.get("n4m_r_version", run_runtime.get("methods_version")),
            "language": display, "implementationType": "binding",
            "bindingRoute": binding_route, "status": "measured", "nativeCheck": "pass" if row["passed"] else "fail",
            "nativeDelta": delta, "note": f"{host} · {scope}",
        })
        links.append((row["route"], variants[-1]))
    outputs = owner_record["result"]["outputs"]
    shape = f"{len(owner_record['dataset']['fit']['sample_ids'])} candidates · {len(outputs)} fold{'s' * (len(outputs) != 1)}"
    scenario = {
        "id": identifier, "label": f"{case['id']} · {shape}", "comparisonProtocol": FOLD_PROTOCOL,
        "status": check, "native": native, "reference": reference, "libraries": [], "variants": variants,
        "basisNote": ("Every route split the same Core-verified calibration cohort. Fold membership is compared "
                      "by sample ID. Methods host routes must also reproduce the owner order; the reference and "
                      "the DAG-ML fold contract are compared by membership. Recorded leakage audits pass for every run."),
    }
    item = {
        "id": identifier, "label": scenario["label"], "kind": "folds", "language": "Python",
        "comparison": {"metric": "Different fold memberships", "value": reference_row["membership_differences"],
                       "status": check},
        "orderDifferences": reference_row["order_differences"], "exploratory": False, "tolerance": 0,
        "native": f"{folder}/{owner}.n4a", "reference": f"{folder}/{reference_id}.n4a",
        "matchedReceipt": f"{folder}/matched-receipt.json", "variantArchives": _archive_links(folder, links),
    }
    if identifier != case["id"]:
        item["archiveScenario"] = case["id"]
    return scenario, item


# Generated calibration rows (training-only augmentation)


def _generated_output(label: str, record: dict) -> dict:
    """Check that each generated row inherits the identity and target of one calibration row."""
    (output,) = record["result"]["outputs"]
    fit = record["dataset"]["fit"]
    indices = output["origin_sample_indices"]
    _require(output["name"] == "spectra" and output["partition"] == GENERATED
             and len(output["origin_ids"]) == len(output["sample_ids"]) == len(indices)
             and sorted(output["origin_ids"]) == sorted(fit["sample_ids"])
             and all(type(index) is int and 0 <= index < len(fit["sample_ids"]) for index in indices)
             and output["origin_ids"] == [fit["sample_ids"][index] for index in indices]
             and output["y"] == [fit["y"][index] for index in indices],
             f"{label}: invalid generated calibration origins")
    return output


def _reference_comparison(owner: dict, reference: dict, recorded: dict, label: str) -> dict:
    for key in ("partition", "origin_ids", "origin_sample_indices", "y"):
        _require(owner[key] == reference[key], f"{label}: generated output {key} differs")
    return compare(owner, reference, recorded["comparison"], recorded["atol"], record_failure=True)


def verify_generated_case(directory, method: str, case: dict, sdk, node, controls=(), replays=()) -> dict:
    """Verify the owner, reference and alternate-host rows of one training-only augmentation case."""
    label = f"{method}/{case['id']}"
    _require(not replays, f"{label}: generated-row cases take no WASM replays")
    runs, records = read_runs(directory, method, case, sdk, node)
    dataset = _one_dataset(label, records)
    _require(set(runs) == set(records), f"{label}: every generated-row route must be a sealed SDK run")
    reference_rows = [row for row in case["comparisons"] if "route" not in row]
    route_rows = [row for row in case["comparisons"] if "route" in row]
    references = [run_id for run_id, run in runs.items() if run["role"] == "reference"]
    owners = set(records) - set(references) - {row["route"] for row in route_rows}
    _require(len(reference_rows) == len(references) == len(owners) == 1
             and len({row["route"] for row in route_rows}) == len(route_rows),
             f"{label}: expected one owner, one reference and one comparison per alternate host")
    (owner,), (reference,) = owners, references
    _require(records[owner]["run"]["runtime"]["sdk"] == "nirs4all" and runs[owner]["role"] == "binding",
             f"{label}: the owner must be the Python SDK")
    owner_output = _generated_output(label, records[owner])
    reference_output = _generated_output(label, records[reference])
    (recorded,) = reference_rows
    observed = _reference_comparison(owner_output, reference_output, recorded, label)
    _require(observed == recorded, f"{label}: recorded reference comparison differs from the archives")
    dataset_member = records[owner]["dataset"]
    for row in route_rows:
        record = records[row["route"]]
        (output,) = record["result"]["outputs"]
        runtime = record["run"]["runtime"]
        audit = fit_scope_audit(dataset_member, output, runtime["observations"])
        _require(audit == runtime["fit_scope_audit"], f"{label}/{row['route']}: recorded fit-scope audit differs")
        expected = {**matched_comparison(owner_output, output), "fit_scope_audit": audit["passed"]}
        _require(expected == row, f"{label}/{row['route']}: recorded host comparison differs from the archives")
    verified_controls = []
    for folder, control in controls:
        control_runs, control_records = read_runs(folder, method, control, sdk, node)
        _require(control["id"] == case["id"] and _one_dataset(label, control_records) == dataset
                 and not set(control_runs) & set(runs) and set(control_runs) == set(control_records),
                 f"{label}: fold-scope control must reuse the case dataset with its own sealed runs")
        for row in control["comparisons"]:
            record = control_records[row["route"]]
            node_recipe = record["recipe"]["pipeline"][0]
            observations = record["run"]["runtime"]["observations"]
            _require(node_recipe["workflow"] in MEMBERSHIP_ONLY_WORKFLOWS
                     and record["result"]["outputs"] == [dag_output(dataset_member, observations)],
                     f"{label}: fold-scope control must be the archived DAG-ML CV output")
            audit = dag_audit(dataset_member, node_recipe, observations)
            expected = {"name": row["name"], "route": row["route"], "atol": 0.0, **audit,
                        "status": "pass" if audit["passed"] else "fail"}
            _require(audit == record["run"]["runtime"]["fit_scope_audit"] and expected == row,
                     f"{label}: recorded fold-scope audit differs from the archived observations")
        verified_controls.append({"case": control, "runs": control_runs, "records": control_records})
    return {"type": "generated", "case": case, "runs": runs, "records": records, "owner": owner,
            "reference": reference, "dataset_sha256": dataset, "hosts": verified_controls, "replays": []}


def project_generated_case(verified: dict, method: str, identifier: str, hardware=None) -> tuple[dict, dict]:
    """Project a verified augmentation case into the existing generated-calibration catalog case."""
    case, records = verified["case"], verified["records"]
    owner, reference_id = verified["owner"], verified["reference"]
    folder = f"{method}/{identifier}"
    owner_step = next(step for step in records[owner]["recipe"]["pipeline"] if step["id"] == "augmenter")
    native = _owner_operand(records[owner], owner_step["operator"], verified["dataset_sha256"])
    reference_record = records[reference_id]
    runtime = reference_record["run"]["runtime"]
    symbol = next(step for step in reference_record["recipe"]["pipeline"] if step["id"] == "augmenter")["operator"]
    package, version = (("NumPy and SciPy", f"{runtime['numpy']} / {runtime['scipy']}") if "scipy" in runtime
                        else ("NumPy", runtime["numpy"]))
    reference = {"name": package, "symbol": symbol, "version": version, "language": "Python",
                 "status": "measured", "note": f"Independent seeded equation · {_python_note(runtime)}"}
    (primary,) = (row for row in case["comparisons"] if "route" not in row)
    check = primary["status"]
    native.update(referenceCheck=check, referenceDelta={
        "metric": "Max absolute spectral difference", "value": primary["max_abs_error"], "tolerance": primary["atol"]})
    variants, links = [], []
    for row in case["comparisons"]:
        if "route" not in row:
            continue
        record = records[row["route"]]
        step, host = record["recipe"]["pipeline"][0], record["run"]["runtime"]
        _require(record["recipe"]["language"] == "r" and step["workflow"] == "fit_predict",
                 f"{method}/{case['id']}: no generated-row host profile for {row['route']}")
        variants.append({
            "name": "R SDK training-only augmentation", "symbol": step["operator"], "version": host["n4m_r_version"],
            "language": "R", "implementationType": "binding", "bindingRoute": "r", "status": "measured",
            "nativeCheck": row["status"],
            "nativeDelta": {"metric": "Binary32 storage differences vs Python SDK",
                            "value": row["binary32_differences"], "tolerance": 0},
            "note": (f"{_r_note(host)} · The learner rows are binary64; rounded to the Python SDK binary32 "
                     f"storage they match by origin, target and axis (largest binary64 difference "
                     f"{row['max_abs_error_float64_vs_binary32']:.2g}). The archived fit-scope audit passes: "
                     "the learner saw the calibration rows in order and held-out rows were unchanged."),
        })
        links.append((row["route"], variants[-1]))
    controls, operands = [], []
    for control in verified["hosts"]:
        for run_id, run in control["runs"].items():
            operands.append({"id": run_id, "role": run["role"], "archive": f"{folder}/{run_id}.n4a",
                             "workflow": control["records"][run_id]["recipe"]["pipeline"][0]["workflow"]})
        controls += control["case"]["comparisons"]
    if controls:
        passed = sum(row["status"] == "pass" for row in controls)
        native["note"] += f" · Separate fold-scope controls {passed}/{len(controls)} pass"
    output = records[owner]["result"]["outputs"][0]
    scenario = {
        "id": identifier, "label": f"{case['id']} · {output['shape'][0]} generated rows × {output['shape'][1]}",
        "comparisonProtocol": GENERATED_PROTOCOL, "status": check, "native": native, "reference": reference,
        "libraries": [], "variants": variants,
        "basisNote": ("Every route augmented the same Core-verified calibration rows; held-out rows are not "
                      "augmented. Rows are compared by origin ID and inherited target. Alternate hosts are "
                      "compared at the Python SDK binary32 storage. The DAG-ML fold-scope control is recomputed "
                      "from its archived observations and stays separate from the host rows."),
    }
    item = {
        "id": identifier, "label": scenario["label"], "kind": "spectra", "language": "Python",
        "comparison": {"metric": "Max absolute spectral difference", "value": primary["max_abs_error"],
                       "status": check},
        "exploratory": False, "tolerance": primary["atol"], "partition": GENERATED,
        "native": f"{folder}/{owner}.n4a", "reference": f"{folder}/{reference_id}.n4a",
        "matchedReceipt": f"{folder}/matched-receipt.json", "variantArchives": _archive_links(folder, links),
    }
    if controls:
        item["directControls"] = {"operands": operands, "comparisons": controls}
    if identifier != case["id"]:
        item["archiveScenario"] = case["id"]
    return scenario, item


def is_generated_control(case: dict) -> bool:
    """A fold-scope receipt has no reference run; it attaches to the matched case of the same ID."""
    return all(run["role"] != "reference" for run in case["runs"])


TYPED_CASES = {
    "folds": (verify_fold_case, project_fold_case),
    "generated": (verify_generated_case, project_generated_case),
    "classification": (verify_classification_case, project_classification_case),
}
