# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run typed Methods diagnostics through the nirs4all R SDK on sealed Python inputs.

The cohort reads the Core-sealed Python SDK diagnostic evidence of
``run_diagnostic_qualification`` (the ``initial``, ``extended`` and
``supplemental`` suites). For
each case whose operation has a typed n4m R API, it replays the archived
dataset through the R SDK:

* ``r-sdk-binding`` (binding): ``nirs4all::nirs4all_fit`` runs a pipeline whose
  learner is a qualification ``nirs4all_controller``. The SDK validates and
  delivers the sample-aligned rows (and the held-out rows through
  ``nirs4all_predict`` for operations with an evaluation role). The controller
  computes the diagnostic from those rows with the typed n4m R API and keeps no
  fitted state.
* ``r-sdk-reference`` (reference), for operations with a base R oracle: the same
  SDK pipeline with an independent ``stats``/base R implementation.

For PLS-Cox, ``--survival-preview`` reuses the saved calibration and evaluation
partitions. The R role recipe passes both survival target columns to Methods
and records one linear-risk prediction per held-out sample.

The runner checks that the controller received exactly the archived rows,
sample identities, feature axis and SDK target. It types the R values with the
Python field layout (``sdk_diagnostic_profiles.unpack`` and the same integer
fields), then compares them with the sealed Python SDK binding output (same
compiled library, other host), the sealed Python SDK independent reference and,
when present, the R reference. Core seals the R runs; ``--replay`` reruns each
R archive in a fresh R process and requires identical typed outputs.

Operations whose operands the R SDK cannot carry, or that have no typed R
API, are listed with their category in ``route-scope.json``. Live SDK refusals
(for example non-finite matrices) are recorded rather than archived, with a
direct binding probe (outside the SDK) on the same rows. The
optional fANOVA and mixed-effects backends are probed through their public R
entry points on the same library.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import zipfile
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding import sdk_diagnostic_profiles
from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements
from benchmarks.cross_binding.diagnostics_live_evidence import (
    INTEGER_FIELDS as PREFLIGHT_INTEGER_FIELDS,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_diagnostic_outputs,
    diagnostic_fields,
    read_archive,
    write_json,
)

PROFILE = "r-sdk-diagnostics-v1"
SCOPE = (
    "R SDK nirs4all_fit/nirs4all_predict with a qualification nirs4all_controller "
    "learner (local R host; not DAG-ML execution)"
)
DRIVER = Path(__file__).with_name("run_r_diagnostic_cohort.R")
SUPPLEMENTS = Path(__file__).with_name("run_r_diagnostic_supplements.R")
SUITES = ("initial", "extended", "supplemental")
BINDING = "Methods R binding (n4m)"
ROLE_FIT = "nirs4all::nirs4all_fit_role_recipe"
ROLE_SCOPE = "R SDK role recipe fit and held-out predict"
CONTROLLER_TIMING = "One nirs4all_fit (and nirs4all_predict) call through the qualification controller"

# Operations routed through the R SDK: SDK target source and the independent
# base R reference, when one exists. ``target`` sends a per-sample target
# through the SDK ``y``; ``row_index`` is the SDK's required placeholder target.
ROUTED: dict[str, tuple[str, str | None]] = {
    supplements.COX: ("fit_y", None),
    "diagnostics.bh_adjust": ("row_index", 'stats::p.adjust(method = "BH")'),
    "diagnostics.holm_adjust": ("row_index", 'stats::p.adjust(method = "holm")'),
    "diagnostics.regression_scores": (
        "target",
        "base R RMSE, MAE and unmodified R^2",
    ),
    "diagnostics.regression_metrics": ("target", None),
    "model_selection.ranking": (
        "row_index",
        "base R row ranks + stats::friedman.test",
    ),
    "model_selection.relative_gain": ("row_index", None),
    "diagnostics.group_means": ("row_index", "base R rowsum and tabulate"),
    "diagnostics.variance_components": (
        "row_index",
        "base R balanced one-way ANOVA + stats::qchisq",
    ),
    "diagnostics.correlation_test": ("target", None),
    "diagnostics.linear_sum_assignment": ("row_index", None),
    "diagnostics.energy_distance": ("row_index", None),
    "diagnostics.permdisp": ("row_index", None),
    "diagnostics.permanova": ("row_index", None),
    "diagnostics.pca_monitor": ("row_index", None),
    "diagnostics.explain.linear_shap": ("row_index", None),
    "diagnostics.local_density": ("row_index", None),
    "diagnostics.pca_reference_qc": ("row_index", None),
    "diagnostics.spectral_events_qc": ("row_index", None),
    "diagnostics.spectral_noise_proxy": ("row_index", None),
    "diagnostics.spectral_population_events_qc": ("row_index", None),
    "diagnostics.spectral_reference_qc": ("row_index", None),
    "diagnostics.approximate_press": ("target", None),
    "diagnostics.model_selection": ("row_index", None),
    "diagnostics.pls_diagnostics": ("target", None),
    "diagnostics.pls_monitoring": ("target", None),
    "utilities.hotelling_t2": ("row_index", None),
    "utilities.q_residuals": ("row_index", None),
    "utilities.transfer_metrics": ("row_index", None),
    "utilities.ragged_summary": ("row_index", None),
    "utilities.moments": ("row_index", None),
    "utilities.sweep": ("target", None),
    # Initial suite (preflight protocol and Tree SHAP).
    "summary": ("row_index", None),
    "repeatability": ("row_index", None),
    "noise_proxy": ("row_index", None),
    "grouped_snv": ("row_index", None),
    "neighbors_and_contrast": ("row_index", None),
    "tolerance_pairs": ("row_index", None),
    "factor_association": ("row_index", None),
    "pca_resolved": ("row_index", None),
    "tree_shap": ("fit_y", None),
    "fanova": ("fit_y", None),
    "mixed": ("fit_y", None),
    # Supplemental suite (sdk_diagnostic_supplements field layout).
    supplements.AOM_SCORES: (
        "fit_y",
        (
            "base R fold-local centered ridge on the identity and zero-padded central "
            "difference chains"
        ),
    ),
    supplements.AOM_RIDGE_GRID: (
        "row_index",
        "base R population column variance sum times 10^seq(-6, 6, length.out = 50)",
    ),
    supplements.SHAP: (
        "row_index",
        (
            "base R exhaustive interventional Shapley enumeration over the background "
            "with the declared predictor"
        ),
    ),
    supplements.HDBSCAN: ("row_index", None),
    supplements.NORMALIZE: (
        "row_index",
        (
            "base R quotient with the documented n4m domain (finite nonnegative loss, "
            "finite positive baseline, finite ratio)"
        ),
    ),
    supplements.QUANTILES: (
        "row_index",
        "base R finite-column min/max and stats::quantile(type = 7)",
    ),
    supplements.SIGNAL: ("row_index", None),
}
PARAMETER_ONLY = (
    "parameter_only_operands",
    (
        "The operands are recipe parameters and the SDK data block is a row-position "
        "placeholder, so an R controller would not receive them through the SDK."
    ),
)
# Archived cases not routed, by category.
EXCLUDED: dict[tuple[str, str | None], tuple[str, str]] = {
    ("diagnostics.adjusted_rand_index", None): (
        "host_value_range",
        "Labels are signed 64-bit parameters (-2^63 and 2^63-1); n4m R takes double "
        "label vectors, which cannot hold 2^63-1 exactly. "
        + PARAMETER_ONLY[1],
    ),
    ("diagnostics.cluster_jaccard_matrix", None): PARAMETER_ONLY,
    ("diagnostics.factor_association_exact", None): PARAMETER_ONLY,
    ("utilities.moments", "noncontiguous"): (
        "unavailable_owner_action",
        "The n4m R utilities.moments procedure takes no row_indices parameter.",
    ),
}


# ---- typed values ------------------------------------------------------------


def tensor(value, *, input_data: bool = False) -> dict:
    """Encode one typed dense field exactly as run_diagnostic_qualification does."""
    array = np.asarray(value)
    flat = array.ravel().tolist()
    if array.dtype.kind == "f":
        if not input_data and np.isinf(array).any():
            raise ValueError("Infinite diagnostic array")
        flat = [
            None if np.isnan(item) else str(item) if np.isinf(item) else item
            for item in flat
        ]
    return {"dtype": array.dtype.name, "shape": list(array.shape), "values": flat}


def decode_tensor(field: dict) -> np.ndarray:
    values = [
        np.nan if value is None else float(value) if isinstance(value, str) else value
        for value in field["values"]
    ]
    return np.asarray(values, dtype=field["dtype"]).reshape(field["shape"])


def r_values(values: list) -> np.ndarray:
    """Decode the R driver's JSON numbers: null is NaN; "inf", "-inf", "-0.0" tokens."""
    return np.asarray(
        [np.nan if v is None else float(v) if isinstance(v, str) else v for v in values],
        dtype=np.float64,
    )


def typed_output(suite: str, entry: str, label: str, raw: dict, tolerance: dict | None = None) -> dict:
    """Type the R values with the Python SDK field layout and integer fields."""
    extra = {}
    if suite == "extended":
        profile = sdk_diagnostic_profiles.profiles()[entry, label]
        unpacked = sdk_diagnostic_profiles.unpack(profile, r_values(raw["packed"]))
        integer_fields = sdk_diagnostic_profiles.INTEGER_FIELDS
        extra["comparison_tolerance"] = profile.tolerance
    else:
        unpacked = {
            key: r_values(field["values"]).reshape(field["shape"])
            for key, field in raw["fields"].items()
        }
        integer_fields = PREFLIGHT_INTEGER_FIELDS
        if suite == "supplemental":
            integer_fields = supplements.INTEGER_FIELDS
            extra["comparison_tolerance"] = supplements.profiles()[entry, label].tolerance
        if entry == supplements.COX:
            extra["comparison_tolerance"] = tolerance
            extra["field_sample_ids"] = {"linear_risk": raw["observations"]["predict_ids"]}
    fields = {}
    for key, value in unpacked.items():
        array = np.asarray(value, dtype=np.float64)
        if key in integer_fields:
            integers = array.astype(np.int64)
            np.testing.assert_array_equal(array, integers, err_msg=key)
            array = integers
        # HDBSCAN lambdas may be infinite, as in run_diagnostic_qualification.
        fields[key] = tensor(array, input_data=entry == supplements.HDBSCAN)
    return {
        "name": "diagnostic",
        "kind": "diagnostic_fields",
        "operation": entry,
        "fields": fields,
        **extra,
    }


def fingerprint(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


# ---- SDK input audit ----------------------------------------------------------


def sdk_target(inputs: dict, source: str) -> np.ndarray:
    rows = len(inputs["fit"]["sample_ids"])
    if source == "target":
        return decode_tensor(inputs["auxiliary"]["target"]).astype(np.float64)
    if source == "fit_y":
        return decode_tensor(inputs["fit"]["y"]).astype(np.float64)
    return np.arange(rows, dtype=np.float64)


def same_bits(observed: list, expected: np.ndarray) -> bool:
    actual = np.asarray(
        [r_values(row) if isinstance(row, list) else r_values([row])[0] for row in observed],
        dtype=np.float64,
    )
    return actual.shape == expected.shape and actual.tobytes() == np.ascontiguousarray(
        expected, dtype=np.float64
    ).tobytes()


def effective_input_audit(inputs: dict, source: str, observations: dict) -> dict:
    """The controller received the archived rows, identities, axis and target exactly."""
    checks, digests = {}, {}
    for role, prefix in (("fit", "fit"), ("evaluate", "predict")):
        if role not in inputs:
            continue
        block = inputs[role]
        x = decode_tensor(block["x"]).astype(np.float64)
        x = x.reshape(len(x), -1)
        checks[f"{role}_identities_in_order"] = (
            observations[f"{prefix}_ids"] == block["sample_ids"]
        )
        checks[f"{role}_feature_axis_is_column_index"] = observations[
            f"{prefix}_feature_names"
        ] == [str(index) for index in range(x.shape[1])]
        checks[f"{role}_rows_bitwise_equal"] = same_bits(observations[f"{prefix}_x"], x)
        digests[f"{role}_x"] = fingerprint(x)
    target = sdk_target(inputs, source)
    checks["sdk_target_bitwise_equal"] = same_bits(observations["fit_y"], target)
    checks["no_fitted_state_retained"] = observations["fitted_state_retained"] is False
    digests["sdk_y"] = fingerprint(target)
    return {
        **checks,
        "sdk_target_source": source,
        "passed": all(checks.values()),
        "effective_input_raw_f64le_sha256": digests,
    }


# ---- comparisons --------------------------------------------------------------


def bitwise_identical(left: dict, right: dict) -> bool:
    a, b = diagnostic_fields(left), diagnostic_fields(right)
    return a.keys() == b.keys() and all(
        a[key].dtype == b[key].dtype and np.array_equal(a[key], b[key], equal_nan=True)
        for key in a
    )


def comparison(left: dict, right: dict, kind: str, left_id: str, right_id: str,
               right_archive: dict | None = None) -> list[dict]:
    """Declared-tolerance field comparison plus an exact-identity flag."""
    a, b = diagnostic_fields(left), diagnostic_fields(right)
    layout = {key: (value.dtype.name, value.shape) for key, value in a.items()}
    expected = {key: (value.dtype.name, value.shape) for key, value in b.items()}
    if layout != expected:
        raise ValueError(f"{left_id} vs {right_id}: field layout {layout} != {expected}")
    exact = bitwise_identical(left, right)
    # Binding against binding: a sampled SHAP run has a nonzero standard error.
    sampled = kind.endswith("_vs_python_sdk_binding") and "attribution_standard_error" in b
    edges = same_seed_edges(left, right) if sampled else compare_diagnostic_outputs(left, right)
    provenance = {}
    if right_archive is not None:
        provenance = {
            "right_archive": right_archive["path"],
            "right_archive_sha256": right_archive["sha256"],
        }
    return [
        {
            **edge,
            "left": left_id,
            "right": right_id,
            "comparison_kind": kind,
            "bitwise_identical_outputs": exact,
            **provenance,
        }
        for edge in edges
    ]


def same_seed_edges(left: dict, right: dict) -> list[dict]:
    """Two sampled SHAP runs of one library and seed: every field, standard error included.

    compare_diagnostic_outputs checks a sampled run against an exact reference
    (zero standard error on the right), so it does not apply between two bindings.
    """
    a, b = diagnostic_fields(left), diagnostic_fields(right)
    tolerance = left["comparison_tolerance"]
    if tolerance != right.get("comparison_tolerance") or tolerance.get("field_overrides"):
        raise ValueError("Compared sampled diagnostics have different tolerances")
    thresholds = {key: tolerance[key] for key in ("atol", "rtol")}
    return [
        {
            "metric": "same_seed_elementwise_allclose",
            "field": field,
            **thresholds,
            "max_absolute_error": float(np.abs(a[field] - b[field]).max(initial=0)),
            "status": "pass" if np.allclose(a[field], b[field], **thresholds) else "divergence",
        }
        for field in sorted(a)
    ]


# ---- R driver -----------------------------------------------------------------


def run_r(settings: dict, plan: dict) -> dict:
    with TemporaryDirectory(prefix="r-diagnostic-cohort-") as directory:
        path = Path(directory) / "plan.json"
        write_json(path, plan)
        output = subprocess.check_output(
            [settings["rscript"], "--vanilla", str(DRIVER), str(path)],
            text=True,
            env=settings["env"],
        )
    return json.loads(output)


def r_settings(args: argparse.Namespace) -> dict:
    env = os.environ | {
        "LD_PRELOAD": str(args.native_library),
        "R_LIBS": args.r_libs,
        "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(args.native_library),
    }
    return {
        "rscript": args.rscript,
        "env": env,
        "provenance": {
            "r_sdk_revision": args.r_sdk_revision,
            "r_libs": args.r_libs,
            "r_driver_sha256": hashlib.sha256(DRIVER.read_bytes()).hexdigest(),
            "r_supplements_sha256": hashlib.sha256(SUPPLEMENTS.read_bytes()).hexdigest(),
            "qualification_source_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "scope": SCOPE,
        },
    }


def r_recipe(suite: str, node: dict, role: str) -> dict:
    entry = node["entry"]
    source, reference = ROUTED[entry]
    role_fit = entry == supplements.COX
    allows_missing = (suite == "initial" and entry == "summary") or entry in {
        "utilities.finite_column_quantiles",
        "utilities.signal_type_detector",
    }
    allows_infinite = entry in {
        "diagnostics.linear_sum_assignment",
        "utilities.finite_column_quantiles",
    }
    return {
        "language": "R",
        "profile": PROFILE,
        "engine": "nirs4all_fit",
        "scope": ROLE_SCOPE if role_fit else SCOPE,
        "pipeline": [
            {
                "id": "diagnostic",
                "kind": "operator",
                "operator": f"n4m:{entry}" if role_fit else "nirs4all::nirs4all_controller(qualification_diagnostic)",
                "implementation": BINDING if role == "binding" else reference,
                "role": role,
                "suite": suite,
                "entry": entry,
                "label": node["label"],
                "parameters": node["parameters"],
                "sdk_y": source,
                **({"comparison_tolerance": node["comparison_tolerance"]} if role_fit else {}),
                **({"allow_missing": True} if allows_missing else {}),
                **({"allow_infinite": True} if allows_infinite else {}),
            }
        ],
    }


# ---- Python evidence ----------------------------------------------------------


def excluded(entry: str, label: str) -> tuple[str, str] | None:
    return EXCLUDED.get((entry, label)) or EXCLUDED.get((entry, None))


def evidence_cases(evidence: Path):
    """Yield every sealed Python case with its archive paths, in a stable order."""
    for suite in SUITES:
        for index in sorted((evidence / suite).glob("*/comparison-index.json")):
            receipt = json.loads(index.read_text())
            method = receipt["method_id"]
            for case in sorted(receipt["cases"], key=lambda item: item["id"]):
                runs = {run["id"]: run for run in case["runs"]}
                yield suite, method, case["id"], {
                    role: index.parent / runs[f"python-{role}"]["archive"]
                    for role in ("binding", "reference")
                }


def survival_preview_cases(preview: Path):
    """Use the verified binding and reference archives of the same PLS-Cox scenarios."""
    catalog = json.loads((preview / "index.json").read_bytes())
    for case in catalog[supplements.COX]["cases"]:
        yield "survival", supplements.COX, case["id"], {
            "binding": preview / case["native"], "reference": preview / case["reference"],
        }


def read_verified(path: Path, core: Path, node: str) -> dict:
    """Read an archive through Core and take its dataset from the verified member bytes.

    Core's JavaScript reader returns JSON numbers re-serialized, which turns
    float 1.0 into 1 and -0.0 into 0. The stored dataset member is used instead
    once its SHA-256 matches the digest Core verified.
    """
    record = read_archive(path, core, node)
    with zipfile.ZipFile(path) as archive:
        data = archive.read("dataset.json")
    if hashlib.sha256(data).hexdigest() != record["datasetSha256"]:
        raise ValueError(f"{path}: dataset member differs from the Core-verified digest")
    return {**record, "dataset": json.loads(data)}


def member_sha256(value) -> str:
    """SHA-256 of a record as collect() writes it (pipeline_qualification.write_json)."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_case(suite, method, case_id, archives, core: Path, node: str) -> dict:
    records = {role: read_verified(path, core, node) for role, path in archives.items()}
    binding, reference = records["binding"], records["reference"]
    if binding["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{method}/{case_id}: Python runs hold different datasets")
    (python_node,) = binding["recipe"]["pipeline"]
    if method == supplements.COX:
        python_node = {**python_node, "comparison_tolerance": binding["result"]["outputs"][0]["comparison_tolerance"]}
    inputs = binding["dataset"]
    if member_sha256(inputs) != binding["datasetSha256"]:
        raise ValueError(f"{method}/{case_id}: the sealed R dataset would differ")
    return {
        "suite": suite,
        "method": method,
        "case": case_id,
        "node": python_node,
        "inputs": inputs,
        "dataset_sha256": binding["datasetSha256"],
        "python": {
            role: {
                "output": record["result"]["outputs"][0],
                "runtime": record["run"]["runtime"],
                "implementation": record["recipe"]["pipeline"][0]["implementation"],
                "archive": {
                    "path": str(archives[role]),
                    "sha256": record["sha256"],
                },
            }
            for role, record in records.items()
        },
    }


# ---- experiment ---------------------------------------------------------------


def r_run_record(route: dict, run: dict, settings: dict, output: dict, audit: dict,
                 item: dict) -> dict:
    binding = item["python"]["binding"]
    scope = route["recipe"]["scope"]
    return {
        "id": route["id"],
        "mode": "in-n4a",
        "role": route["recipe"]["pipeline"][0]["role"],
        "recipe": route["recipe"],
        "outputs": [output],
        "runtime": {
            **run["runtime"],
            **settings["provenance"],
            "dataset_sha256": item["dataset_sha256"],
            "effective_input_raw_f64le_sha256": audit.pop(
                "effective_input_raw_f64le_sha256"
            ),
            "effective_input_audit": audit,
            "matched_python_sdk": {
                "binding_archive_sha256": binding["archive"]["sha256"],
                "reference_archive_sha256": item["python"]["reference"]["archive"][
                    "sha256"
                ],
                "methods_revision": binding["runtime"]["methods_revision"],
                "methods_library_sha256": binding["runtime"]["methods_library_sha256"],
                "python_sdk_version": binding["runtime"]["sdk_version"],
            },
            "scope": scope,
            "timing_scope": ROLE_SCOPE if scope == ROLE_SCOPE else CONTROLLER_TIMING,
        },
        "metrics": {"elapsed_ms": run["runtime"]["elapsed_ms"]},
    }


def plan_routes(items: list[dict]) -> list[dict]:
    routes = []
    for item in items:
        roles = ["binding"]
        if ROUTED[item["node"]["entry"]][1] is not None:
            roles.append("reference")
        for role in roles:
            routes.append(
                {
                    "id": f"r-sdk-{role}",
                    "case": item["case"],
                    "recipe": r_recipe(item["suite"], item["node"], role),
                    "dataset": item["inputs"],
                }
            )
    return routes


def refusal_record(item: dict, route: dict, run: dict) -> dict:
    """An SDK refusal before fit, with the direct binding probe on the same rows.

    The probe calls the R adapter outside the SDK; it only shows whether the
    refusal belongs to the SDK input contract and is never archived.
    """
    if run["observations"]["fit_received"]:
        raise ValueError(
            f"{item['method']}/{item['case']}/{route['id']}: the R route failed "
            f"after the SDK delivered its rows: {run['refused']}"
        )
    record = {
        "method": item["method"],
        "operation": item["node"]["entry"],
        "case": item["case"],
        "route": route["id"],
        "status": "refused",
        "code": "r_sdk_input_validation",
        "message": run["refused"],
    }
    probe = run.get("direct_binding_probe")
    if probe is not None:
        summary = {"scope": "direct n4m R call outside the SDK (not an SDK route)",
                   "computed": probe["computed"]}
        if probe["computed"]:
            node = item["node"]
            direct = typed_output(item["suite"], node["entry"], node["label"],
                                  probe["output"])
            rows = comparison(direct, item["python"]["binding"]["output"],
                              "direct_r_binding_vs_python_sdk_binding", "direct-r-binding",
                              "python-sdk-binding")
            summary["matches_python_sdk_binding"] = all(
                row["status"] == "pass" for row in rows)
            summary["bitwise_identical_to_python_sdk_binding"] = rows[0][
                "bitwise_identical_outputs"]
        else:
            summary["message"] = probe["message"]
        record["direct_binding_probe"] = summary
    return record


def evaluate_case(item: dict, runs: list[dict], routes: list[dict], settings: dict,
                  expected_sha: str) -> tuple[dict | None, dict | None]:
    """Return the sealed case, or the recorded refusal of an SDK route."""
    node = item["node"]
    entry, label = node["entry"], node["label"]
    records, outputs = [], {}
    for route, run in zip(routes, runs, strict=True):
        if run["id"] != route["id"]:
            raise ValueError("The R driver returned different routes")
        if run["runtime"]["native_sha256"] != expected_sha:
            raise ValueError("The R SDK did not run the frozen Methods library")
        if run.get("refused") is not None:
            return None, refusal_record(item, route, run)
        source = route["recipe"]["pipeline"][0]["sdk_y"]
        audit = effective_input_audit(item["inputs"], source, run["observations"])
        if not audit["passed"]:
            failed = [key for key, value in audit.items() if value is False]
            raise ValueError(
                f"{item['method']}/{item['case']}: SDK input audit failed: {failed}"
            )
        output = typed_output(item["suite"], entry, label, run, node.get("comparison_tolerance"))
        outputs[route["id"]] = output
        record = r_run_record(route, run, settings, output, audit, item)
        if run["observations"].get("native_message") is not None:
            # The R binding reports a native failure by its status string.
            record["runtime"]["r_binding_native_message"] = run["observations"][
                "native_message"]
        records.append(record)
    python = item["python"]
    comparisons = comparison(
        outputs["r-sdk-binding"], python["binding"]["output"],
        "r_sdk_binding_vs_python_sdk_binding", "r-sdk-binding", "python-sdk-binding",
        python["binding"]["archive"],
    ) + comparison(
        outputs["r-sdk-binding"], python["reference"]["output"],
        "r_sdk_binding_vs_python_sdk_reference", "r-sdk-binding",
        "python-sdk-reference", python["reference"]["archive"],
    )
    if "r-sdk-reference" in outputs:
        comparisons += comparison(
            outputs["r-sdk-binding"], outputs["r-sdk-reference"],
            "r_sdk_binding_vs_r_sdk_reference", "r-sdk-binding", "r-sdk-reference",
        )
    return {
        "id": item["case"],
        "inputs": item["inputs"],
        "runs": records,
        "comparisons": comparisons,
    }, None


def case_row(method: str, case: dict, item: dict) -> dict:
    """Reference scopes of one sealed case: Python oracle packages and any R oracle."""
    python = item["python"]
    source, reference = ROUTED[item["node"]["entry"]]
    kinds = {row["comparison_kind"]: row["bitwise_identical_outputs"]
             for row in case["comparisons"]}
    return {
        "method": method,
        "case": case["id"],
        "operation": item["node"]["entry"],
        "sdk_target_source": source,
        "python_reference": python["reference"]["implementation"],
        "python_reference_packages": python["reference"]["runtime"].get(
            "reference_versions", {}),
        "r_reference": reference,
        "bitwise_identical_to_python_sdk_binding": kinds[
            "r_sdk_binding_vs_python_sdk_binding"],
        "passed": all(row["status"] == "pass" for row in case["comparisons"]),
    }


def summary_rows(method: str, case: dict, item: dict) -> list[dict]:
    rows = []
    for row in case["comparisons"]:
        rows.append(
            {
                "method": method,
                "case": case["id"],
                "operation": item["node"]["entry"],
                "comparison_kind": row["comparison_kind"],
                "field": row["field"],
                "status": row["status"],
                "bitwise_identical_outputs": row["bitwise_identical_outputs"],
                "max_absolute_error": row["max_absolute_error"],
            }
        )
    return rows


def experiment(args: argparse.Namespace) -> int:
    settings = r_settings(args)
    if args.survival_preview:
        settings["provenance"]["scope"] = ROLE_SCOPE
    expected_sha = hashlib.sha256(args.native_library.resolve().read_bytes()).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    items, exclusions = [], []
    scopes = survival_preview_cases(args.survival_preview) if args.survival_preview else evidence_cases(args.python_evidence)
    for suite, method, case_id, archives in scopes:
        if args.method and method not in args.method:
            continue
        item = load_case(suite, method, case_id, archives, args.core_sdk, args.node)
        entry, label = item["node"]["entry"], item["node"]["label"]
        reason = excluded(entry, label)
        if reason is not None:
            exclusions.append({"method": method, "operation": entry, "case": case_id,
                               "category": reason[0], "reason": reason[1]})
            continue
        if entry not in ROUTED:
            raise ValueError(f"{method}/{case_id}: unclassified operation {entry!r}")
        if item["python"]["binding"]["runtime"]["methods_library_sha256"] != expected_sha:
            raise ValueError(f"{method}/{case_id}: Python evidence used another library")
        items.append(item)
    routes = plan_routes(items)
    result = run_r(settings, {"kind": "routes", "routes": routes})
    by_case: dict[str, list] = {}
    for route, run in zip(routes, result["runs"], strict=True):
        by_case.setdefault(route["case"], []).append((route, run))
    grouped: dict[str, list] = {}
    refusals, summary, case_rows = [], [], []
    for item in items:
        pairs = by_case[item["case"]]
        case, refusal = evaluate_case(
            item, [run for _, run in pairs], [route for route, _ in pairs], settings,
            expected_sha,
        )
        if refusal is not None:
            refusals.append(refusal)
            print(item["method"], item["case"], "refused", flush=True)
            continue
        grouped.setdefault(item["method"], []).append(case)
        case_rows.append(case_row(item["method"], case, item))
        rows = summary_rows(item["method"], case, item)
        summary.extend(rows)
        print(item["method"], item["case"],
              "pass" if all(row["status"] == "pass" for row in rows) else "divergence",
              flush=True)
    for method, cases in grouped.items():
        collect({"method_id": method, "cases": cases}, "diagnostic", args.out / method,
                args.core_sdk, args.node)
    backends = run_r(settings, {"kind": "optional_backends"})
    write_json(args.out / "r-diagnostic-cohort.json",
               {"cases": case_rows, "comparisons": summary})
    write_json(args.out / "route-scope.json", {
        "scope": SCOPE,
        "profile": PROFILE,
        "python_evidence": str(args.survival_preview or args.python_evidence),
        "methods_library_sha256": expected_sha,
        "runtime": result["runtime"],
        **settings["provenance"],
        "counts": {
            "python_cases": len(items) + len(exclusions),
            "routed_cases": len(items),
            "sealed_cases": sum(map(len, grouped.values())),
            "sealed_methods": len(grouped),
            "r_archives": sum(len(case["runs"]) for cases in grouped.values()
                              for case in cases),
            "comparisons": Counter(row["comparison_kind"] for row in summary),
            "refused_cases": len(refusals),
            "excluded_cases": len(exclusions),
        },
        "refusals": refusals,
        "exclusions": exclusions,
        "optional_backends": backends["optional_backends"],
    })
    return int(any(row["status"] != "pass" for row in summary))


def replay(args: argparse.Namespace) -> int:
    settings = r_settings(args)
    archives = [read_verified(path, args.core_sdk, args.node) for path in args.replay]
    routes = []
    for path, archived in zip(args.replay, archives, strict=True):
        recipe = archived["recipe"]
        if recipe.get("profile") != PROFILE:
            raise ValueError(f"{path}: not an R diagnostic cohort archive")
        routes.append({"id": f"r-sdk-{archived['run']['role']}",
                       "case": archived["run"]["scenario"], "recipe": recipe,
                       "dataset": archived["dataset"]})
    result = run_r(settings, {"kind": "routes", "routes": routes})
    report = []
    for path, archived, route, run in zip(args.replay, archives, routes, result["runs"],
                                          strict=True):
        node = route["recipe"]["pipeline"][0]
        audit = effective_input_audit(archived["dataset"], node["sdk_y"],
                                      run["observations"])
        fresh = typed_output(node["suite"], node["entry"], node["label"], run, node.get("comparison_tolerance"))
        (saved,) = archived["result"]["outputs"]
        report.append({
            "archive": str(path),
            "archive_sha256": archived["sha256"],
            "exact_replay": fresh == saved and bitwise_identical(fresh, saved),
            "effective_input_audit": audit["passed"],
        })
    print(json.dumps(report, indent=2))
    return int(not all(row["exact_replay"] and row["effective_input_audit"]
                       for row in report))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--rscript", required=True)
    parser.add_argument("--r-libs", required=True, help="R library path with nirs4all and n4m")
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--native-library", required=True, type=Path)
    parser.add_argument("--python-evidence", type=Path,
                        help="Sealed Python SDK diagnostic evidence (one directory per suite)")
    parser.add_argument("--survival-preview", type=Path, help="Verified preview with the PLS-Cox fit and risk archives")
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        return replay(args)
    if args.out is None or (args.python_evidence is None) == (args.survival_preview is None):
        parser.error("new experiments require --out and either --python-evidence or --survival-preview")
    return experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
