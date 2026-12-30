"""Require same-SHA, auditable evidence for all declared Methods catalog IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmarks.cross_binding import diagnostic_live_cases, live_role_references
from benchmarks.cross_binding.adjustment_evidence import ADJUSTMENTS, adjustment_issues
from benchmarks.cross_binding.adjustment_evidence import PROFILE as ADJUSTMENT_PROFILE
from benchmarks.cross_binding.diagnostics_live_evidence import (
    ARTIFACT as DIAGNOSTICS_LIVE_ARTIFACT,
)
from benchmarks.cross_binding.diagnostics_live_evidence import (
    verify as verify_diagnostics_live,
)
from benchmarks.cross_binding.family_evidence import (
    NATIVE_PROFILES,
    SPECTRAL,
    additional_replay_links,
)
from benchmarks.cross_binding.hdbscan_reference_evidence import (
    ARTIFACT as HDBSCAN_ARTIFACT,
)
from benchmarks.cross_binding.hdbscan_reference_evidence import (
    verify as verify_hdbscan_reference,
)
from benchmarks.cross_binding.qualify_binding_roles import verify_binding_roles
from benchmarks.cross_binding.qualify_compute_variants import (
    AOM,
    BASELINE,
    KERNEL,
    VARIANT_SCENARIOS,
    VARIANTS,
)
from benchmarks.cross_binding.qualify_compute_variants import (
    ARTIFACT as VARIANT_ARTIFACT,
)
from benchmarks.cross_binding.qualify_dedicated_bindings import (
    OPTIONAL_BACKENDS,
    verify_dedicated_bindings,
)
from benchmarks.cross_binding.qualify_fixed_stack_roles import (
    ARTIFACT as FIXED_STACK_ROLES_ARTIFACT,
)
from benchmarks.cross_binding.qualify_fixed_stack_roles import (
    verify as verify_fixed_stack_roles,
)
from benchmarks.cross_binding.qualify_mb_pls_r import ARTIFACT as MB_PLS_ARTIFACT
from benchmarks.cross_binding.qualify_mb_pls_r import CATALOG_IDS as MB_PLS_IDS
from benchmarks.cross_binding.qualify_mb_pls_r import verify as verify_mb_pls
from benchmarks.cross_binding.qualify_portable_aom import (
    ARTIFACT as PORTABLE_AOM_ARTIFACT,
)
from benchmarks.cross_binding.qualify_portable_aom import (
    METHODS as PORTABLE_AOM_METHODS,
)
from benchmarks.cross_binding.qualify_portable_aom import (
    verify_report as verify_portable_aom,
)
from benchmarks.cross_binding.qualify_portable_stacks import (
    ARTIFACT as PORTABLE_STACKS_ARTIFACT,
)
from benchmarks.cross_binding.qualify_portable_stacks import (
    METHODS as PORTABLE_STACK_METHODS,
)
from benchmarks.cross_binding.qualify_portable_stacks import (
    verify_report as verify_portable_stacks,
)
from benchmarks.cross_binding.qualify_predict import (
    BINDING_TOLERANCE,
    CATALOG_IDS,
    REFERENCE_TOLERANCE,
    REFERENCE_VERSIONS,
    REPO,
    SCENARIOS,
)
from benchmarks.cross_binding.reference_identity_worker import (
    ASTROPY_FLOORED_ABSORBANCE,
    ASTROPY_RAW_ABSORBANCE,
)
from benchmarks.cross_binding.registry_model_observation_evidence import (
    ARTIFACT as MODEL_OBSERVATION_ARTIFACT,
)
from benchmarks.cross_binding.registry_model_observation_evidence import (
    verify as verify_model_observations,
)
from benchmarks.cross_binding.registry_prediction_evidence import (
    ARTIFACT as HELDOUT_ARTIFACT,
)
from benchmarks.cross_binding.registry_prediction_evidence import (
    verify as verify_registry_predictions,
)
from benchmarks.cross_binding.registry_qualification import ORIGINAL, ROUTES
from benchmarks.cross_binding.registry_release_evidence import (
    binary_digest,
    check_cell,
    check_reference_inventory,
    synthetic_cells,
)
from benchmarks.cross_binding.registry_selector_evidence import (
    ARTIFACT as SELECTOR_ARTIFACT,
)
from benchmarks.cross_binding.registry_selector_evidence import (
    verify as verify_registry_selectors,
)
from benchmarks.cross_binding.registry_splitter_evidence import (
    ARTIFACT as SPLITTER_ARTIFACT,
)
from benchmarks.cross_binding.registry_splitter_evidence import (
    verify as verify_registry_splitters,
)
from benchmarks.cross_binding.registry_variant_evidence import (
    verify as verify_registry_variants,
)
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.cross_binding.shap_reference_evidence import ARTIFACT as SHAP_ARTIFACT
from benchmarks.cross_binding.shap_reference_evidence import (
    verify as verify_shap_reference,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    DIAGNOSTIC_SYMBOLS,
    find_probe,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    SOURCE as NATIVE_PROBE_SOURCE,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    transform_symbol as native_probe_transform_symbol,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    ABSORBANCE,
    BEADS,
    BEADS_PARAMS,
    BEADS_TOLERANCE,
    BEADS_TOOLBOX_SHA256,
    BEADS_TOOLBOX_VERSION,
    Q_RESIDUALS,
    Q_RESIDUALS_LIMIT_ATOL,
    SPLINE_REFERENCE_PACKAGES,
    SPLINE_SMOOTHING,
    prospectr_snv_refusal,
    spectral_profile_id,
)
from benchmarks.cross_binding.synthetic_registry_campaign import (
    REPORT as SYNTHETIC_ARTIFACT,
)
from benchmarks.cross_binding.validation_limits import (
    BEADS_INPUT_SHA256,
    native_numerical_limit,
)
from benchmarks.parity_timing._comparator import reference_parity, rmse
from benchmarks.parity_timing.registry import method_names
from catalog.scripts.validation_status import reviewed_replay_id

REGISTRY_ARTIFACT = "registry-evidence-v1.json"
BINDING_ARTIFACT = "binding-role-evidence-v1.json"
DEDICATED_ARTIFACT = "binding-dedicated-evidence-v1.json"
REGISTRY_VARIANTS = "native-variant-registry-diagnostics-v1.json"
VARIANT_SLOTS = {"dev-release": BASELINE, "blas-on": "native_blas",
                 "omp-on": "native_openmp", "blas-omp": "native_blas_openmp"}
FILES = ("predict-evidence-v1.json", "family-evidence-v1.json", REGISTRY_ARTIFACT,
         VARIANT_ARTIFACT, SYNTHETIC_ARTIFACT)

RELEASE_BINDINGS = ("python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic")


def _predict_issues(root: Path, row: dict, scenario, revision: str) -> list[str]:
    context = f"predict-evidence-v1.json: {scenario.id}"
    errors = []
    observed = row["scenario"]
    expected = {**asdict(scenario), "profiles": list(scenario.profiles)}
    if (row.get("catalog_id") != CATALOG_IDS[scenario.method]
            or row.get("operation") != "fit_predict"
            or any(observed.get(key) != value for key, value in expected.items())):
        errors.append("scenario declaration does not match the compiled release profile")

    n, p, q = scenario.train_rows, scenario.features, scenario.targets
    m = max(2, n // 4)
    shape = {"x_train": (n, p), "y_train": (n, q), "x_eval": (m, p),
             "y_eval": (m, q), "train_ids": (n,), "evaluation_ids": (m,)}
    inputs = {}
    for key, wanted in shape.items():
        try:
            values = read_output(root, observed["inputs"][key])
            if values.shape != wanted or not np.isfinite(values).all():
                raise ValueError(f"expected finite shape {wanted}")
            inputs[key] = values
        except (KeyError, OSError, ValueError) as exc:
            errors.append(f"{key}: {exc}")
    if len(inputs) == len(shape) and (not np.array_equal(inputs["train_ids"], np.arange(n))
                                     or not np.array_equal(inputs["evaluation_ids"], np.arange(n, n + m))):
        errors.append("train/evaluation IDs do not identify their disjoint input rows")

    operands = row.get("operands", {})
    native = operands.get("native_c_abi", {})
    if scenario.refusal:
        if (row.get("status") != "expected_refusal" or native.get("status") != "error"
                or native.get("reason", "").split()[:3] != ["STATUS", "1", "components"]
                or row.get("comparisons") or set(operands) != {"native_c_abi"}):
            errors.append("missing typed invalid-component refusal")
        return [f"{context}: {error}" for error in errors]

    if set(operands) != {"native_c_abi", "sklearn", *RELEASE_BINDINGS} or row.get("status") != "pass":
        errors.append("release requires the native endpoint, sklearn and every binding")
    if (native.get("library_revision") != revision or native.get("effective_threads") != 1
            or not native.get("native_library_sha256")
            or native.get("native_library_sha256") != operands.get("python", {}).get("native_library_sha256")):
        errors.append("native endpoint and Python lack identical one-thread candidate-library evidence")
    if operands.get("sklearn", {}).get("version") != REFERENCE_VERSIONS["scikit-learn"]:
        errors.append("sklearn operand differs from the locked reference version")
    for mode in ("linked", "dynamic"):
        if operands.get(f"rust_{mode}", {}).get("linkage") != mode:
            errors.append(f"Rust {mode} route did not report its required linkage")
    outputs = {}
    for name, operand in operands.items():
        try:
            values = read_output(root, operand["output"])
            if values.shape != (m, q) or not np.isfinite(values).all():
                raise ValueError(f"expected finite shape {(m, q)}")
            if operand.get("status") != "measured":
                raise ValueError("execution did not complete")
            outputs[name] = values
            score = operand["score"]
            if (score.get("metric") != "heldout_rmse" or score.get("sample_count") != m
                    or score.get("target_count") != q or
                    not math.isclose(score["value"], rmse(values, inputs["y_eval"]),
                                     rel_tol=1e-14, abs_tol=1e-15)):
                errors.append(f"{name}: incorrect held-out score")
        except (KeyError, OSError, ValueError, TypeError) as exc:
            errors.append(f"{name}: {exc}")

    required = {("native_c_abi", "sklearn"): REFERENCE_TOLERANCE}
    for route in RELEASE_BINDINGS:
        required[route, "sklearn"] = REFERENCE_TOLERANCE
        required[route, "native_c_abi"] = 1e-9 if route == "js_wasm" else BINDING_TOLERANCE
    edges = row.get("comparisons", [])
    if Counter((edge["left"], edge["right"]) for edge in edges) != Counter(required.keys()):
        errors.append("incomplete or duplicate prediction comparator edges")
    for edge in edges:
        pair = (edge["left"], edge["right"])
        if pair not in required or pair[0] not in outputs or pair[1] not in outputs:
            continue
        tolerance = required[pair]
        measured = reference_parity(outputs[pair[0]], outputs[pair[1]], tolerance)
        value = edge.get("value")
        if (edge.get("metric") != "rmse_rel" or edge.get("tolerance") != tolerance
                or edge.get("status") != "pass" or not measured.ok
                or not isinstance(value, (float, int))
                or not math.isclose(value, measured.rmse_rel, rel_tol=1e-13, abs_tol=1e-15)):
            errors.append(f"{pair[0]} vs {pair[1]}: invalid comparison receipt")
    return [f"{context}: {error}" for error in errors]


def _family_issues(directory: Path, rows: list[dict], crosswalk: dict) -> list[str]:
    fixture_bytes = (REPO / SPECTRAL).read_bytes()
    fixture_digest = hashlib.sha256(fixture_bytes).hexdigest()
    expected_spectral = {(case["method_id"], case["name"]): case
                         for case in json.loads(fixture_bytes)["cases"]}
    spectral = Counter(
        (row["method"], row["scenario"]["id"])
        for row in rows if "frozen_external" in row.get("operands", {})
    )
    errors = []
    if spectral != Counter(expected_spectral.keys()):
        errors.append("family-evidence-v1.json: missing or duplicate frozen spectral scenarios")
    for row in rows:
        if "frozen_external" not in row.get("operands", {}):
            continue
        cell_id = (row["method"], row["scenario"]["id"])
        case = expected_spectral.get(cell_id)
        if case is None:
            continue
        if row["scenario"].get("fixture", {}).get("sha256") != fixture_digest:
            errors.append(f"family-evidence-v1.json: incorrect frozen fixture provenance {cell_id}")
        comparisons = row.get("comparisons", [])
        expected_outputs = {"output", "axis"} if "expected_axis" in case else {"output"}
        if Counter(edge.get("output") or "output" for edge in comparisons) != Counter(expected_outputs):
            errors.append(f"family-evidence-v1.json: incomplete spectral outputs {cell_id}")
        for edge in comparisons:
            axis = edge.get("output") == "axis"
            try:
                if (edge["metric"] != "elementwise_allclose"
                        or edge["rtol"] != case["axis_rtol" if axis else "rtol"]
                        or edge["atol"] != (0 if axis else case["atol"])
                        or edge["status"] != "pass" or replay(directory, row, edge)["status"] != "pass"):
                    raise ValueError("frozen output comparison failed")
            except (KeyError, OSError, TypeError, ValueError) as exc:
                errors.append(f"family-evidence-v1.json: {cell_id}: {exc}")

    profiles = json.loads((REPO / NATIVE_PROFILES).read_bytes())["methods"]
    executed = {(row.get("method"), row.get("test", {}).get("suite"),
                 row.get("test", {}).get("case")) for row in rows}
    for method, profile in profiles.items():
        if (method, profile["suite"], profile["case"]) not in executed:
            errors.append(f"family-evidence-v1.json: missing native fixture execution for {method}")

    frozen_expected = Counter(
        (method, item["case"], item["fixture"], item["fixture_sha256"])
        for method, item in additional_replay_links(crosswalk)
    )
    frozen_observed = Counter(
        (row["method"], row["test"]["case"], row["fixture"]["path"], row["fixture"]["sha256"])
        for row in rows if row.get("source_kind") == "frozen_replay" and row["status"] == "pass"
    )
    if frozen_expected != frozen_observed:
        errors.append("family-evidence-v1.json: incomplete or inconsistent frozen replay receipts")

    declared = {(method, profile["id"], profile["test"])
                for method, entry in crosswalk["methods"].items()
                for profile in entry.get("evidence", {}).get("profiles", [])
                if (method, profile["id"]) not in expected_spectral
                and method not in OPTIONAL_BACKENDS
                and profile.get("test", "").startswith("bindings/python/tests/")
                and profile["kind"] in {"analytic_original", "analytic_witness",
                                       "independent_reference", "frozen_output", "self_regression"}}
    measured = {(row.get("method"), row.get("scenario", {}).get("id"),
                 row.get("test", {}).get("path")) for row in rows}
    errors.extend(f"family-evidence-v1.json: missing witness {method}/{profile}"
                  for method, profile, _ in sorted(declared - measured))
    return errors


def _reviewed_native_replays(rows: list[dict], crosswalk: dict) -> set[str]:
    """Qualify only passed replays that match the independently reviewed fixture."""
    expected = {
        (method, link["case"]): link for method, link in additional_replay_links(crosswalk)
        if "review" in link
    }
    qualified = set()
    for row in rows:
        test = row.get("test") or {}
        key = (row.get("method"), test.get("case"))
        link = expected.get(key)
        if link and row["status"] == "pass" and reviewed_replay_id(link, row):
            qualified.add(key[0])
    return qualified



def _live_spectral_receipts(
    directory: Path, rows: list[dict], revision: str, portable_digest: str | None,
    *, require_beads: bool = True,
) -> tuple[list[str], list[str]]:
    """Replay only measured spectral outputs from the bound native build."""
    cells = [row for row in rows if row.get("canonical_reference") == "spectral_reference"]
    if not cells:
        return [], ["Missing live spectral evidence"]
    receipt_path = directory / "live-spectral-v1.json"
    try:
        receipt = json.loads(receipt_path.read_bytes())
        producer = REPO / "benchmarks/cross_binding/spectral_live_evidence.py"
        expected_diagnostic_sources = diagnostic_live_cases.reference_source_digests(
            REPO, {row["method"] for row in cells},
        )
        if (receipt.get("schema_version") != 1
                or receipt.get("release_sha") != revision
                or receipt.get("source_dirty") is not False
                or receipt.get("diagnostic_reference_sources", {}) != expected_diagnostic_sources
                or receipt.get("source_sha256") != hashlib.sha256(producer.read_bytes()).hexdigest()
                or (any(row["method"] in DIAGNOSTIC_SYMBOLS for row in cells)
                    and receipt.get("diagnostic_cases_source_sha256") != hashlib.sha256(
                        Path(diagnostic_live_cases.__file__).read_bytes()
                    ).hexdigest())
                or receipt.get("native_probe_source_sha256")
                != hashlib.sha256(NATIVE_PROBE_SOURCE.read_bytes()).hexdigest()
                or not re.fullmatch(r"[a-f0-9]{64}", str(receipt.get("native_probe_sha256", "")))
                or receipt.get("native_library_revision") != revision
                or not portable_digest or receipt.get("native_library_sha256") != portable_digest
                or receipt.get("cells") != cells):
            raise ValueError("Spectral receipt does not match the measured source, native binary and family cells")
    except (OSError, ValueError) as exc:
        return [], [str(exc)]
    dependencies = dict(
        line.split("==", 1) for line in
        (REPO / "parity/environments/spectral-live-python.lock").read_text().splitlines()
        if line.strip()
    )
    dependencies.update({"r": "4.3.3", "octave": "10.3.0", "mdatools": "0.15.0",
                         "beads toolbox": BEADS_TOOLBOX_VERSION, "multiblock": "0.8.10"})
    found = Counter(row["scenario"]["id"] for row in cells)
    valid = []
    issues = []
    beads_shapes = {f"live-spectral/{BEADS}/{name}/beads": shape for name, shape in (
        ("gaussian", (8, 48)), ("laplace", (11, 63)), ("uniform", (15, 96)),
    )}
    beads_digests = {
        f"live-spectral/{BEADS}/{name}/beads": sha for name, sha in BEADS_INPUT_SHA256.items()
    }
    if require_beads:
        issues.extend(f"{case}: missing required BEADS comparison" for case in sorted(beads_shapes.keys() - found.keys()))
    for row in cells:
        case = row["scenario"]["id"]
        try:
            if (case in beads_shapes) != (row["method"] == BEADS):
                raise ValueError("BEADS scenario ID does not match the declared method")
            expected_profile = spectral_profile_id(row["method"])
            if found[case] != 1 or row["profile_id"] != expected_profile:
                raise ValueError("Invalid live spectral scenario identity")
            operands = row["operands"]
            direct = operands["native_c_abi"]
            binding = operands["python_roles"]
            reference = operands["spectral_reference"]
            versions = reference.get("versions", {})
            reference_dependencies = (
                SPLINE_REFERENCE_PACKAGES if row["method"] == SPLINE_SMOOTHING else dependencies
            )
            if (row["method"] == diagnostic_live_cases.SO_PLS and "/R-calibration-" in case
                    and (versions != {"R": "4.3.3", "multiblock": "0.8.10"}
                         or "X_eval" in row["scenario"]["inputs"])):
                raise ValueError("Invalid SO-PLS calibration-only reference")
            if row["method"] == "preprocessing.baselines.rolling_ball":
                reference_dependencies = {"baseline": "1.3-7", "r": "4.3.3"}
                if versions != {"baseline": "1.3-7", "R": "4.3.3"} or reference.get("symbol") != "baseline::baseline.rollingBall":
                    raise ValueError("Invalid R baseline rolling ball measurement")
            if row["method"] == diagnostic_live_cases.RELATIVE_GAIN:
                reference_dependencies = diagnostic_live_cases.RELATIVE_GAIN_REFERENCE_PACKAGES
                if versions != reference_dependencies:
                    raise ValueError("Invalid relative gain reference environment")
            elif row["method"] == diagnostic_live_cases.RANKING:
                reference_dependencies = diagnostic_live_cases.RANKING_REFERENCE_PACKAGES
                if versions != reference_dependencies:
                    raise ValueError("Invalid complete-block ranking reference environment")
            inputs = row["scenario"]["inputs"]
            direct_symbol = native_probe_transform_symbol(row["method"], inputs)
            if (
                any(
                    operand.get("library_revision") != revision
                    or operand.get("library_sha256") != portable_digest
                    or operand.get("status") != "measured"
                    for operand in (direct, binding)
                )
                or direct.get("symbol") != direct_symbol
                or direct.get("language") != "C++"
                or binding.get("language") != "Python"
                or reference.get("status") != "measured"
                or not versions or any(reference_dependencies.get(key.lower()) != value for key, value in versions.items())
                or (row["method"] == SPLINE_SMOOTHING and versions != SPLINE_REFERENCE_PACKAGES)
            ):
                raise ValueError("Missing or incompatible native, binding or external versioned measurement")
            evaluation = read_output(directory, inputs.get("X_eval", inputs["X"]))
            if any(
                len(operand["output"]["shape"]) != 2
                or (row["method"] not in DIAGNOSTIC_SYMBOLS and operand["output"]["shape"][0] != evaluation.shape[0])
                for operand in (direct, binding, reference)
            ):
                raise ValueError("Expected complete spectral outputs for the evaluation rows")
            required = {
                ("native_c_abi", "spectral_reference", "output"),
                ("python_roles", "native_c_abi", "output"),
            }
            reference_calls = set()
            if row["method"] == "preprocessing.resampling.axis_unit_conversion" or "axis" in reference:
                if any(
                    operand["axis"]["shape"] != [direct["output"]["shape"][1]]
                    for operand in (direct, binding, reference)
                ):
                    raise ValueError("Expected a complete fitted spectral axis from every operand")
                required.update({
                    ("native_c_abi", "spectral_reference", "axis"),
                    ("python_roles", "native_c_abi", "axis"),
                })
            if row["method"] == BEADS:
                expected_shape = beads_shapes.get(case)
                beads_input = read_output(directory, inputs["X"])
                if inputs["X"]["sha256"] != beads_digests[case]:
                    raise ValueError("BEADS input differs from the canonical fixture")
                third = row["operands"].get("pybaselines", {})
                if (beads_input.shape != expected_shape or row["scenario"].get("parameters") != BEADS_PARAMS
                        or reference.get("symbol") != "BEADS toolbox.beads"
                        or reference.get("source_sha256") != BEADS_TOOLBOX_SHA256
                        or set(versions) != {"Octave", "BEADS toolbox"}
                        or third.get("status") != "measured"
                        or third.get("symbol") != "pybaselines.Baseline.beads"
                        or third.get("versions") != {key: dependencies[key] for key in ("pybaselines", "numpy", "scipy")}):
                    raise ValueError("Invalid fixed-iteration BEADS protocol or reference provenance")
                if any(tuple(operand["output"]["shape"]) != expected_shape
                       for operand in (binding, reference, direct, third)):
                    raise ValueError("Expected the complete baseline-corrected spectra from all BEADS operands")
                reference_calls.add("pybaselines")
            prospectr_symbol = None
            if row["method"] == "preprocessing.scatter.snv":
                if prospectr_snv_refusal(row["scenario"]["parameters"], evaluation) is None:
                    prospectr_symbol = "prospectr::standardNormalVariate"
            elif row["method"] == "preprocessing.scatter.msc" and case.endswith("/fitted-reference"):
                prospectr_symbol = "prospectr::msc"
            if prospectr_symbol:
                prospectr = operands.get("prospectr", {})
                if (
                    prospectr.get("status") != "measured"
                    or prospectr.get("symbol") != prospectr_symbol
                    or prospectr.get("language") != "R"
                    or prospectr.get("versions") != {"R": "4.3.3", "prospectr": "0.2.8"}
                    or prospectr["output"]["shape"] != reference["output"]["shape"]
                ):
                    raise ValueError("Invalid versioned prospectr measurement")
                reference_calls.add("prospectr")
            elif "prospectr" in operands:
                raise ValueError("Unexpected prospectr measurement for this spectral scenario")
            raw_key = "mdatools_raw_default"
            if (row["method"] == "preprocessing.signal_conversion.kubelka_munk"
                    and case.endswith("-epsilon-clip")):
                raw = operands.get(raw_key, {})
                if (raw.get("status") != "measured" or raw.get("language") != "R"
                        or raw.get("symbol") != "mdatools::prep.ref2km (raw default, no epsilon clip)"
                        or raw.get("versions") != {"R": "4.3.3", "mdatools": "0.15.0"}
                        or raw["output"]["shape"] != reference["output"]["shape"]):
                    raise ValueError("Invalid versioned mdatools raw-default measurement")
                reference_calls.add(raw_key)
            elif raw_key in operands:
                raise ValueError("Unexpected mdatools raw-default measurement for this spectral scenario")
            raw_absorbance = "astropy_raw_dex"
            if row["method"] == ABSORBANCE:
                raw = operands.get(raw_absorbance, {})
                if (
                    reference.get("symbol") != ASTROPY_FLOORED_ABSORBANCE
                    or versions != {"astropy": dependencies["astropy"]}
                    or raw.get("status") != "measured"
                    or raw.get("language") != "Python"
                    or raw.get("symbol") != ASTROPY_RAW_ABSORBANCE
                    or raw.get("versions") != versions
                    or raw["output"]["shape"] != reference["output"]["shape"]
                ):
                    raise ValueError("Invalid versioned Astropy absorbance measurements")
                reference_calls.add(raw_absorbance)
            elif raw_absorbance in operands:
                raise ValueError("Unexpected raw Astropy measurement for this spectral scenario")
            required.update((key, "spectral_reference", "output") for key in reference_calls)
            if Counter((edge["left"], edge["right"], edge["output"])
                       for edge in row["comparisons"]) != Counter(required):
                raise ValueError("Missing or duplicate spectral output comparisons")
            native_comparison = next(
                edge for edge in row["comparisons"]
                if (edge["left"], edge["right"], edge["output"]) ==
                ("native_c_abi", "spectral_reference", "output")
            )
            for edge in row["comparisons"]:
                expected_tolerance = (0, 0) if edge["right"] == "native_c_abi" else BEADS_TOLERANCE
                if (edge["metric"] != "elementwise_allclose"
                        or not all(math.isfinite(edge[key]) and edge[key] >= 0 for key in ("atol", "rtol"))
                        or ((row["method"] == BEADS or edge["right"] == "native_c_abi")
                            and (edge["rtol"], edge["atol"]) != expected_tolerance)):
                    raise ValueError("Invalid spectral comparison rule")
                if edge["left"] in {"prospectr", raw_key, raw_absorbance} and any(
                    edge[key] != native_comparison[key] for key in ("atol", "rtol")
                ):
                    raise ValueError(f"{edge['left']} comparison does not use the canonical tolerance")
                if row["method"] == Q_RESIDUALS and edge["right"] == "spectral_reference":
                    if (edge["rtol"], edge["atol"], edge.get("last_column_atol")) != (0, 1e-9, Q_RESIDUALS_LIMIT_ATOL):
                        raise ValueError("Invalid Q residual or control-limit tolerance")
                elif "last_column_atol" in edge:
                    raise ValueError("Unexpected final-column tolerance")
                observed = replay(directory, row, edge)
                if (observed["status"] != edge["status"]
                        or not math.isclose(observed["max_absolute_delta"], edge["max_absolute_delta"],
                                            rel_tol=1e-13, abs_tol=0.0)):
                    raise ValueError("Spectral outcome does not replay")
            native_passed = all(
                edge["status"] == "pass" for edge in row["comparisons"] if edge["left"] not in reference_calls
            )
            if row["status"] != ("pass" if native_passed else "fail"):
                raise ValueError("Spectral verdict disagrees with the native comparison")
            valid.append(case)
            if not native_passed and row["method"] == BEADS and not native_numerical_limit(row):
                issues.extend(
                    f"{case}: {edge['left']} exceeds the tolerance against {edge['right']}"
                    for edge in row["comparisons"]
                    if edge["left"] != "pybaselines" and edge["status"] != "pass"
                )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            issues.append(f"{case}: {exc}")
    return sorted(valid), issues

def _variant_issues(row: dict, primary: dict[str, dict], revision: str) -> list[str]:
    case = row["scenario"]
    case_id = case["id"]
    errors = []
    ordinary = case_id != AOM.id
    expected = {(key, BASELINE) for key in VARIANTS if key != BASELINE}
    operands = row["operands"]
    if ordinary:
        expected.update((key, "sklearn") for key in VARIANTS)
        base = primary.get(case_id, {})
        if case != base.get("scenario"):
            errors.append("input descriptors or scenario parameters differ from prediction evidence")
        for key in (BASELINE, "sklearn"):
            variant = operands.get(key, {})
            original = base.get("operands", {}).get(key, {})
            if not variant or variant.get("output") != original.get("output"):
                errors.append(f"{key} output digest differs from prediction evidence")
            if key == BASELINE and any(variant.get(k) != original.get(k) for k in
                                       ("native_library_sha256", "endpoint_sha256")):
                errors.append("portable endpoint or library differs from prediction evidence")
    edges = Counter((edge["left"], edge["right"]) for edge in row["comparisons"]
                    if edge["status"] == "pass")
    if edges != Counter(expected):
        errors.append("failed, missing or duplicate variant comparisons")
    for key, variant in VARIANTS.items():
        operand = operands.get(key, {})
        flags = f";blas={variant.blas};openmp={variant.openmp};cuda=0"
        if (operand.get("status") != "measured" or operand.get("library_revision") != revision
                or not operand.get("build_capabilities", "").endswith(flags)
                or operand.get("effective_threads") != variant.threads
                or not operand.get("linked_libraries") or not operand.get("timing")
                or not binary_digest(operand.get("native_library_sha256"))
                or not binary_digest(operand.get("endpoint_sha256"))
                or not operand.get("output")):
            errors.append(f"{key} has incomplete runtime/build evidence")
        if not ordinary:
            witness = operand.get("kernel_witness", {})
            status = "observed" if variant.blas else "unavailable"
            linked_hashes = {item["sha256"] for item in operand.get("linked_libraries", [])}
            if (witness.get("status") != status or witness.get("symbol") != KERNEL
                    or (variant.blas and witness.get("provider_sha256") not in linked_hashes)):
                errors.append(f"{key} has no qualifying LAPACKE call evidence")
    return [f"{VARIANT_ARTIFACT}: {case_id}: {error}" for error in errors]


def audit(directory: Path, crosswalk: dict, revision: str, *,
          local_build: tuple[str, str] | None = None) -> dict:
    """Return exact missing coverage and failed cell IDs with evidence integrity."""
    catalog = set(crosswalk["methods"])
    qualified: set[str] = set()
    observations: dict[str, dict] = {}
    errors: list[str] = []
    verified_arrays: set[str] = set()
    primary: dict[str, dict] = {}
    portable_digests: set[str] = set()
    variant_digests: dict[str, set[str]] = {slot: set() for slot in VARIANT_SLOTS}
    variant_endpoints: dict[str, set[str]] = {operand: set() for operand in VARIANT_SLOTS.values()}
    registry_checks: dict[str, dict] = {}
    family_reference_check: dict = {}
    reviewed_limits: dict[str, str] = {}
    reference_metadata = json.loads((REPO / "docs/_extras/method_truth_sources.json").read_bytes())["methods"]
    for filename in FILES:
        path = directory / filename
        if not path.is_file():
            errors.append(f"missing receipt {filename}")
            continue
        raw = path.read_bytes()
        data = json.loads(raw)
        if (data.get("schema_version") != 1 or data.get("release_sha") != revision
                or data.get("source_dirty") is not False):
            errors.append(f"{filename}: required clean revision {revision}")
            continue
        rows = data.get("cells", [])
        observations[filename] = dict(Counter(row["status"] for row in rows))
        if not rows:
            errors.append(f"{filename}: empty receipt")
        if filename.startswith("predict"):
            profiles = {s.id: s for s in SCENARIOS if "release" in s.profiles}
            expected = profiles.keys()
            if data.get("profile") != "release" or data.get("reference_environment") != REFERENCE_VERSIONS:
                errors.append(f"{filename}: required release profile and locked reference environment")
            primary = {row["scenario"]["id"]: row for row in rows}
            found = Counter(row["scenario"]["id"] for row in rows)
            if set(found) != expected or any(count != 1 for count in found.values()):
                errors.append(f"{filename}: incomplete or duplicate release scenario IDs")
            for case_id in expected & primary.keys():
                row = primary[case_id]
                issues = _predict_issues(directory, row, profiles[case_id], revision)
                errors.extend(issues)
                if not issues and not profiles[case_id].refusal:
                    digest = row["operands"]["native_c_abi"]["native_library_sha256"]
                    if binary_digest(digest):
                        portable_digests.add(digest)
            if len(portable_digests) != 1:
                errors.append(f"{filename}: required one portable library digest across release scenarios")
        if filename.startswith("family"):
            errors.extend(_family_issues(directory, rows, crosswalk))
            portable_digest = next(iter(portable_digests)) if len(portable_digests) == 1 else None
            issues = adjustment_issues(directory, rows, revision, portable_digest)
            errors.extend(f"{filename}: {issue}" for issue in issues)
            if not issues:
                qualified.update(ADJUSTMENTS.keys() & catalog)
            qualified.update(_reviewed_native_replays(rows, crosswalk))
            direct, spectral_issues = _live_spectral_receipts(directory, rows, revision, portable_digest)
            errors.extend(f"live-spectral-v1.json: {issue}" for issue in spectral_issues)
            if not spectral_issues:
                reviewed_limits.update((row["scenario"]["id"], limit) for row in rows
                                       if row.get("scenario", {}).get("id") in direct
                                       and (limit := native_numerical_limit(row)))
            if (directory / REGISTRY_ARTIFACT).is_file():
                from benchmarks.cross_binding import family_primaries

                try:
                    direct.extend(family_primaries.verify(directory, rows, revision, portable_digest))
                except (KeyError, OSError, TypeError, ValueError) as error:
                    errors.append(f"{filename}: {error}")
                else:
                    qualified.update(family_primaries.PRIMARY.keys() & catalog)
            family_reference_check = {
                "sha256": hashlib.sha256(raw).hexdigest(),
                "direct_reference_scenario_ids": direct,
            }
        if filename == VARIANT_ARTIFACT:
            found = Counter(row["scenario"]["id"] for row in rows)
            if found != Counter(case.id for case in VARIANT_SCENARIOS):
                errors.append(f"{filename}: incomplete or duplicate compute-variant scenario IDs")
            for row in rows:
                issues = _variant_issues(row, primary, revision)
                errors.extend(issues)
                if not issues:
                    for slot, operand in VARIANT_SLOTS.items():
                        variant_digests[slot].add(row["operands"][operand]["native_library_sha256"])
                        variant_endpoints[operand].add(row["operands"][operand]["endpoint_sha256"])
        if filename in {REGISTRY_ARTIFACT, SYNTHETIC_ARTIFACT}:
            check_errors: list[str] = []
            if filename == SYNTHETIC_ARTIFACT:
                cases, issues = synthetic_cells(data, revision)
                check_errors.extend(f"{filename}: {issue}" for issue in issues)
            else:
                cases = {}
                found = Counter(row["method"] for row in rows)
                if found != Counter(method_names()):
                    check_errors.append(f"{filename}: incomplete or duplicate registry method IDs")
                if data.get("profile") != "registry-fit-output-diagnostic":
                    check_errors.append(f"{filename}: unexpected registry receipt profile")
            direct = []
            originals = []
            standalone = []
            failed = []
            portable_digest = next(iter(portable_digests)) if len(portable_digests) == 1 else None
            for row in rows:
                registry_method = row.get("method")
                method = row.get("catalog_id")
                scenario = row.get("scenario", {}).get("id")
                declaration = crosswalk["methods"].get(method, {}).get("evidence", {})
                category = (declaration.get("qualification") or {}).get("category")
                try:
                    if registry_method not in declaration.get("registry_ids", []):
                        raise ValueError("unrecognized catalog attribution for this registered method")
                    case = cases[(registry_method, scenario)] if filename == SYNTHETIC_ARTIFACT else None
                    references = reference_metadata.get(registry_method, {})
                    measured = check_cell(directory, row, references, revision, portable_digest, category, case)
                    check_reference_inventory(directory, row, references)
                    if measured:
                        direct.append(scenario)
                        if row["status"] == "pass" and filename == REGISTRY_ARTIFACT:
                            if registry_method in ROUTES:
                                standalone.append(scenario)
                            qualified.add(method)
                    elif registry_method in ORIGINAL:
                        originals.append(scenario)
                        if filename == REGISTRY_ARTIFACT:
                            qualified.add(method)
                    if row["status"] == "divergence" and category not in {"original", "nonreplayable_reference"}:
                        raise ValueError("required comparison fell outside the registered tolerance")
                except (KeyError, OSError, TypeError, ValueError) as exc:
                    if isinstance(scenario, str):
                        failed.append(scenario)
                    check_errors.append(f"{filename}: {registry_method}/{scenario}: {exc}")
            registry_checks[filename] = {
                "status": "incomplete" if check_errors else "checked",
                "sha256": hashlib.sha256(raw).hexdigest(),
                "direct_reference_scenario_ids": sorted(set(direct)),
                "original_scenario_ids": sorted(set(originals)),
                "standalone_scenario_ids": sorted(set(standalone)),
                "failed_scenario_ids": sorted(set(failed)),
            }
            if filename == SYNTHETIC_ARTIFACT:
                registry_checks[filename].update(expected_cell_count=len(cases), observed_cell_count=len(rows))
            errors.extend(check_errors)
        for row in rows:
            status = row["status"]
            method = row.get("catalog_id") or row.get("method")
            scenario = row.get("scenario", {}).get("id") or row.get("operation")
            if filename not in registry_checks:
                if status in {"pass", "expected_refusal", "native_invariant"}:
                    if (filename != VARIANT_ARTIFACT and method in catalog
                            and row.get("source_kind") != "frozen_replay"
                            and row.get("profile_id") != ADJUSTMENT_PROFILE
                            and (status == "pass" or row.get("source_kind") == "analytic_original")):
                        qualified.add(method)
                elif scenario not in reviewed_limits or filename != "family-evidence-v1.json":
                    errors.append(f"{filename}: {method}/{scenario}: {status}")
            refs = list(row.get("scenario", {}).get("inputs", {}).values())
            for operand in row.get("operands", {}).values():
                refs.extend(operand[key] for key in ("output", "axis") if operand.get(key))
            for reference in refs:
                digest = reference.get("sha256")
                relative = f"arrays/{digest}.npy"
                artifact = directory / relative
                if reference.get("path") != relative or not binary_digest(digest):
                    errors.append(f"{filename}: invalid array receipt")
                elif digest not in verified_arrays:
                    if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
                        errors.append(f"{filename}: missing or corrupt {relative}")
                    verified_arrays.add(digest)

    portable = next(iter(portable_digests)) if len(portable_digests) == 1 else None
    local_portable, local_probe = local_build or (None, None)
    if portable and local_portable and portable != local_portable:
        errors.append("The local portable build differs from the release prediction operands")
        local_portable, local_probe = None, None
    scoped_portable = portable or local_portable
    for filename, verify_scoped in (
        (HELDOUT_ARTIFACT, verify_registry_predictions),
        (SELECTOR_ARTIFACT, verify_registry_selectors),
        (SPLITTER_ARTIFACT, verify_registry_splitters),
        (MODEL_OBSERVATION_ARTIFACT, verify_model_observations),
        (HDBSCAN_ARTIFACT, verify_hdbscan_reference),
        (DIAGNOSTICS_LIVE_ARTIFACT, verify_diagnostics_live),
        (SHAP_ARTIFACT, verify_shap_reference),
        (live_role_references.ARTIFACT, live_role_references.verify),
    ):
        if (directory / filename).is_file():
            checked, issues = verify_scoped(directory, revision, scoped_portable, local_probe)
            registry_checks[filename] = checked
            errors.extend(f"{filename}: {issue}" for issue in issues)
            if not issues:
                rows = json.loads((directory / filename).read_bytes())["cells"]
                qualified.update(row["method"] for row in rows if row["method"] in catalog)
    spectral_check = {}
    spectral_path = directory / "live-spectral-v1.json"
    if spectral_path.is_file() and not family_reference_check and local_build:
        raw = spectral_path.read_bytes()
        spectral = json.loads(raw)
        rows = spectral["cells"]
        if local_probe and spectral.get("native_probe_sha256") == local_probe:
            direct, issues = _live_spectral_receipts(directory, rows, revision, scoped_portable)
            passing = {row["method"] for row in rows if row["status"] == "pass"
                       and row["scenario"]["id"] in direct}
            qualified.update(passing & catalog)
            spectral_check = {"sha256": hashlib.sha256(raw).hexdigest(),
                              "direct_reference_scenario_ids": direct}
            errors.extend(f"live-spectral-v1.json: {issue}" for issue in issues)
            if not issues:
                reviewed_limits.update((row["scenario"]["id"], limit) for row in rows
                                       if row["scenario"]["id"] in direct
                                       and (limit := native_numerical_limit(row)))
        else:
            errors.append("live-spectral-v1.json: spectral probe digest differs from the local build")

    binding_check = {}
    role_report = {}
    try:
        binding_path = directory / BINDING_ARTIFACT
        if len(portable_digests) != 1:
            raise ValueError("missing the matching standalone portable binary digest")
        role_report = verify_binding_roles(binding_path, revision, native_sha256=next(iter(portable_digests)))
        binding_check = {"sha256": hashlib.sha256(binding_path.read_bytes()).hexdigest(),
                         "routes": sorted(role_report["routes"]), "cell_count": len(role_report["cells"]),
                         "dedicated_methods": [row["method_id"] for row in role_report["dedicated_catalog_routes"]]}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        errors.append(f"{BINDING_ARTIFACT}: {exc}")

    dedicated_check = {}
    try:
        dedicated_path = directory / "dedicated" / DEDICATED_ARTIFACT
        dedicated_report = verify_dedicated_bindings(dedicated_path, revision)
        qualified.update(
            method for method, profiles in dedicated_report["scientific_profiles"].items()
            if profiles and method in catalog
        )
        dedicated_check = {"sha256": hashlib.sha256(dedicated_path.read_bytes()).hexdigest(),
                           "cell_count": len(dedicated_report["cells"])}
    except (OSError, KeyError, TypeError, ValueError) as exc:
        errors.append(f"{DEDICATED_ARTIFACT}: {exc}")

    variant_path = directory / REGISTRY_VARIANTS
    native_variant_check = {}
    digests = {name: next(iter(names)) for name, names in variant_digests.items() if len(names) == 1}
    if variant_path.is_file():
        issues = verify_registry_variants(variant_path, directory / REGISTRY_ARTIFACT, revision, digests)
        errors.extend(f"{REGISTRY_VARIANTS}: {issue}" for issue in issues)
        if not issues:
            native_variant_check = {"sha256": hashlib.sha256(variant_path.read_bytes()).hexdigest()}
    else:
        errors.append(f"missing receipt {REGISTRY_VARIANTS}")

    mb_pls_check = {}
    mb_pls_catalog = set(MB_PLS_IDS.values()) & catalog
    if mb_pls_catalog:
        path = directory / MB_PLS_ARTIFACT
        portable = next(iter(portable_digests)) if len(portable_digests) == 1 else None
        binaries = {
            operand: (digests[slot], next(iter(variant_endpoints[operand])))
            for slot, operand in VARIANT_SLOTS.items()
            if slot in digests and len(variant_endpoints[operand]) == 1
        }
        wasm_artifacts = [
            entry["sha256"]
            for entry in role_report.get("routes", {}).get("js_wasm", {}).get("artifacts", [])
            if Path(entry["path"]).suffix == ".wasm"
        ]
        issues = (verify_mb_pls(path, revision, portable, binaries, wasm_sha=wasm_artifacts[0])
                  if len(wasm_artifacts) == 1 else ["missing the qualified WASM artifact digest"])
        errors.extend(f"{MB_PLS_ARTIFACT}: {issue}" for issue in issues)
        if issues:
            qualified.difference_update(mb_pls_catalog)
        else:
            qualified.update(mb_pls_catalog)
            mb_pls_check = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

    fixed_stack_roles_check = {}
    if (directory / FIXED_STACK_ROLES_ARTIFACT).is_file():
        fixed_stack_roles_check, issues = verify_fixed_stack_roles(directory, revision, scoped_portable)
        errors.extend(f"{FIXED_STACK_ROLES_ARTIFACT}: {issue}" for issue in issues)

    portable_aom_check = {}
    if (path := directory / PORTABLE_AOM_ARTIFACT).is_file():
        try:
            if scoped_portable is None:
                raise ValueError("Missing the qualified native library digest")
            portable_aom_check = verify_portable_aom(path, revision, scoped_portable)
        except (OSError, KeyError, TypeError, ValueError, IndexError) as error:
            errors.append(f"{PORTABLE_AOM_ARTIFACT}: {error}")
    elif set(PORTABLE_AOM_METHODS) & catalog:
        errors.append(f"missing receipt {PORTABLE_AOM_ARTIFACT}")

    portable_stack_check = {}
    if set(PORTABLE_STACK_METHODS) & catalog:
        try:
            if scoped_portable is None:
                raise ValueError("Missing the qualified native library digest")
            portable_stack_check = verify_portable_stacks(directory / PORTABLE_STACKS_ARTIFACT, revision, scoped_portable)
        except (OSError, KeyError, TypeError, ValueError, IndexError, subprocess.SubprocessError) as error:
            errors.append(f"{PORTABLE_STACKS_ARTIFACT}: {error}")

    missing = sorted(catalog - qualified)
    return {
        "schema_version": 1, "release_sha": revision, "catalog_method_count": len(catalog),
        "qualified_method_count": len(qualified), "qualified_methods": sorted(qualified),
        "missing_methods": missing, "observations": observations, "errors": errors,
        "registry_checks": registry_checks,
        "spectral_check": spectral_check,
        "family_reference_check": family_reference_check,
        "reviewed_numerical_limits": reviewed_limits,
        "binding_check": binding_check,
        "dedicated_check": dedicated_check,
        "registry_variant_check": native_variant_check,
        "mb_pls_check": mb_pls_check,
        "fixed_stack_roles_check": fixed_stack_roles_check,
        "portable_aom_check": portable_aom_check,
        "portable_stack_check": portable_stack_check,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--native-library", type=Path,
                        help="Verify scoped receipts against this local CMake build")
    args = parser.parse_args()
    local_build = None
    if args.native_library is not None:
        library = args.native_library.resolve()
        probe = find_probe(library)
        loaded, revision, *_ = subprocess.check_output(
            [probe, "--identity"], text=True, timeout=30
        ).splitlines()
        if Path(loaded).resolve() != library or revision != args.revision:
            parser.error("The loaded library and revision must match the requested local build")
        local_build = (hashlib.sha256(library.read_bytes()).hexdigest(),
                       hashlib.sha256(probe.read_bytes()).hexdigest())
    coverage = audit(args.directory, json.loads(args.crosswalk.read_bytes()), args.revision,
                     local_build=local_build)
    target = args.directory / "coverage-v1.json"
    target.write_text(json.dumps(coverage, indent=2) + "\n")
    print(f"{coverage['qualified_method_count']}/{coverage['catalog_method_count']} catalog methods "
          f"have executed comparison or original-method evidence")
    for error in coverage["errors"]:
        print(error)
    return int(not args.report_only and bool(coverage["errors"] or coverage["missing_methods"]))


if __name__ == "__main__":
    raise SystemExit(main())
