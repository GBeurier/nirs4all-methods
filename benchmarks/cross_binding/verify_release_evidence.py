"""Require same-SHA, auditable evidence for all declared Methods catalog IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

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
from benchmarks.cross_binding.family_evidence import NATIVE_PROFILES, SPECTRAL, additional_replay_links
from benchmarks.cross_binding.qualify_predict import (
    BINDING_TOLERANCE, CATALOG_IDS, REFERENCE_TOLERANCE, REFERENCE_VERSIONS, REPO, SCENARIOS,
)
from benchmarks.cross_binding.replay_evidence import read_output, replay
from benchmarks.parity_timing._comparator import reference_parity, rmse
from benchmarks.parity_timing.registry import method_names
from catalog.scripts.validation_status import reviewed_replay_id

FILES = ("predict-evidence-v1.json", "family-evidence-v1.json", "registry-evidence-v1.json",
         VARIANT_ARTIFACT)
ACCEPTED_REGISTRY = {"pass", "related_comparison", "reference_withdrawn", "native_invariant_required"}
ORIGINAL_REFERENCE_GAPS = {"non_independent_oracle", "optional_runtime_unavailable", "missing_reference"}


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


def audit(directory: Path, crosswalk: dict, revision: str) -> dict:
    """Return exact missing coverage and failed cell IDs with evidence integrity."""
    catalog = set(crosswalk["methods"])
    qualified: set[str] = set()
    observations: dict[str, dict] = {}
    errors: list[str] = []
    verified_arrays: set[str] = set()
    primary: dict[str, dict] = {}
    for filename in FILES:
        path = directory / filename
        if not path.is_file():
            errors.append(f"missing receipt {filename}")
            continue
        data = json.loads(path.read_bytes())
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
                errors.extend(_predict_issues(directory, primary[case_id], profiles[case_id], revision))
        if filename.startswith("family"):
            errors.extend(_family_issues(directory, rows, crosswalk))
            qualified.update(_reviewed_native_replays(rows, crosswalk))
        if filename == VARIANT_ARTIFACT:
            found = Counter(row["scenario"]["id"] for row in rows)
            if found != Counter(case.id for case in VARIANT_SCENARIOS):
                errors.append(f"{filename}: incomplete or duplicate compute-variant scenario IDs")
            for row in rows:
                errors.extend(_variant_issues(row, primary, revision))
        if filename.startswith("registry"):
            found = Counter(row["method"] for row in rows)
            if set(found) != set(method_names()) or any(count != 1 for count in found.values()):
                errors.append(f"{filename}: incomplete or duplicate registry method IDs")
        for row in rows:
            status = row["status"]
            method = row.get("catalog_id") or row.get("method")
            scenario = row.get("scenario", {}).get("id") or row.get("operation")
            if status in {"pass", "expected_refusal", "native_invariant"}:
                if (filename != VARIANT_ARTIFACT and method in catalog
                        and row.get("source_kind") != "frozen_replay"
                        and (status == "pass" or row.get("source_kind") == "analytic_original")):
                    qualified.add(method)
            elif filename.startswith("registry"):
                declaration = crosswalk["methods"].get(method, {}).get("evidence", {})
                original = (declaration.get("qualification") or {}).get("category") == "original"
                if status not in ACCEPTED_REGISTRY and not (original and status in ORIGINAL_REFERENCE_GAPS):
                    errors.append(f"{filename}: {method}/{scenario}: {status}")
            else:
                errors.append(f"{filename}: {method}/{scenario}: {status}")
            refs = list(row.get("scenario", {}).get("inputs", {}).values())
            for operand in row.get("operands", {}).values():
                refs.extend(operand[key] for key in ("output", "axis") if operand.get(key))
            for reference in refs:
                digest = reference["sha256"]
                relative = f"arrays/{digest}.npy"
                artifact = directory / relative
                if reference["path"] != relative or not re.fullmatch(r"[a-f0-9]{64}", digest):
                    errors.append(f"{filename}: invalid array receipt")
                elif digest not in verified_arrays:
                    if not artifact.is_file() or hashlib.sha256(artifact.read_bytes()).hexdigest() != digest:
                        errors.append(f"{filename}: missing or corrupt {relative}")
                    verified_arrays.add(digest)

    missing = sorted(catalog - qualified)
    return {
        "schema_version": 1, "release_sha": revision, "catalog_method_count": len(catalog),
        "qualified_method_count": len(qualified), "qualified_methods": sorted(qualified),
        "missing_methods": missing, "observations": observations, "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    coverage = audit(args.directory, json.loads(args.crosswalk.read_bytes()), args.revision)
    target = args.directory / "coverage-v1.json"
    target.write_text(json.dumps(coverage, indent=2) + "\n")
    print(f"{coverage['qualified_method_count']}/{coverage['catalog_method_count']} catalog methods "
          f"have executed comparison or original-method evidence")
    for error in coverage["errors"]:
        print(error)
    return int(not args.report_only and bool(coverage["errors"] or coverage["missing_methods"]))


if __name__ == "__main__":
    raise SystemExit(main())
