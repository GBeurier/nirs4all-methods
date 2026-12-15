"""Translate reviewed methods and scoped comparison receipts to catalog validation."""

from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.parity_timing.reference_identity import (
    independent_implementation,
    is_owner_reference,
)

REQUIRED_FAILURES = {
    "comparison_missing",
    "divergence",
    "invalid_evidence",
    "invalid_output",
    "fail",
    "execution_error",
    "missing_or_failed",
    "missing_native",
    "missing_native_output",
    "native_error",
    "oracle_error",
}


def reviewed_replay_id(link: dict, row: dict) -> str | None:
    """Identify a replay of the exact reviewed fixture from its owning test."""
    test = row.get("test") or {}
    fixture = row.get("fixture") or {}
    review = link.get("review")
    if (
        review
        and independent_implementation(review)
        and row.get("source_kind") == "frozen_replay"
        and row.get("reference") == review
        and row.get("scenario_ids") == link["scenario_ids"]
        and test.get("case") == link["case"]
        and test.get("source") == link["source"]
        and test.get("suite") in link["ctest_suites"]
        and fixture.get("path") == link["fixture"]
        and fixture.get("sha256") == link["fixture_sha256"]
    ):
        return review["id"]
    return None


def archived_reference(row: dict) -> bool:
    """Identify a stored external answer used as a comparator."""
    return (
        row.get("source_kind") in {"frozen_external", "frozen_output", "frozen_replay"}
        or "frozen_external" in row.get("operands", {})
    )


def reference_comparison(filename: str, row: dict, matched_profile: str | None) -> bool:
    """Identify external references executed during the measured run."""
    operands = row.get("operands", {})
    if archived_reference(row):
        return False
    if filename == "predict-evidence-v1.json":
        return bool(operands.get("sklearn", {}).get("output"))
    if filename == "family-evidence-v1.json":
        return bool(operands.get("r_stats", {}).get("output")) or (
            matched_profile is not None
            and row.get("source_kind") == "independent_reference"
            and bool(row.get("measurements"))
        )
    return False


def direct_native_reference(row: dict, revision: str) -> bool:
    """Require a passing edge from the native C ABI to the selected external implementation."""
    if archived_reference(row):
        return False
    operands = row.get("operands", {})
    native = operands.get("native_c_abi", {})
    if (native.get("language") != "C++" or native.get("status") != "measured"
            or native.get("library_revision") != revision or not native.get("output")
            or not (native.get("native_library_sha256") or native.get("library_sha256"))):
        return False
    reference = row.get("canonical_reference") or ("sklearn" if "sklearn" in operands else None)
    reference_operand = operands.get(reference, {})
    if (reference_operand.get("status") != "measured" or not reference_operand.get("output")
            or reference_operand.get("kind") in {"native", "binding", "pls4all_binding"}):
        return False
    if is_owner_reference(reference, reference_operand.get("library"), reference_operand.get("symbol"),
                          reference_operand.get("predict_symbol"), reference_operand.get("fit_symbol"),
                          reference_operand.get("versions", {}).get("reference_library")):
        return False
    return any(edge["left"] == "native_c_abi" and edge["right"] == reference and edge["status"] == "pass"
               for edge in row.get("comparisons", ()))


def measured_variants(row: dict) -> list[str]:
    """Record measured variants with timing or a witnessed CUDA dispatch."""
    variants = []
    for key, operand in row.get("operands", {}).items():
        if (
            operand.get("status") != "measured"
            or not operand.get("output")
        ):
            continue
        if key == "native_cuda":
            if operand.get("kernel_witness", {}).get("status") == "observed":
                variants.append(key)
            continue
        if not operand.get("timing"):
            continue
        if key in {"native_blas", "native_openmp", "native_blas_openmp"}:
            flags = operand.get("build_capabilities", "")
            if f";blas={int('blas' in key)};openmp={int('openmp' in key)};" in flags:
                variants.append(key)
        elif key in {"python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic"}:
            variants.append(key)
    return sorted(variants)


def method_validation(declaration: dict, cells: list[dict], accepted: bool) -> dict:
    """Separate the reference route from the verdict on the tested configurations."""
    evidence = declaration["evidence"]
    classification = evidence.get("qualification") or {}
    category = classification.get("category")
    references = [row for row in cells if row["direct_reference"]]
    had_archived_reference = any(row.get("archived_reference") for row in cells)
    assertion_only = any(row.get("reference_assertion") for row in cells)
    # A route-specific equation test does not qualify sibling operations
    # such as VIP on the shared variable-selection catalogue entry.
    originals = {
        row["registry_id"] for row in cells
        if row.get("original_test") and row["status"] == "native_invariant"
        and row["source_kind"] == "analytic_original"
    }
    original = bool(originals) and originals == set(evidence.get("registry_ids", ()))
    if category is None and original:
        category = "original"
    if category is None and (references or had_archived_reference or assertion_only):
        category = "reproducible_reference"

    required = {
        profile["id"]
        for profile in evidence["profiles"]
        if profile["kind"]
        in {
            "analytic_original",
            "analytic_witness",
            "independent_reference",
            "frozen_output",
        }
    }
    passed_profiles = {
        row["matched_profile_id"]
        for row in cells
        if row["status"] == "pass"
        or (
            row["source_kind"] == "analytic_original"
            and row["status"] == "native_invariant"
        )
    }
    required.update(
        replay["review"]["id"]
        for replay in evidence.get("discovered_frozen_replays", [])
        if "review" in replay
    )
    if classification.get("profile_id"):
        required.add(classification["profile_id"])
    if category == "original":
        supported = original or any(
            row["matched_profile_id"] is not None
            and row["status"] in {"pass", "native_invariant"}
            and row["source_kind"]
            in {"analytic_original", "analytic_witness"}
            for row in cells
        )
    elif category == "nonreplayable_reference":
        supported = classification.get("profile_id") in passed_profiles
    else:
        supported = any(row["status"] == "pass" for row in references)

    failed = [
        row
        for row in cells
        if row.get("required", True) and row["status"] in REQUIRED_FAILURES
    ]
    if (failed and accepted and supported and required <= passed_profiles
            and all(row.get("reviewed_limit") for row in failed)
            and any(row.get("direct_native_reference") and row["status"] == "pass" for row in references)):
        status = "partial"
        reason = " ".join(dict.fromkeys(row["reviewed_limit"] for row in failed))
    elif failed:
        status = "failed"
        reason = (
            "At least one recorded comparison fell outside its tolerance."
            if any(row["status"] in {"divergence", "fail"} for row in failed)
            else "At least one required calculation returned an error or invalid output."
        )
    elif (
        category is not None and accepted and supported and required <= passed_profiles
    ):
        status = "validated"
        reason = "The required checks passed for the tested configurations."
    else:
        status = "pending"
        if category is None:
            reason = "The comparison reference or validation route still needs review."
        elif assertion_only and not supported and category == "reproducible_reference":
            reason = "The executed reference assertions still need numerical measurements."
        elif had_archived_reference and not supported and category == "reproducible_reference":
            reason = "The external reference still needs to run on the qualification datasets."
        elif missing := required - passed_profiles:
            count = len(missing)
            reason = f"{count} required profile{'s' if count != 1 else ''} still need confirmed results."
        else:
            reason = "The required checks for this method are incomplete."
    return {
        "category": category,
        "status": status,
        "reason": reason,
        "basis_note": classification.get("reason"),
        "variants": sorted({variant for row in cells for variant in row["variants"]}),
    }
