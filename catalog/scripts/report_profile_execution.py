#!/usr/bin/env python3
"""Join catalog evidence declarations to test and comparison receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.cross_binding.live_role_references import ARTIFACT as LIVE_ROLES
from benchmarks.cross_binding.qualify_compute_variants import (
    CUDA_ARTIFACT,
    verify_cuda_receipt,
)
from benchmarks.cross_binding.qualify_portable_aom import ARTIFACT as PORTABLE_AOM
from benchmarks.cross_binding.qualify_portable_aom import compare as compare_workflow
from benchmarks.cross_binding.qualify_portable_stacks import ARTIFACT as PORTABLE_STACKS
from catalog.scripts.validation_status import (
    archived_reference,
    direct_native_reference,
    measured_variants,
    method_validation,
    reference_comparison,
    reviewed_replay_id,
)

RECEIPTS = (
    "predict-evidence-v1.json",
    "family-evidence-v1.json",
    "registry-evidence-v1.json",
    "compute-variants-evidence-v1.json",
)
HELDOUT = "registry-heldout-evidence-v1.json"
SPECTRAL = "live-spectral-v1.json"
SELECTORS = "registry-selector-evidence-v1.json"
SPLITTERS = "registry-splitter-evidence-v1.json"
MODEL_OBSERVATIONS = "registry-model-observation-evidence-v1.json"
HDBSCAN = "hdbscan-reference-evidence-v1.json"
DIAGNOSTICS_LIVE = "diagnostics-live-evidence-v1.json"
SHAP = "shap-reference-evidence-v1.json"
SCOPED_RECEIPTS = (HELDOUT, SPECTRAL, SELECTORS, SPLITTERS, MODEL_OBSERVATIONS, HDBSCAN, DIAGNOSTICS_LIVE, SHAP, LIVE_ROLES)
REGISTRY = "registry-evidence-v1.json"
SYNTHETIC = "synthetic-registry-evidence-v1.json"
BINDINGS = "binding-role-evidence-v1.json"
DEDICATED = "binding-dedicated-evidence-v1.json"
REGISTRY_VARIANTS = "native-variant-registry-diagnostics-v1.json"
MB_PLS = "mb-pls-r-heldout-evidence-v1.json"
FIXED_STACK_ROLES = "fixed-stack-roles-evidence-v1.json"
REQUIRED_BINDINGS = {"python", "r", "js_wasm", "octave", "rust_linked", "rust_dynamic"}
REFERENCE_POLICY = "live-native-c-abi-v2"
BINDING_FAILURES = {"fail", "failure", "divergence", "error", "invalid_evidence"}
OBSERVED_PASS = {"pass", "native_invariant", "expected_refusal"}


# These standalone measurements exercise the named leaf ABI directly.
PREFLIGHT_LEAVES = {
    "pca_resolved": "diagnostics.preflight_pca",
    "noise_proxy": "diagnostics.preflight_noise_proxy",
    "repeatability": "diagnostics.preflight_repeatability",
    "grouped_snv": "diagnostics.preflight_snv",
    "factor_association": "diagnostics.preflight_factor_association",
}


def profile_id(evidence: dict, row: dict, scenario: dict) -> str | None:
    candidate = row.get("profile_id") or scenario.get("id")
    for profile in evidence["profiles"]:
        kind = row.get("source_kind")
        if (
            kind is None
            and row.get("operands", {}).get("frozen_external")
            and profile.get("fixture_sha256")
            == (scenario.get("fixture") or {}).get("sha256")
        ):
            kind = "frozen_output"
        if (
            profile["id"] == candidate
            and profile["operation"] == row.get("operation")
            and profile["kind"] == kind
        ):
            return candidate

    native = evidence.get("native_family_profile")
    test = row.get("test")
    for replay in evidence.get("discovered_frozen_replays", []):
        if reviewed := reviewed_replay_id(replay, row):
            return reviewed
    if not native or not isinstance(test, dict) or not native.get("profile_id"):
        return None
    if (native["suite"], native["case"], native["kind"], native["operation"]) != (
        test.get("suite"),
        test.get("case"),
        row.get("source_kind"),
        row.get("operation"),
    ):
        return None
    fixture = row.get("fixture") or {}
    if native.get("fixture_sha256") != fixture.get("sha256"):
        return None
    return native["profile_id"]


def report(crosswalk: dict[str, Any], directory: Path, revision: str) -> dict[str, Any]:
    """Report observed cells and the authoritative release-gate result."""
    catalog = crosswalk["methods"]
    registry: dict[str, set[str]] = defaultdict(set)
    for identifier, declaration in catalog.items():
        for alias in declaration["evidence"]["registry_ids"]:
            registry[alias].add(identifier)

    gate_path = directory / "coverage-v1.json"
    gate = json.loads(gate_path.read_bytes()) if gate_path.is_file() else {}
    gate_match = gate.get("release_sha") == revision
    eligible = set(gate.get("qualified_methods", [])) if gate_match else set()
    errors = (
        list(gate.get("errors", []))
        if gate_match
        else ["No matching release gate report"]
    )
    registry_checks = gate.get("registry_checks", {}) if gate_match else {}
    reviewed_limits = gate.get("reviewed_numerical_limits", {}) if gate_match else {}
    artifacts = {}
    observations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    registry_checked = False
    synthetic_checked = False
    scoped = tuple(name for name in SCOPED_RECEIPTS if (directory / name).is_file())
    cuda = (CUDA_ARTIFACT,) if (directory / CUDA_ARTIFACT).is_file() else ()
    for name in (*RECEIPTS, SYNTHETIC, *scoped, *cuda):
        path = directory / name
        if not path.is_file():
            artifacts[name] = {"status": "missing"}
            continue
        raw = path.read_bytes()
        artifact = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        matching = artifact["release_sha"] == revision
        clean = artifact.get("source_dirty") is False
        status = (
            "matching"
            if matching and clean
            else "different_revision"
            if not matching
            else "dirty_source"
        )
        artifacts[name] = {
            "status": status,
            "release_sha": artifact["release_sha"],
            "source_dirty": artifact.get("source_dirty"),
            "sha256": digest,
        }
        if not matching or not clean:
            continue
        if name == CUDA_ARTIFACT:
            verify_cuda_receipt(path, artifact)
        if gate_match and name == "family-evidence-v1.json":
            check = gate.get("family_reference_check", {})
        elif gate_match and name == SPECTRAL:
            if gate.get("family_reference_check"):
                # The verified family receipt already projects these rows.
                continue
            check = gate.get("spectral_check", {})
        else:
            check = registry_checks.get(name, {})
        if check.get("sha256") != digest:
            check = {}
        if name in SCOPED_RECEIPTS and not check:
            artifacts[name]["status"] = "unverified"
            continue
        direct = set(check.get("direct_reference_scenario_ids", []))
        originals = set(check.get("original_scenario_ids", []))
        standalone = direct.intersection(check.get("standalone_scenario_ids", []))
        failed = set(check.get("failed_scenario_ids", []))
        if name == REGISTRY:
            registry_checked = check.get("status") == "checked"
        elif name == SYNTHETIC:
            synthetic_checked = (
                artifact.get("status") == "complete"
                and check.get("status") == "checked"
                and check.get("expected_cell_count") == check.get("observed_cell_count")
                and check.get("observed_cell_count") == len(artifact["cells"]) > 0
            )
        for row in artifact["cells"]:
            method = row.get("catalog_id") or row.get("method")
            identifiers = {method} & catalog.keys()
            if (
                "registry-evidence" in name
                and not identifiers
                and len(registry[method]) == 1
            ):
                identifiers.update(registry[method] & set(row.get("catalog_ids", [])))
            scenario = row.get("scenario") or {}
            scenario_id = scenario.get("id")
            if (name == DIAGNOSTICS_LIVE and scenario_id in direct
                    and method == "diagnostics.preflight_qualification"):
                leaf = PREFLIGHT_LEAVES.get(scenario.get("entry"))
                if leaf in catalog and profile_id(catalog[leaf]["evidence"], row, scenario):
                    identifiers.add(leaf)
            for identifier in sorted(identifiers):
                evidence = catalog[identifier]["evidence"]
                matched_profile = profile_id(evidence, row, scenario)
                status = row["status"]
                if name in SCOPED_RECEIPTS and scenario_id not in direct or name in {REGISTRY, SYNTHETIC} and scenario_id in failed:
                    status = "invalid_evidence" if status in OBSERVED_PASS else status
                observations[identifier].append(
                    {
                        "artifact": name,
                        "operation": row.get("operation"),
                        "scenario_id": scenario_id,
                        "scenario_ids": row.get("scenario_ids"),
                        "source_kind": row.get("source_kind"),
                        "matched_profile_id": matched_profile,
                        "archived_reference": archived_reference(row),
                        "reference_assertion": matched_profile is not None
                        and row.get("source_kind") == "independent_reference"
                        and not row.get("measurements") and not row.get("operands"),
                        "direct_reference": not archived_reference(row) and (
                            scenario_id in direct or reference_comparison(name, row, matched_profile)
                        ),
                        "direct_native_reference": (
                            (name == REGISTRY and scenario_id in standalone and scenario_id not in failed)
                            or ((name in {"predict-evidence-v1.json", "compute-variants-evidence-v1.json"}
                                 or scenario_id in direct) and direct_native_reference(row, revision))
                        ),
                        "required": name not in {REGISTRY, SYNTHETIC}
                        or status
                        in {
                            "missing_native",
                            "missing_native_output",
                            "native_error",
                            "invalid_evidence",
                        }
                        or (evidence.get("qualification") or {}).get("category")
                        not in {
                            "original",
                            "nonreplayable_reference",
                        },
                        "variants": measured_variants(row),
                        "registry_id": row.get("method")
                        if "registry-evidence" in name
                        else None,
                        "test": row.get("test"),
                        "original_test": (row["qualification"]["test"]
                                          if scenario_id in originals and scenario_id not in failed else None),
                        "recorded_status": row["status"],
                        "reviewed_limit": (reviewed_limits.get(scenario_id)
                                           if name in {SPECTRAL, "family-evidence-v1.json"} and scenario_id in direct
                                           else None),
                        "status": status,
                        "reason": row.get("reason"),
                        "failures": row.get("failures", []),
                    }
                )

    if not registry_checked:
        errors.append("A verified complete registry receipt is required for release")
    if not synthetic_checked:
        errors.append(
            "A verified complete synthetic registry campaign is required for release"
        )
    binding_variants = defaultdict(set)
    binding_observations = defaultdict(list)
    for name, binding_path, check in (
        (BINDINGS, directory / BINDINGS, "binding_check"),
        (DEDICATED, directory / "dedicated" / DEDICATED, "dedicated_check"),
    ):
        binding_gate = gate.get(check, {}) if gate_match else {}
        if binding_path.is_file():
            binding_bytes = binding_path.read_bytes()
            binding_digest = hashlib.sha256(binding_bytes).hexdigest()
            binding_data = json.loads(binding_bytes)
            same_source = (
                binding_data["source_revision"] == binding_data["native"]["revision"] == revision
                and not binding_data["source_status"]
            )
            matching = same_source and binding_gate.get("sha256") == binding_digest
            artifacts[name] = {
                "sha256": binding_digest, "release_sha": binding_data["source_revision"],
                "status": "matching" if matching else "unverified",
                "source_dirty": bool(binding_data["source_status"]),
            }
            if same_source:
                for row in binding_data["cells"]:
                    method = row["method_id"]
                    binding_observations[method].append({
                        "artifact": name, "route": row["route"], "status": row["status"],
                        "operation": row.get("operation"), "test": row.get("test"),
                        "reason": row.get("reason"), "verified": matching,
                    })
                    if matching and row["status"] in {"pass", "baseline"}:
                        binding_variants[method].add(row["route"])
            if matching and name == DEDICATED:
                for method, profiles in binding_data.get("scientific_profiles", {}).items():
                    evidence = catalog[method]["evidence"]
                    for profile in profiles:
                        source = {**profile, "profile_id": profile["id"], "source_kind": profile["kind"]}
                        matched = profile_id(evidence, source, {})
                        measurements = binding_data.get("scientific_measurements", {}).get(method, {}).get(profile["id"])
                        observations[method].append(
                            {
                                "artifact": name,
                                "operation": profile["operation"],
                                "scenario_id": profile["id"],
                                "scenario_ids": profile["case_ids"],
                                "source_kind": profile["kind"],
                                "matched_profile_id": matched,
                                "archived_reference": profile["kind"] == "frozen_output",
                                "reference_assertion": matched is not None
                                and profile["kind"] == "independent_reference" and not measurements,
                                "direct_reference": matched is not None
                                and profile["kind"] == "independent_reference" and bool(measurements),
                                "required": True,
                                "variants": ["python"],
                                "registry_id": None,
                                "test": {"path": profile["test"]},
                                "recorded_status": "pass",
                                "status": "pass",
                            }
                        )
        if artifacts.get(name, {}).get("status") != "matching":
            errors.append(f"A verified {name} receipt is required for release")
    variant_path = directory / REGISTRY_VARIANTS
    if variant_path.is_file():
        raw_variants = variant_path.read_bytes()
        variant_digest = hashlib.sha256(raw_variants).hexdigest()
        matching = gate_match and gate.get("registry_variant_check", {}).get("sha256") == variant_digest
        artifacts[REGISTRY_VARIANTS] = {"sha256": variant_digest, "release_sha": revision,
                                        "status": "matching" if matching else "unverified", "source_dirty": False}
        if matching:
            for row in json.loads(raw_variants)["cells"]:
                binding_variants[row["catalog_id"]].update(row["operands"])
    if artifacts.get(REGISTRY_VARIANTS, {}).get("status") != "matching":
        errors.append(f"A verified {REGISTRY_VARIANTS} receipt is required for release")
    mb_pls_path = directory / MB_PLS
    mb_pls_native = set()
    if mb_pls_path.is_file():
        raw_mb_pls = mb_pls_path.read_bytes()
        mb_pls_digest = hashlib.sha256(raw_mb_pls).hexdigest()
        matching = gate_match and gate.get("mb_pls_check", {}).get("sha256") == mb_pls_digest
        artifacts[MB_PLS] = {"sha256": mb_pls_digest, "release_sha": revision,
                            "status": "matching" if matching else "unverified", "source_dirty": False}
        if matching:
            mb_pls_native = {cell["catalog_id"] for cell in json.loads(raw_mb_pls)["cells"]
                             if cell["status"] == "pass" and direct_native_reference(cell, revision)}
    portable_profiles = defaultdict(list)
    named_workflows = defaultdict(list)
    if (path := directory / PORTABLE_AOM).is_file():
        raw = path.read_bytes()
        fingerprint = hashlib.sha256(raw).hexdigest()
        matching = gate_match and gate.get("portable_aom_check", {}).get("sha256") == fingerprint
        artifacts[PORTABLE_AOM] = {"sha256": fingerprint, "release_sha": revision,
                                   "status": "matching" if matching else "unverified", "source_dirty": False}
        if matching:
            workflow = json.loads(raw)
            groups = defaultdict(list)
            for row in workflow["rows"]:
                groups[row["method"], row["scenario"]].append(row)
            for (method, scenario), rows in groups.items():
                native = next(row for row in rows if row["route"] == "cpp")
                bindings = []
                for row in rows:
                    route = row["route"]
                    if route not in REQUIRED_BINDINGS:
                        continue
                    delta = compare_workflow(row["observed"], native["observed"])
                    binding_variants[method].add(route)
                    binding_observations[method].append({
                        "route": route, "operation": "staged selection", "status": "pass",
                        "verified": True, "artifact": PORTABLE_AOM,
                    })
                    bindings.append({"route": route, "differences": delta})
                named_workflows[method].append({
                    "id": scenario, "shape": native["shape"], "screening": native["screening"],
                    "stages": native["stages"], "heldout_rows": native["heldout_rows"],
                    "version": workflow["provenance"]["methods_shared"]["version"],
                    "dag_revision": workflow["dag_revision"], "tolerance": workflow["absolute_tolerance"],
                    "native_control_differences": native["comparison"], "bindings": bindings,
                })
    fixed_stack_path = directory / FIXED_STACK_ROLES
    if fixed_stack_path.is_file():
        raw_fixed_stack = fixed_stack_path.read_bytes()
        fixed_stack_digest = hashlib.sha256(raw_fixed_stack).hexdigest()
        matching = gate_match and gate.get("fixed_stack_roles_check", {}).get("sha256") == fixed_stack_digest
        artifacts[FIXED_STACK_ROLES] = {
            "sha256": fixed_stack_digest, "release_sha": revision,
            "status": "matching" if matching else "unverified", "source_dirty": False,
        }
        if matching:
            for row in json.loads(raw_fixed_stack)["cells"]:
                portable_profiles[row["method_id"]].append({
                    "artifact": FIXED_STACK_ROLES,
                    "profile_id": row["profile_id"],
                    "route": row["route"],
                    "status": row["status"],
                    "max_absolute_differences": row["max_absolute_differences"],
                })
    portable_stacks = defaultdict(list)
    stack_check = gate.get("portable_stack_check", {}) if gate_match else {}
    if (path := directory / PORTABLE_STACKS).is_file():
        fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        matching = stack_check.get("sha256") == fingerprint
        artifacts[PORTABLE_STACKS] = {"sha256": fingerprint, "release_sha": revision,
                                     "status": "matching" if matching else "unverified", "source_dirty": False}
        if matching:
            for case in stack_check["scenarios"]:
                method = case["method"]
                portable_stacks[method].append(case)
                for host in case["hosts"]:
                    route = "js_wasm" if host["host"] == "wasm" else host["host"]
                    if route not in REQUIRED_BINDINGS:
                        continue
                    binding_variants[method].add(route)
                    binding_observations[method].append({
                        "route": route, "operation": "fit_predict", "status": "pass",
                        "test": case["profile"], "verified": True, "artifact": PORTABLE_STACKS,
                    })
    methods = {}
    passing_methods = set()
    categories: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "declared": 0,
            "observed": 0,
            "observed_pass": 0,
            "accepted_by_gate": 0,
        }
    )
    for identifier, declaration in catalog.items():
        evidence = declaration["evidence"]
        cells = observations.get(identifier, [])
        passed = any(cell["status"] in OBSERVED_PASS for cell in cells)
        if passed:
            passing_methods.add(identifier)
        state = categories[evidence["kind"]]
        state["declared"] += 1
        state["observed"] += bool(cells)
        state["observed_pass"] += passed
        state["accepted_by_gate"] += identifier in eligible
        validation = method_validation(declaration, cells, identifier in eligible)
        native_reference = identifier in mb_pls_native or any(
            cell["status"] == "pass" and cell.get("direct_native_reference") for cell in cells
        )
        binding_checks = binding_observations[identifier]
        failed_bindings = sorted({
            check["route"] for check in binding_checks if check["status"] in BINDING_FAILURES
        })
        missing_bindings = sorted(REQUIRED_BINDINGS - binding_variants[identifier])
        if failed_bindings and validation["status"] != "failed":
            validation.update(status="failed", reason=f"Binding checks failed: {', '.join(failed_bindings)}.")
        elif missing_bindings and validation["status"] in {"validated", "partial"}:
            validation.update(status="pending", reason="Binding conformance is incomplete.")
        elif (validation["status"] in {"validated", "partial"} and validation["category"] == "reproducible_reference"
              and not native_reference):
            validation.update(status="pending", reason="The direct native C ABI comparison against the external reference is missing.")
        validation["variants"] = sorted(set(validation["variants"]) | binding_variants[identifier])
        methods[identifier] = {
            "family": declaration["family"],
            "method_group": declaration.get("category", identifier.split(".")[0]),
            "validation": validation,
            "declaration_kind": evidence["kind"],
            "declaration_review_remaining": evidence["remaining"],
            "profile_ids": [profile["id"] for profile in evidence["profiles"]],
            "release_gate_accepted_method": identifier in eligible,
            "direct_native_reference": native_reference,
            "missing_bindings": missing_bindings,
            "binding_checks": binding_checks,
            "portable_binding_profiles": portable_profiles[identifier],
            "named_workflow_scenarios": named_workflows[identifier],
            "portable_stack_scenarios": portable_stacks[identifier],
            "observations": cells,
        }

    validation = [row["validation"] for row in methods.values()]
    validation_summary = {
        "by_category": dict(
            Counter(row["category"] or "unresolved" for row in validation)
        ),
        "by_status": dict(Counter(row["status"] for row in validation)),
    }
    qualified = (
        eligible == catalog.keys() == passing_methods
        and all(row["status"] in {"validated", "partial"} for row in validation)
        and not errors
        and all(
            row["status"] == "matching" and row["source_dirty"] is False
            for row in artifacts.values()
        )
    )
    return {
        "schema_version": 1,
        "reference_policy": REFERENCE_POLICY,
        "release_sha": revision,
        "catalog_method_count": len(catalog),
        "status": "qualified" if qualified else "incomplete",
        "by_declaration_kind": dict(categories),
        "validation_summary": validation_summary,
        "artifacts": artifacts,
        "release_gate_errors": errors,
        "methods": methods,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with an error if the catalog is incomplete, after writing the report.",
    )
    args = parser.parse_args()
    data = report(
        json.loads(args.crosswalk.read_bytes()), args.evidence_dir, args.revision
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{data['catalog_method_count']} catalog methods: {data['status']}")
    for status, count in sorted(data["validation_summary"]["by_status"].items()):
        print(f"{status}: {count}")
    for kind, counts in sorted(data["by_declaration_kind"].items()):
        print(f"{kind}: {counts}")
    return int(args.strict and data["status"] != "qualified")


if __name__ == "__main__":
    raise SystemExit(main())
