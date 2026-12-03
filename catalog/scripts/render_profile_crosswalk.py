#!/usr/bin/env python3
"""Project method IDs, declared C operations, generic roles and evidence into JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from catalog_loader import REPO, load_methods
from check_public_declarations import declarations
from generate_estimator_manifest import load_specs
from linked_evidence import discovered_frozen_replays, linked_tests
from render_api import abi_version
from validate import (
    NIRS4ALL_DONOR_CATEGORIES,
    NIRS4ALL_DONOR_METHODS,
    PAPER_ONLY_METHODS,
    QUALIFICATION_KINDS,
    infra_abi_symbols,
    load_registry_lockfile,
    registry_names_for,
)

SPECTRAL_FIXTURE = Path("parity/fixtures/spectral_conversions_external_v1.json")
SPECTRAL_TEST = (
    "bindings/python/tests/test_spectral_conversions.py:test_matches_external_reference"
)
REFERENCE_SNAPSHOT = REPO / "docs/_extras/method_truth_sources.json"


def spectral_profiles() -> dict[str, list[dict[str, Any]]]:
    """Project the external scenarios that the installed Python route replays."""
    raw = (REPO / SPECTRAL_FIXTURE).read_bytes()
    fixture = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    by_method: dict[str, list[dict[str, Any]]] = {}
    for case in fixture["cases"]:
        profile = {
            "id": case["name"],
            "operation": "fit_transform",
            "kind": "frozen_output",
            "reference": case["reference"],
            "versions": fixture["versions"],
            "params": case["params"],
            "fixture": SPECTRAL_FIXTURE.as_posix(),
            "fixture_sha256": digest,
            "test": SPECTRAL_TEST,
            "metric": "Per element absolute error <= atol + rtol * abs(reference)",
            "rtol": case["rtol"],
            "atol": case["atol"],
            "output": ["transformed"],
        }
        if "expected_axis" in case:
            profile["axis_rtol"] = case["axis_rtol"]
            profile["output"].append("axis")
        by_method.setdefault(case["method_id"], []).append(profile)
    return by_method


def native_profiles() -> dict[str, dict[str, Any]]:
    """Project the registered CTest fixtures from the family evidence producer."""
    path = REPO / "parity/fixtures/native_evidence_profiles_v1.json"
    declarations = json.loads(path.read_text(encoding="utf-8"))["methods"]
    for row in declarations.values():
        if row["fixture"]:
            fixture = (REPO / row["fixture"]).read_bytes()
            row["fixture_sha256"] = hashlib.sha256(fixture).hexdigest()
            data = json.loads(fixture)
            filters = row.get("case_filter", {})
            row["scenario_ids"] = [
                case["name"]
                for case in data["cases"]
                if all(
                    key in case and (value is None or case[key] == value)
                    for key, value in filters.items()
                )
            ]
            row["reference"] = data.get("reference", data.get("references"))
            if "generator" in data:
                row["generator"] = data["generator"]
            row["versions"] = {
                name: value for name, value in data.items() if name.endswith("_version")
            }
        row["producer"] = "benchmarks.cross_binding.family_evidence"
        if "operation" in row:
            continue
        row.setdefault(
            "operation",
            {
                "frozen_output": "transform",
                "frozen_indices": "split",
                "frozen_external": "cluster",
                "analytic_original": "gradient",
            }[row["kind"]],
        )
    return declarations


def registry_profiles(
    names: list[str], lock: dict[str, Any], metadata: dict[str, Any]
) -> list[dict[str, Any]]:
    profiles = []
    for name in names:
        declaration = lock[name]
        references = metadata.get(name, {})
        for reference_id, reference in sorted(references.items()):
            profiles.append(
                {
                    "registry_id": name,
                    "reference_id": reference_id,
                    "kind": "registry_reference_declared",
                    "reference": reference,
                    "output": declaration.get("prediction_key"),
                    "metric": "rmse_rel",
                    "tolerance": declaration.get("rmse_rel_tol"),
                    "command": [
                        "python",
                        "parity/scripts/per_method_parity.py",
                        name,
                        "--reference",
                        reference["id"],
                    ],
                    "producer": "benchmarks.cross_binding.registry_evidence",
                }
            )
    return profiles


def crosswalk() -> dict[str, Any]:
    """Join owner declarations. Each profile still requires an execution receipt."""
    symbols = declarations()
    generic_roles = {spec["method_id"]: spec for spec in load_specs()}
    for spec in generic_roles.values():
        for param in spec["params"]:
            for bound in ("min", "max"):
                if math.isnan(param[bound]):
                    param[bound] = None
            if param["default"] is not None:
                # The runtime can use NaN as an unset sentinel, distinct
                # from a missing default. JSON numbers must be finite.
                param["default"] = [
                    value if math.isfinite(value) else str(value)
                    for value in param["default"]
                ]

    registry = load_registry_lockfile()
    if not registry:
        raise ValueError("registry reference lockfile is missing or empty")
    ref_metadata = json.loads(REFERENCE_SNAPSHOT.read_text(encoding="utf-8"))["methods"]
    spectral = spectral_profiles()
    native = native_profiles()
    method_rows = load_methods()
    shared_symbols = infra_abi_symbols()
    tests = linked_tests(method_rows, shared_symbols)
    frozen_replays = discovered_frozen_replays(method_rows, shared_symbols)
    methods = {}
    seen_registry = set()
    for method in method_rows:
        identifier = method["method_id"]
        parity = method.get("parity", {})
        profiles = [*parity.get("profiles", []), *spectral.get(identifier, [])]
        registry_names = registry_names_for(identifier, registry)
        seen_registry.update(registry_names)
        primary_registry = registry_names[0] if registry_names else None
        registered_references = registry_profiles(
            registry_names, registry, ref_metadata
        )
        owner_tests = tests.get(identifier, [])
        native_profile = native.get(identifier)
        replay_links = frozen_replays.get(identifier, [])
        reason = None
        if (
            native_profile
            or any(profile["kind"] in QUALIFICATION_KINDS for profile in profiles)
            or any("review" in replay for replay in replay_links)
        ):
            kind = "explicit_profile"
        elif profiles:
            kind = "self_regression_only"
            reason = "Add an independent reference, frozen output or analytic witness."
        elif registered_references:
            kind = "registry_reference_declared"
            reason = "Review availability, independence and comparison receipt."
        elif replay_links:
            kind = "frozen_replay_link"
            reason = "Review reference identity, tolerance and checked outputs."
        elif identifier in PAPER_ONLY_METHODS:
            kind = "literature_only"
            reason = "Declare a runnable analytic witness or licensed frozen output."
        elif owner_tests:
            kind = "owner_test_link"
            reason = "Identify the numerical assertion, scenario and metric."
        elif parity.get("fixtures"):
            kind = "fixture_link"
            reason = (
                "Identify the replay entry point and review its comparison contract."
            )
        else:
            kind = "unresolved"
            reason = (
                "Trace the historical donor or supply a named analytic/frozen witness."
            )
        historical_donor_designation = (
            method["category"] in NIRS4ALL_DONOR_CATEGORIES
            or identifier in NIRS4ALL_DONOR_METHODS
        )
        methods[identifier] = {
            "family": method["family"],
            "category": method["category"],
            "fq_name": method["fq_name"],
            "legacy_ids": method["legacy_ids"],
            "since_abi": method["since_abi"],
            "feature_flags": method.get("feature_flags", []),
            "binding_declarations": method.get("bindings", {}),
            "c_operations": {
                symbol: {"header": header.as_posix(), "signature": signature}
                for symbol in method["abi_symbols"]
                for header, signature in [symbols[symbol]]
            },
            "generic_role": generic_roles.get(identifier),
            "evidence": {
                "profiles": profiles,
                "qualification": parity.get("qualification"),
                "fixtures": parity.get("fixtures", []),
                "tolerance_row": parity.get("tolerance_row"),
                "kind": kind,
                "remaining": reason,
                "historical_donor_designation": historical_donor_designation,
                "registry_id": primary_registry,
                "registry_ids": registry_names,
                "registry_declarations": {
                    name: registry[name] for name in registry_names
                },
                "registry_profiles": registered_references,
                "native_family_profile": native_profile,
                "discovered_frozen_replays": replay_links,
                "owner_test_links": owner_tests,
            },
        }
    unknown_fixtures = (spectral.keys() | native.keys()) - methods.keys()
    if unknown_fixtures:
        raise ValueError(
            f"Evidence fixtures have unknown method IDs: {sorted(unknown_fixtures)}"
        )
    if unmapped := registry.keys() - seen_registry:
        raise ValueError(f"Registry IDs lack a method mapping: {sorted(unmapped)}")
    counts = Counter(row["evidence"]["kind"] for row in methods.values())
    return {
        "schema_version": 1,
        "abi": abi_version(),
        "coverage": counts,
        "methods": methods,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="write the JSON crosswalk to this path"
    )
    parser.add_argument(
        "--require-profiles",
        action="store_true",
        help="fail if any method has no explicit, reproducible profile declaration",
    )
    args = parser.parse_args()
    data = crosswalk()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    unprofiled = [
        key
        for key, row in data["methods"].items()
        if row["evidence"]["kind"] != "explicit_profile"
    ]
    total = len(data["methods"])
    counts = dict(sorted(data["coverage"].items()))
    print(f"{total} catalog methods by evidence declaration: {counts}")
    print(f"{len(unprofiled)} still need explicit profiles. No profiles ran.")
    if args.require_profiles and unprofiled:
        print("\n".join(f"Missing explicit profile: {method}" for method in unprofiled))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
