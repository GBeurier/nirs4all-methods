#!/usr/bin/env python3
"""Project method IDs, declared C operations, generic roles and evidence into JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from catalog_loader import REPO, load_methods
from check_public_declarations import declarations
from generate_estimator_manifest import load_specs
from render_api import abi_version
from validate import (
    NIRS4ALL_DONOR_CATEGORIES,
    NIRS4ALL_DONOR_METHODS,
    PAPER_ONLY_METHODS,
    load_registry_lockfile,
    registry_name_for,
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
    methods = {}
    for method in load_methods():
        identifier = method["method_id"]
        parity = method.get("parity", {})
        profiles = [*parity.get("profiles", []), *spectral.get(identifier, [])]
        registry_name = registry_name_for(identifier, registry)
        registry_declaration = registry[registry_name] if registry_name else None
        reference_notes = ref_metadata.get(registry_name) if registry_name else None
        designation = None
        if identifier in PAPER_ONLY_METHODS:
            designation = "paper_only"
        elif not profiles and (
            method["category"] in NIRS4ALL_DONOR_CATEGORIES
            or identifier in NIRS4ALL_DONOR_METHODS
        ):
            designation = "historical_donor_designation"
        methods[identifier] = {
            "family": method["family"],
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
                "fixtures": parity.get("fixtures", []),
                "tolerance_row": parity.get("tolerance_row"),
                "historical_designation": designation,
                "registry_id": registry_name,
                "registry_declaration": registry_declaration,
                "registry_reference_notes": reference_notes,
            },
        }
    unknown_spectral = spectral.keys() - methods.keys()
    if unknown_spectral:
        raise ValueError(
            f"spectral fixture has unknown method IDs: {sorted(unknown_spectral)}"
        )
    return {"schema_version": 1, "abi": abi_version(), "methods": methods}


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
        key for key, row in data["methods"].items() if not row["evidence"]["profiles"]
    ]
    total = len(data["methods"])
    print(
        f"{total} catalog methods; {total - len(unprofiled)} link explicit profiles; "
        f"{len(unprofiled)} still need explicit profiles. "
        "This check does not run the profiles."
    )
    if args.require_profiles and unprofiled:
        print("\n".join(f"Missing explicit profile: {method}" for method in unprofiled))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
