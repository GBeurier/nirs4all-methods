#!/usr/bin/env python3
"""Join catalog evidence declarations to test and comparison receipts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

RECEIPTS = (
    "predict-evidence-v1.json",
    "family-evidence-v1.json",
    "registry-evidence-v1.json",
    "compute-variants-evidence-v1.json",
)
OBSERVED_PASS = {"pass", "native_invariant", "expected_refusal"}


def profile_id(evidence: dict, row: dict, scenario: dict) -> str | None:
    candidate = row.get("profile_id") or scenario.get("id")
    for profile in evidence["profiles"]:
        if (
            profile["id"] == candidate
            and profile["operation"] == row.get("operation")
            and profile["kind"] == row.get("source_kind")
        ):
            return candidate

    native = evidence.get("native_family_profile")
    test = row.get("test")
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

    artifacts = {}
    observations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name in RECEIPTS:
        path = directory / name
        if not path.is_file():
            artifacts[name] = {"status": "missing"}
            continue
        raw = path.read_bytes()
        artifact = json.loads(raw)
        matching = artifact["release_sha"] == revision
        status = "matching" if matching else "different_revision"
        artifacts[name] = {
            "status": status,
            "release_sha": artifact["release_sha"],
            "source_dirty": artifact.get("source_dirty"),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        if not matching:
            continue
        for row in artifact["cells"]:
            method = row.get("catalog_id") or row.get("method")
            identifiers = {method} & catalog.keys()
            if name.startswith("registry"):
                identifiers.update(registry[method] & set(row.get("catalog_ids", [])))
            scenario = row.get("scenario") or {}
            for identifier in sorted(identifiers):
                evidence = catalog[identifier]["evidence"]
                observations[identifier].append(
                    {
                        "artifact": name,
                        "operation": row.get("operation"),
                        "scenario_id": scenario.get("id"),
                        "scenario_ids": row.get("scenario_ids"),
                        "source_kind": row.get("source_kind"),
                        "matched_profile_id": profile_id(evidence, row, scenario),
                        "registry_id": method if name.startswith("registry") else None,
                        "test": row.get("test"),
                        "status": row["status"],
                    }
                )

    gate_path = directory / "coverage-v1.json"
    gate = json.loads(gate_path.read_bytes()) if gate_path.is_file() else {}
    gate_match = gate.get("release_sha") == revision
    eligible = set(gate.get("qualified_methods", [])) if gate_match else set()
    errors = (
        gate.get("errors", []) if gate_match else ["No matching release gate report"]
    )
    methods = {}
    passing_methods = set()
    categories: dict[str, dict[str, int]] = defaultdict(
        lambda: dict(declared=0, observed=0, observed_pass=0, accepted_by_gate=0)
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
        methods[identifier] = {
            "declaration_kind": evidence["kind"],
            "declaration_review_remaining": evidence["remaining"],
            "profile_ids": [profile["id"] for profile in evidence["profiles"]],
            "release_gate_accepted_method": identifier in eligible,
            "observations": cells,
        }

    qualified = (
        eligible == catalog.keys() == passing_methods
        and not errors
        and all(
            row["status"] == "matching" and row["source_dirty"] is False
            for row in artifacts.values()
        )
    )
    return {
        "schema_version": 1,
        "release_sha": revision,
        "catalog_method_count": len(catalog),
        "status": "qualified" if qualified else "incomplete",
        "by_declaration_kind": dict(categories),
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
    args = parser.parse_args()
    data = report(
        json.loads(args.crosswalk.read_bytes()), args.evidence_dir, args.revision
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{data['catalog_method_count']} catalog methods: {data['status']}")
    for kind, counts in sorted(data["by_declaration_kind"].items()):
        print(f"{kind}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
