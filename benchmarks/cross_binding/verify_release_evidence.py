"""Require same-SHA, auditable evidence for all declared Methods catalog IDs."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from benchmarks.cross_binding.qualify_predict import SCENARIOS
from benchmarks.parity_timing.registry import method_names

FILES = ("predict-evidence-v1.json", "family-evidence-v1.json", "registry-evidence-v1.json")
ACCEPTED_REGISTRY = {"pass", "related_comparison", "reference_withdrawn", "native_invariant_required"}


def audit(directory: Path, crosswalk: dict, revision: str) -> dict:
    """Return exact missing coverage and failed cell IDs with evidence integrity."""
    catalog = set(crosswalk["methods"])
    qualified: set[str] = set()
    observations: dict[str, dict] = {}
    errors: list[str] = []
    verified_arrays: set[str] = set()
    for filename in FILES:
        path = directory / filename
        if not path.is_file():
            errors.append(f"missing receipt {filename}")
            continue
        data = json.loads(path.read_bytes())
        if (data.get("schema_version") != 1 or data.get("release_sha") != revision
                or data.get("source_dirty") is not False):
            errors.append(f"{filename}: required clean revision {revision}")
        rows = data.get("cells", [])
        observations[filename] = dict(Counter(row["status"] for row in rows))
        if not rows:
            errors.append(f"{filename}: empty receipt")
        if filename.startswith("predict"):
            expected = {s.id for s in SCENARIOS if "release" in s.profiles}
            found = Counter(row["scenario"]["id"] for row in rows)
            if set(found) != expected or any(count != 1 for count in found.values()):
                errors.append(f"{filename}: incomplete or duplicate release scenario IDs")
        if filename.startswith("registry"):
            found = Counter(row["method"] for row in rows)
            if set(found) != set(method_names()) or any(count != 1 for count in found.values()):
                errors.append(f"{filename}: incomplete or duplicate registry method IDs")
        for row in rows:
            status = row["status"]
            method = row.get("catalog_id") or row.get("method")
            scenario = row.get("scenario", {}).get("id") or row.get("operation")
            if status in {"pass", "expected_refusal", "native_invariant"}:
                if method in catalog and (status == "pass" or row.get("source_kind") == "analytic_original"):
                    qualified.add(method)
            elif not (filename.startswith("registry") and status in ACCEPTED_REGISTRY):
                errors.append(f"{filename}: {method}/{scenario}: {status}")
            refs = list(row.get("scenario", {}).get("inputs", {}).values())
            for operand in row.get("operands", {}).values():
                refs.extend(operand[key] for key in ("output", "axis") if operand.get(key))
            for reference in refs:
                digest = reference["sha256"]
                relative = f"arrays/{digest}.npy"
                artifact = directory / relative
                if reference["path"] != relative or len(digest) != 64:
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
