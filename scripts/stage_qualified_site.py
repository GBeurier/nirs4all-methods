#!/usr/bin/env python3
"""Stage the approved Methods site from a locally measured release artifact."""

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path

TIMED_RECEIPTS = (
    "predict-evidence-v1.json",
    "compute-variants-evidence-v1.json",
    "registry-evidence-v1.json",
    "synthetic-registry-evidence-v1.json",
    "native-variant-registry-diagnostics-v1.json",
    "mb-pls-r-heldout-evidence-v1.json",
)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_site(root: Path, revision: str) -> None:
    static = root / "_static"
    if not (root / "index.html").is_file() or not (root / "matrix.html").is_file():
        raise ValueError("The approved site lacks its catalog entry points")
    if any((static / name).exists() for name in ("bench-data.json", "comparison-archive.json")):
        raise ValueError("The approved site contains a historical comparison snapshot")

    def receipt(filename: str) -> dict:
        data = json.loads((static / filename).read_bytes())
        if data.get("release_sha") != revision or data.get("source_dirty", False):
            raise ValueError(f"{filename} does not describe the clean release commit")
        return data

    coverage = receipt("coverage-v1.json")
    catalog = receipt("catalog-execution-v1.json")
    methods = catalog["methods"]
    total = len(methods)
    if (
        not total
        or catalog["status"] != "qualified"
        or catalog["release_gate_errors"]
        or catalog["catalog_method_count"] != total
        or any(method["validation"]["status"] != "validated" for method in methods.values())
        or coverage["errors"]
        or coverage["missing_methods"]
        or coverage["qualified_method_count"] != total
        or sorted(coverage["qualified_methods"]) != sorted(methods)
    ):
        raise ValueError("The approved site does not contain complete release qualification")
    for filename in (*TIMED_RECEIPTS, "family-evidence-v1.json"):
        data = receipt(filename)
        if sha256(static / filename) != catalog["artifacts"][filename]["sha256"]:
            raise ValueError(f"{filename} differs from the qualified receipt")
        host = data.get("host", {})
        if filename in TIMED_RECEIPTS and not (
            host.get("measurement_source") == "local" and host.get("cpu_model") and host.get("os")
        ):
            raise ValueError(f"{filename} requires measurements from a recorded local machine")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--sha256", required=True, help="SHA-256 of the visually reviewed site archive")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("--revision requires the full lowercase Git SHA")
    if not re.fullmatch(r"[a-f0-9]{64}", args.sha256):
        parser.error("--sha256 requires the reviewed archive's lowercase SHA-256")
    try:
        if sha256(args.archive) != args.sha256:
            raise ValueError("Site archive differs from the visually reviewed archive")
        args.destination.mkdir(parents=True, exist_ok=False)
        with tarfile.open(args.archive, "r:gz") as archive:
            archive.extractall(args.destination, filter="data")
        validate_site(args.destination, args.revision)
    except (OSError, KeyError, TypeError, ValueError, tarfile.TarError) as error:
        parser.exit(1, f"Could not stage the approved Methods site: {error}\n")
    print(f"Staged the approved, locally measured Methods site for {args.revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
