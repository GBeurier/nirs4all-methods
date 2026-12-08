#!/usr/bin/env python3
"""Stage the approved Methods site from a locally measured release artifact."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "docs" / "_extras"))

from comparison_inventory import native_binding_gaps, validation_inventory

from benchmarks.cross_binding.build_conformance import FIELD as CONFORMANCE
from benchmarks.cross_binding.qualify_compute_variants import (
    CUDA_ARTIFACT,
    verify_cuda_receipt,
)
from benchmarks.cross_binding.wasm_replay_runtimes import (
    verify_preview as verify_wasm_replay_runtimes,
)
from scripts.sdk_release_matrix import (
    MATRIX_RECEIPT,
    gap_message,
    missing_cli_routes,
    shared_fixture_alignment,
    site_matrix,
)

TIMED_RECEIPTS = (
    "predict-evidence-v1.json",
    "family-evidence-v1.json",
    "compute-variants-evidence-v1.json",
    "registry-evidence-v1.json",
    "synthetic-registry-evidence-v1.json",
    "native-variant-registry-diagnostics-v1.json",
    "mb-pls-r-heldout-evidence-v1.json",
)
SDK_SITE_RECEIPT = "sdk-pipeline-site-v1.json"
SITE_SOURCE_RECEIPT = "release-provenance-v1.json"


def site_source_receipt(revision: str, measured: str) -> dict:
    """Keep approved measurements on their original source revision."""
    for sha in (revision, measured):
        if not isinstance(sha, str) or not re.fullmatch(r"[a-f0-9]{40}", sha):
            raise ValueError("Site provenance requires full Git revisions")

    changed = []
    if revision != measured:
        try:
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", measured, revision],
                cwd=ROOT, check=True, capture_output=True,
            )
            result = subprocess.check_output(
                ["git", "diff", "--name-only", "--no-renames", "-z", measured, revision, "--"],
                cwd=ROOT,
            )
        except subprocess.CalledProcessError as error:
            raise ValueError("The measurement revision must be an ancestor of the site source") from error
        changed = sorted(name for name in result.decode("utf-8").split("\0") if name)
        release_tools = {
            ".github/workflows/docs.yml",
            "scripts/sdk_release_matrix.py",
            "scripts/stage_qualified_site.py",
            "scripts/tests/test_sdk_release_matrix.py",
            "scripts/tests/test_stage_qualified_site.py",
        }
        runtime_changes = [
            name for name in changed
            if not name.startswith(("docs/", "benchmarks/")) and name not in release_tools
        ]
        if runtime_changes:
            raise ValueError("Release requires fresh measurements after changes to " + ", ".join(runtime_changes))
    return {"release_sha": revision, "measurement_sha": measured, "changed_files": changed}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def qualified_variant(row, link, case, scenario):
    """Verify the displayed path to each SDK binding, compute variant or portable C++ operand."""
    if row.get("executionRoute") == "native_c_abi":
        operand = case.get("cppNative") or {}
        verdict = row.get("referenceCheck")
        limit = case.get("reviewedLimit")
        return (
            operand.get("archive") == link["path"]
            and (operand.get("bindingComparison") or {}).get("status") == "pass"
            and (operand.get("referenceComparison") or {}).get("status") == verdict
            and (verdict == "pass" or (verdict == "fail" and limit and row.get("reviewedReferenceLimit") == limit))
        )
    return row.get("nativeCheck") == "pass" or (
        row.get("implementationType") == "binding" and scenario.get("reference")
        and not case.get("standaloneControl") and row.get("referenceCheck") == "pass"
    )


def sdk_site_receipt(root: Path, revision: str, methods: set[str]) -> dict:
    """Check that the published SDK index covers the qualified catalog and its archives."""
    index = root / "index.json"
    entries = json.loads(index.read_bytes())
    if set(entries) != methods:
        raise ValueError(f"SDK evidence inventory differs from the release catalog: {sorted(set(entries) ^ methods)}")
    runtimes = {}
    for name in ("core/src/index.js", "core/native/nirs4all_core_wasm_native.js",
                 "core/native/nirs4all_core_wasm_native_bg.wasm",
                 "methods/index.js", "methods/n4m.wasm", "yaml/index.js"):
        asset = root / "runtime" / name
        if not asset.is_file():
            raise ValueError(f"Packaged SDK replay is missing {name}")
        runtimes[name] = sha256(asset)

    counts = dict.fromkeys(("pass", "fail", "informational"), 0)
    standalone_controls = 0
    for method, entry in entries.items():
        cases = {case["id"]: case for case in entry["cases"]}
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        if (len(cases) != len(entry["cases"]) or len(scenarios) != len(entry["scenarios"])
                or cases.keys() != scenarios.keys()
                or not any(scenario["native"]["referenceCheck"] == "pass" for scenario in scenarios.values())):
            raise ValueError(f"{method}: SDK evidence needs unique paired scenarios and at least one passing result")
        for identifier, case in cases.items():
            scenario = scenarios[identifier]
            where = f"{method}/{identifier}"
            status = scenario["native"]["referenceCheck"]
            control = bool(case.get("standaloneControl"))
            if control != bool((scenario.get("reference") or {}).get("standaloneControl")):
                raise ValueError(f"{where}: reference execution mode differs from the displayed comparison")
            standalone_controls += control
            if status not in counts or scenario["status"] != status or case["comparison"]["status"] != status:
                raise ValueError(f"{where}: mismatched or unrecorded SDK verdict")
            if status == "fail" and not (scenario.get("reviewedLimit") and scenario["reviewedLimit"] == case.get("reviewedLimit")):
                raise ValueError(f"{where}: an SDK result exceeds tolerance without a reviewed limit")
            if status == "informational" and not scenario.get("basisNote"):
                raise ValueError(f"{where}: missing explanation for a limited SDK comparison")
            variants, links = scenario.get("variants", ()), case.get("variantArchives", ())
            if len(variants) != len(links) or not all(
                qualified_variant(row, link, case, scenario) for row, link in zip(variants, links, strict=True)
            ):
                raise ValueError(f"{where}: an SDK binding or variant is outside tolerance or unchecked")
            counts[status] += 1
            paths = [case["native"], case["reference"]]
            links = [item for group in ("variantArchives", "libraryArchives") for item in case.get(group, ())]
            paths.extend(item["path"] for item in links)
            if case.get("wasmReplay") is not None and case["wasmReplay"] not in paths:
                raise ValueError(f"{where}: WASM replay must identify one of the recorded archives")
            if len(set(paths)) != len(paths):
                raise ValueError(f"{where}: comparison archive paths must be distinct")
            # Conformance archives may also be displayed variants. Each must be packaged and conform.
            records = case.get(CONFORMANCE, ())
            if any(not isinstance(row, dict) or not isinstance(row.get("archive"), str) for row in records):
                raise ValueError(f"{where}: malformed build conformance record")
            if len({row["archive"] for row in records}) != len(records):
                raise ValueError(f"{where}: build conformance archive paths must be distinct")
            if any((row.get("comparison") or {}).get("status") != "pass" for row in records):
                raise ValueError(f"{where}: a build conformance check is outside tolerance or unchecked")
            owner_archives = [item["sourcePath"] for item in links if item.get("sourcePath")]
            for value in [*paths, *owner_archives, *(row["archive"] for row in records)]:
                path = PurePosixPath(value)
                if (not re.fullmatch(r"[a-zA-Z0-9_./-]+", value)
                        or path.is_absolute() or ".." in path.parts or path.suffix != ".n4a"
                        or not (root / path).is_file()):
                    raise ValueError(f"{where}: missing or invalid SDK archive {value}")
    # Extra measured runtimes are packaged only when a case names one; the receipt of a single-runtime site is unchanged.
    extra_runtimes = verify_wasm_replay_runtimes(root, entries)
    return {
        "release_sha": revision,
        "catalog_method_count": len(methods),
        "scenario_counts": counts,
        "standalone_control_count": standalone_controls,
        "index_sha256": sha256(index),
        "runtime_sha256": runtimes,
        **({"extra_runtime_sha256": extra_runtimes} if extra_runtimes else {}),
    }


def validate_native_inventory(composition: dict, methods: dict) -> None:
    """Recompute the standalone C++ and binding cells in the approved site."""
    rows = [row for group in validation_inventory(composition, methods) for row in group["rows"]]
    if len(rows) != len(methods) or {row["id"] for row in rows} != set(methods):
        raise ValueError("The published standalone inventory differs from the release catalog")
    gaps = {row["id"]: missing for row in rows if (missing := native_binding_gaps(row))}
    if gaps:
        examples = ", ".join(f"{method} ({', '.join(routes)})" for method, routes in list(gaps.items())[:5])
        raise ValueError(f"Standalone binding checks remain on {len(gaps)} methods. Examples include {examples}.")
    incomplete = [row["id"] for row in rows if row["cells"]["native_c_abi"]["state"] not in {"pass", "partial", "na"}
                  or row["status_id"] not in {"validated", "partial"}]
    if incomplete:
        raise ValueError(f"Standalone C++ qualification is incomplete for {', '.join(incomplete[:5])}.")


def validate_site(root: Path, revision: str) -> None:
    static = root / "_static"
    if not (root / "index.html").is_file() or not (root / "matrix.html").is_file():
        raise ValueError("The approved site lacks its catalog entry points")
    if any((static / name).exists() for name in ("bench-data.json", "comparison-archive.json")):
        raise ValueError("The approved site contains a historical comparison snapshot")

    source_path = static / SITE_SOURCE_RECEIPT
    measured = revision
    if source_path.is_file():
        source = json.loads(source_path.read_bytes())
        measured = source["measurement_sha"]
        if source != site_source_receipt(revision, measured):
            raise ValueError("The approved site does not match its release provenance")

    def receipt(filename: str) -> dict:
        data = json.loads((static / filename).read_bytes())
        if data.get("release_sha") != measured or data.get("source_dirty", False):
            raise ValueError(f"{filename} does not describe the clean measurement commit")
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
        or any(method["validation"]["status"] not in {"validated", "partial"} for method in methods.values())
        or coverage["errors"]
        or coverage["missing_methods"]
        or coverage["qualified_method_count"] != total
        or sorted(coverage["qualified_methods"]) != sorted(methods)
    ):
        raise ValueError("The approved site does not contain complete release qualification")
    composition = json.loads((static / "comparison-predict.json").read_bytes())
    validate_native_inventory(composition, methods)
    for filename in TIMED_RECEIPTS:
        data = receipt(filename)
        if sha256(static / filename) != catalog["artifacts"][filename]["sha256"]:
            raise ValueError(f"{filename} differs from the qualified receipt")
        host = data.get("host", {})
        if not (
            host.get("measurement_source") == "local" and host.get("cpu_model") and host.get("os")
        ):
            raise ValueError(f"{filename} requires measurements from a recorded local machine")
    if CUDA_ARTIFACT in catalog["artifacts"] or (static / CUDA_ARTIFACT).is_file():
        path = static / CUDA_ARTIFACT
        cuda = receipt(CUDA_ARTIFACT)
        if sha256(path) != catalog["artifacts"].get(CUDA_ARTIFACT, {}).get("sha256"):
            raise ValueError("The published CUDA evidence differs from the qualified receipt")
        verify_cuda_receipt(path, cuda)
    if receipt(SDK_SITE_RECEIPT) != sdk_site_receipt(static / "pipeline-preview", measured, set(methods)):
        raise ValueError("The reviewed site does not match the packaged SDK evidence")
    matrix = site_matrix(static, measured, composition)
    if not matrix["release_ready"]:
        raise ValueError(gap_message(matrix))
    alignment = shared_fixture_alignment(composition, matrix)
    if alignment["paired"] != alignment["required"]:
        raise ValueError(f"Shared CLI and n4a fixtures need {alignment['required'] - alignment['paired']} verified CLI counterparts")
    if missing := missing_cli_routes(composition, matrix):
        examples = ", ".join(f"{row['method']}/{row['scope']} ({row['route']})" for row in missing[:3])
        raise ValueError(f"{len(missing)} CLI comparisons remain open on the shared fixtures. Examples include {examples}.")
    if receipt(MATRIX_RECEIPT) != json.loads(json.dumps(matrix)):
        raise ValueError("The reviewed site does not match its SDK release matrix")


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
