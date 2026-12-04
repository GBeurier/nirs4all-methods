# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project CPU builds over recorded SDK recipes and inputs."""

from itertools import islice

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    compare_fold_outputs, compare_retention, diagnostic_fields, read_archives,
)

BUILDS = {"blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP"}
HOST = ("python", "numpy", "sdk", "sdk_revision", "sdk_git_commit", "sdk_version", "sdk_source_dirty")
RECEIPT_KEYS = {"diagnostics": "diagnosticBuilds", "folds": "partitionBuilds", "retention": "partitionBuilds"}
TESTED_NODES = {"diagnostics": "diagnostic", "folds": "test", "retention": "test"}
ATOL = RTOL = 1e-12


def compare_diagnostic_builds(candidate, portable):
    """Compare named fields in the same diagnostic protocol and sample order."""
    for key in ("name", "kind", "operation", "field_sample_ids", "comparison_tolerance"):
        if candidate.get(key) != portable.get(key):
            raise ValueError(f"Different diagnostic {key}")
    actual, expected = diagnostic_fields(candidate), diagnostic_fields(portable)
    if actual.keys() != expected.keys():
        raise ValueError("Different diagnostic output fields")
    fields = {}
    for name in sorted(actual):
        a, b = actual[name], expected[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{name}: different shape or dtype")
        if a.dtype.kind == "f":
            mask = np.isfinite(a) & np.isfinite(b)
            maximum = float(np.abs(a[mask] - b[mask]).max(initial=0))
            passed = bool(np.allclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=True))
        else:
            maximum = max((abs(int(x) - int(y)) for x, y in zip(a.flat, b.flat, strict=True)), default=0)
            passed = maximum == 0
        fields[name] = {"max_abs_error": maximum, "passed": passed}
    return {
        "status": "pass" if all(row["passed"] for row in fields.values()) else "fail",
        "max_abs_error": max(row["max_abs_error"] for row in fields.values()),
        "fields": fields,
    }


def compare_build_outputs(kind, actual, expected):
    if kind == "folds":
        comparison = compare_fold_outputs(actual, expected)
        passed = comparison["passed"] and comparison["order_differences"] == 0
    elif kind == "retention":
        (candidate,), (reference,) = actual, expected
        comparison = compare_retention(candidate, reference)
        if comparison["passed"] and candidate["retained_ids"] != reference["retained_ids"]:
            raise ValueError("Identical calibration masks produced different ordered rows")
        passed = comparison["passed"]
    else:
        (candidate,), (reference,) = actual, expected
        return compare_diagnostic_builds(candidate, reference)
    return {**comparison, "status": "pass" if passed else "fail"}


def library_identity(runtime):
    return (runtime.get("methods_revision", runtime.get("library_revision")),
            runtime.get("methods_library_sha256", runtime.get("native_library_sha256")))


def execution_route(runtime):
    return runtime.get("route", runtime.get("engine_receipt"))


def measurement(kind, comparison):
    if kind == "folds":
        return (
            {"metric": "Fold assignments changed", "value": comparison["membership_differences"], "tolerance": 0},
            f"Within-fold order changes against the portable run: {comparison['order_differences']}.",
        )
    if kind == "retention":
        return (
            {"metric": "Calibration mask disagreements", "value": comparison["membership_differences"], "tolerance": 0},
            "The SDK checks that the held-out test partition remains intact.",
        )
    return (
        {"metric": "Max absolute diagnostic difference", "value": comparison["max_abs_error"]},
        f"Floating-point fields use atol={ATOL:g} and rtol={RTOL:g}. Integer fields agree exactly.",
    )


def apply_sdk_cpu_builds(root, entries, revision):
    """Recompute the display rows from the sealed paired runs."""
    jobs = []
    for method, entry in entries.items():
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        for case in entry["cases"]:
            if receipts := case.get(RECEIPT_KEYS.get(case.get("kind"), "")):
                jobs.append((method, case, scenarios[case["id"]], receipts))
    pending = iter(jobs)
    sdk = root / "runtime/core/src/index.js"
    yaml = root / "runtime/yaml/index.js"
    while batch := list(islice(pending, 12)):
        names = {path for _, case, _, receipts in batch
                 for path in (case["native"], *(row["archive"] for row in receipts))}
        paths = {name: (root / name).resolve() for name in sorted(names)}
        if any(not path.is_relative_to(root) or path.suffix != ".n4a" for path in paths.values()):
            raise ValueError("Invalid SDK CPU build archive path")
        records = dict(zip(paths, read_archives(list(paths.values()), sdk, "node", packaged_yaml=yaml), strict=True))
        for method, case, scenario, receipts in batch:
            primary = records[case["native"]]
            source = primary["run"]["runtime"]
            expected = primary["result"]["outputs"]
            builds = set()
            for receipt in receipts:
                archive = records[receipt["archive"]]
                run, actual = archive["run"], archive["result"]["outputs"]
                runtime = run["runtime"]
                build = runtime.get("build_profile")
                if (build not in BUILDS or build in builds
                        or primary["run"]["method"] != method or run["method"] != method
                        or (run["role"], run["mode"], run["scenario"]) != ("variant", "in-n4a", case["id"])
                        or runtime.get("source_archive_sha256") != receipt["sourceArchiveSha256"]
                        or receipt["sourceArchiveSha256"] != primary["sha256"]
                        or archive["datasetSha256"] != primary["datasetSha256"]
                        or archive["recipe"] != primary["recipe"]
                        or library_identity(runtime)[0] != revision or library_identity(source)[0] != revision
                        or execution_route(runtime) != execution_route(source)
                        or any(runtime.get(key) != source.get(key) for key in HOST)):
                    raise ValueError(f"{method}/{case['id']}: different CPU build recipe, source or host")
                observed = compare_build_outputs(case["kind"], actual, expected)
                if observed != receipt["comparison"]:
                    raise ValueError(f"{method}/{case['id']}: CPU build comparison does not replay")
                builds.add(build)
                delta, note = measurement(case["kind"], observed)
                scenario["variants"].append({
                    "name": BUILDS[build] + " build", "language": "Python", "implementationType": "build",
                    "version": runtime["methods_version"], "status": "measured", "nativeCheck": observed["status"],
                    "nativeDelta": delta,
                    "note": f"Same SDK recipe and input as the portable run. {note}",
                })
                case.setdefault("variantArchives", []).append({
                    "path": receipt["archive"], "label": BUILDS[build] + " SDK archive",
                })
