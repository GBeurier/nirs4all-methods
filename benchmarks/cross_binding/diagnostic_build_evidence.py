# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project diagnostic SDK build replays on the recorded inputs."""

from itertools import islice

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import diagnostic_fields, read_archives

BUILDS = {"blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP"}
HOST = ("python", "sdk", "sdk_revision", "sdk_version", "sdk_source_dirty")
ATOL = RTOL = 1e-12


def compare(candidate, portable):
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


def apply_diagnostic_builds(root, entries, revision):
    """Recompute the display rows from the sealed paired runs."""
    jobs = []
    for method, entry in entries.items():
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        jobs.extend((method, case, scenarios[case["id"]]) for case in entry["cases"] if case.get("diagnosticBuilds"))
    pending = iter(jobs)
    sdk = root / "runtime/core/src/index.js"
    yaml = root / "runtime/yaml/index.js"
    while batch := list(islice(pending, 12)):
        names = {path for _, case, _ in batch
                 for path in (case["native"], *(row["archive"] for row in case["diagnosticBuilds"]))}
        paths = {name: (root / name).resolve() for name in sorted(names)}
        if any(not path.is_relative_to(root) or path.suffix != ".n4a" for path in paths.values()):
            raise ValueError("Invalid diagnostic build archive path")
        records = dict(zip(paths, read_archives(list(paths.values()), sdk, "node", packaged_yaml=yaml), strict=True))
        for method, case, scenario in batch:
            primary = records[case["native"]]
            source = primary["run"]["runtime"]
            (expected,) = primary["result"]["outputs"]
            builds = set()
            for receipt in case["diagnosticBuilds"]:
                archive = records[receipt["archive"]]
                run, actual = archive["run"], archive["result"]["outputs"]
                runtime = run["runtime"]
                build = runtime.get("build_profile")
                if (case["kind"] != "diagnostics" or build not in BUILDS or build in builds
                        or primary["run"]["method"] != method or run["method"] != method
                        or (run["role"], run["mode"], run["scenario"]) != ("variant", "in-n4a", case["id"])
                        or runtime.get("source_archive_sha256") != receipt["sourceArchiveSha256"]
                        or receipt["sourceArchiveSha256"] != primary["sha256"]
                        or archive["datasetSha256"] != primary["datasetSha256"]
                        or archive["recipe"] != primary["recipe"]
                        or runtime["methods_revision"] != source["methods_revision"] or source["methods_revision"] != revision
                        or any(runtime.get(key) != source.get(key) for key in (*HOST, "route"))):
                    raise ValueError(f"{method}/{case['id']}: different diagnostic recipe, source or host")
                (output,) = actual
                observed = compare(output, expected)
                if observed != receipt["comparison"]:
                    raise ValueError(f"{method}/{case['id']}: diagnostic build comparison does not replay")
                builds.add(build)
                scenario["variants"].append({
                    "name": BUILDS[build] + " build", "language": "Python", "implementationType": "build",
                    "version": runtime["methods_version"], "status": "measured", "nativeCheck": observed["status"],
                    "nativeDelta": {"metric": "Max absolute diagnostic difference", "value": observed["max_abs_error"]},
                    "note": (f"Same diagnostic SDK recipe and input as the portable run. Floating-point fields use "
                             f"atol={ATOL:g} and rtol={RTOL:g}. Integer fields agree exactly."),
                })
                case.setdefault("variantArchives", []).append({
                    "path": receipt["archive"], "label": BUILDS[build] + " diagnostic archive",
                })
