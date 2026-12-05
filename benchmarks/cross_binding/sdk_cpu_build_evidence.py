# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project CPU builds over recorded SDK recipes and inputs.

A CPU build replays a sealed SDK archive on another build of the same Methods library. The replay shows
that the builds agree on the same recipe and input. It does not witness that an accelerator ran, so it is
recorded as build conformance (`build_conformance.py`) and shown as a variant row only when the run also
recorded a backend call of that build, or when the builds disagree.
"""

from itertools import islice

import numpy as np

from benchmarks.cross_binding.build_conformance import FIELD, TYPED_KINDS, conformance_row
from benchmarks.cross_binding.pipeline_qualification import (
    compare_fold_outputs,
    compare_retention,
    compare_selection,
    diagnostic_fields,
    read_archives,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import BUILDS as DISPATCH

BUILDS = {"blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP"}
HOST = ("python", "numpy", "sdk", "sdk_revision", "sdk_git_commit", "sdk_version", "sdk_source_dirty",
        "language_version", "platform", "sdk_source_sha256", "entrypoint", "n4m", "pls", "mdatools")
RECEIPT_KEYS = {"diagnostics": "diagnosticBuilds", "folds": "partitionBuilds", "retention": "partitionBuilds",
                "selection": "selectionBuilds"}
TESTED_NODES = {"diagnostics": "diagnostic", "folds": "test", "retention": "test", "selection": "test"}
ATOL = RTOL = 1e-12
PREDICTION_ATOL = 1e-8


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


def compare_selector_outputs(actual, expected, *, prediction_atol=PREDICTION_ATOL):
    """Check selected columns, their order, and any downstream prediction."""
    expected_names = [output["name"] for output in expected]
    if expected_names not in (["selected-spectra"], ["selected-spectra", "prediction"]) or (
        [output["name"] for output in actual] != expected_names
    ):
        raise ValueError("Selection outputs have different roles")
    candidate, target = actual[0], expected[0]
    comparison = compare_selection(candidate, target)
    ordered = all(candidate.get(key) == target.get(key) for key in ("selected_columns", "selection_order"))
    projection = all(candidate.get(key) == target.get(key) for key in (
        "values", "dtype", "selected_axis", "selected_axis_unit", "selected_feature_names", "selection_mask",
    ))
    passed = comparison["passed"] and ordered and projection
    comparison.update(order_equal=ordered, projection_equal=projection)
    if len(actual) == 2:
        p, q = actual[1], expected[1]
        if p["sample_ids"] != candidate["sample_ids"] or q["sample_ids"] != target["sample_ids"]:
            raise ValueError("Predictions do not follow the ordered held-out sample IDs")
        observed, reference = (np.asarray(item["values"], dtype=np.float64) for item in (p, q))
        if observed.shape != reference.shape or not observed.size or not (
            np.isfinite(observed).all() and np.isfinite(reference).all()
        ):
            raise ValueError("Invalid held-out prediction shape or values")
        maximum = float(np.abs(observed - reference).max())
        comparison.update(prediction_max_abs_error=maximum, prediction_atol=prediction_atol)
        passed = passed and maximum <= prediction_atol
    return {**comparison, "passed": passed, "status": "pass" if passed else "fail"}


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
    elif kind == "selection":
        return compare_selector_outputs(actual, expected)
    else:
        (candidate,), (reference,) = actual, expected
        return compare_diagnostic_builds(candidate, reference)
    return {**comparison, "status": "pass" if passed else "fail"}


def library_identity(runtime):
    return (runtime.get("methods_revision", runtime.get("library_revision")),
            runtime.get("methods_library_sha256", runtime.get("native_library_sha256", runtime.get("native_sha256"))))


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
    if kind == "selection":
        note = ("Selection order agrees." if comparison["order_equal"] else "Selection order differs.")
        if "prediction_max_abs_error" in comparison:
            note += (f" Held-out prediction max |Δ|: {comparison['prediction_max_abs_error']:.3g} "
                     f"(tolerance {comparison['prediction_atol']:g}).")
        return {"metric": "Selected column disagreements", "value": comparison["membership_differences"],
                "tolerance": 0}, note
    return (
        {"metric": "Max absolute diagnostic difference", "value": comparison["max_abs_error"]},
        f"Floating-point fields use atol={ATOL:g} and rtol={RTOL:g}. Integer fields agree exactly.",
    )


def typed_row(build, archive, candidate, portable, case, revision=None):
    """Recompute one typed CPU-build record of ``case`` from two sealed archive records.

    Each record holds ``run``, ``recipe``, ``result``, ``datasetSha256`` and the ``sha256`` of its archive bytes.
    The build archive must be a replay of the portable one: the same method, recipe, dataset, SDK, host and
    execution route, a run of role ``variant`` on the case's scenario and the requested build, and its own library
    digest, bound to the portable archive by ``source_archive_sha256``. Outside an R host it must also load the
    portable run's Methods revision, and ``revision`` additionally pins it to a release. Raises ``ValueError``
    otherwise, or when the typed outputs cannot be compared.
    """
    kind = case.get("kind")
    if kind not in TYPED_KINDS:
        raise ValueError(f"{kind!r} is not a typed SDK check")
    run, base = candidate["run"], portable["run"]
    runtime, source = run["runtime"], base["runtime"]
    library_revision, digest = library_identity(runtime)
    if (
        build not in BUILDS or runtime.get("build_profile") != build
        or run["method"] != base["method"]
        or (run["role"], run["mode"], run["scenario"]) != ("variant", "in-n4a", case["id"])
        or runtime.get("source_archive_sha256") != portable["sha256"]
        or candidate["datasetSha256"] != portable["datasetSha256"]
        or candidate["recipe"] != portable["recipe"]
        or not library_revision or not digest
        or (revision is not None and library_revision != revision)
        or (portable["recipe"]["language"].casefold() != "r" and library_revision != library_identity(source)[0])
        or execution_route(runtime) != execution_route(source)
        or any(runtime.get(key) != source.get(key) for key in HOST)
    ):
        raise ValueError("CPU build archive differs in its recipe, input, source, role or host")
    comparison = {"kind": kind,
                  **compare_build_outputs(kind, candidate["result"]["outputs"], portable["result"]["outputs"])}
    return conformance_row(build, archive, candidate["sha256"], portable["sha256"], comparison, tuple(comparison))


def witnessed(build, runtime):
    """The backend calls the run recorded for this build, if any."""
    return [call for call in runtime.get("backend_dispatch") or () if call["kind"] in DISPATCH[build][2]]


def build_display(build, host, runtime, kind, comparison, calls):
    """The variant row of a build whose dispatch was witnessed or whose comparison failed."""
    label = BUILDS[build]
    if calls and build == "blas-omp" and len({call["kind"] == "openmp-team" for call in calls}) < 2:
        label += f" build · {'OpenMP' if calls[0]['kind'] == 'openmp-team' else 'BLAS'} observed"
    else:
        label += " build"
    symbols = ", ".join(sorted({call["symbol"] for call in calls}))
    delta, note = measurement(kind, comparison)
    return {
        "name": f"{label} · {symbols}" if calls else f"{label} · dispatch unconfirmed",
        "language": "R" if host == "r" else "Python", "implementationType": "build",
        "version": runtime.get("methods_version", runtime.get("n4m")),
        "status": "measured", "nativeCheck": comparison["status"], "nativeDelta": delta,
        "note": ("Same SDK recipe and input as the portable run. " + note + (
            " Runtime dispatch observed from libn4m during the SDK recipe." if calls
            else " No target dispatch was witnessed; the build differs from portable.")),
    }


def apply_sdk_cpu_builds(root, entries, revision):
    """Record each replayed CPU build as build conformance, recomputed from the sealed paired runs.

    The raw replay receipts stay on the case. A build becomes a variant row only when its run witnessed a
    backend call of that build or its comparison failed (`build_display`); every other build is covered by its
    record alone.
    """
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
            host = primary["recipe"]["language"].casefold()
            if primary["run"]["method"] != method or not library_identity(primary["run"]["runtime"])[1]:
                raise ValueError(f"{method}/{case['id']}: the primary archive is another method or has no digest")
            claims = []
            for receipt in receipts:
                archive = records[receipt["archive"]]
                runtime = archive["run"]["runtime"]
                build = runtime.get("build_profile")
                try:
                    claim = typed_row(build, receipt["archive"], archive, primary, case, revision)
                except ValueError as error:
                    raise ValueError(f"{method}/{case['id']}: {error}") from error
                if any(other["build"] == build for other in claims):
                    raise ValueError(f"{method}/{case['id']}: the {build} build is recorded twice")
                comparison = {key: value for key, value in claim["comparison"].items() if key != "kind"}
                if (claim["sourceArchiveSha256"] != receipt["sourceArchiveSha256"]
                        or comparison != receipt["comparison"]):
                    raise ValueError(f"{method}/{case['id']}: CPU build comparison does not replay")
                claims.append(claim)
                calls = witnessed(build, runtime)
                if calls or claim["comparison"]["status"] != "pass":
                    scenario["variants"].append(
                        build_display(build, host, runtime, case["kind"], claim["comparison"], calls))
                    case.setdefault("variantArchives", []).append({
                        "path": receipt["archive"], "label": BUILDS[build] + " SDK archive",
                    })
            case[FIELD] = claims
