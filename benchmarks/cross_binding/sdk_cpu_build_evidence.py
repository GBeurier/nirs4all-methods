# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project CPU builds over recorded SDK recipes and inputs.

A CPU build replays a sealed SDK archive on another build of the same Methods library. The replay shows
that the builds agree on the same recipe and input. It does not witness that an accelerator ran, so it is
recorded as build conformance (`build_conformance.py`) and shown as a variant row only when the run also
recorded a backend call of that build, or when the builds disagree.

A scope whose primary SDK archive ran on an accelerated build (CUDA) has no portable baseline. Its *portable
operand* is the same recipe and input replayed on the portable build and recorded as one more conformance record
(`PORTABLE`). Two builds with and without a device legitimately differ in the dispatcher counters of a sweep, which
state where each fit ran. Those counters are then witnesses (`sweep-backend-counters-v1`), not compared values:
every other field keeps its strict comparison.
"""

import filecmp
import json
import shutil
from itertools import islice

import numpy as np

from benchmarks.cross_binding.build_conformance import FIELD, TYPED_KINDS, conformance_row
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    classification_delta,
    compare_fold_outputs,
    compare_retention,
    compare_selection,
    describe_classification,
    diagnostic_fields,
    read_archives,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import BUILDS as DISPATCH

BUILDS = {"blas-on": "BLAS", "omp-on": "OpenMP", "blas-omp": "BLAS + OpenMP"}
PORTABLE = "dev-release"
LABELS = {**BUILDS, PORTABLE: "Portable"}
HOST = ("python", "numpy", "sdk", "sdk_revision", "sdk_git_commit", "sdk_version", "sdk_source_dirty",
        "language_version", "platform", "sdk_source_sha256", "entrypoint", "n4m", "pls", "mdatools")
RECEIPT_KEYS = {"classification": "classificationBuilds", "diagnostics": "diagnosticBuilds",
                "folds": "partitionBuilds", "retention": "partitionBuilds",
                "selection": "selectionBuilds"}
TESTED_NODES = {"classification": "test", "diagnostics": "diagnostic", "folds": "test",
                "retention": "test", "selection": "test"}
ATOL = RTOL = 1e-12
PREDICTION_ATOL = 1e-8
SWEEP = "utilities.sweep"
COUNTER_PROFILE = "sweep-backend-counters-v1"
# The counters of `utilities.sweep` say which backend ran each cross-validation fit.
SWEEP_COUNTERS = frozenset({
    "n_ridge_dual_materialized_cv_fits", "n_pls_moment_host_cv_fits", "n_pls_moment_cuda_device_cv_fits",
    "n_pls_moment_cuda_many_batched_batches", "n_pls_moment_cuda_many_batched_jobs",
})
HOST_FITS, DEVICE_FITS = "n_pls_moment_host_cv_fits", "n_pls_moment_cuda_device_cv_fits"
DEVICE_ONLY = ("n_pls_moment_cuda_many_batched_batches", "n_pls_moment_cuda_many_batched_jobs")


def cuda_capable(runtime):
    """Whether the run's libn4m reports CUDA in the build capabilities it recorded; None when it recorded none."""
    for key in ("methods_build_info", "build_info", "build_capabilities"):
        info = runtime.get(key)
        if isinstance(info, dict) and info.get("schema_version") == 1:
            return info.get("cuda") is True
        if isinstance(info, str) and "n4m-build-capabilities-v1" in info:
            fields = dict(part.split("=", 1) for part in info.strip().split(";")[1:] if "=" in part)
            return fields.get("cuda") == "1"
    return None


def host_counters(device):
    """The counters the same sweep records on a build without CUDA, from those of the build with it.

    Every fit that ran on the device runs on the host, so the total of host and device fits is conserved. No
    device fit or device batch exists, and every other counter keeps its value.
    """
    host = {**device, HOST_FITS: device[HOST_FITS] + device[DEVICE_FITS], DEVICE_FITS: 0}
    host.update(dict.fromkeys(DEVICE_ONLY, 0))
    return host


def counter_witness(actual, expected, device_side):
    """Verify the counters of two builds, only one of which has a device, and return the witness record."""
    observed = {side: {name: int(array[name]) for name in sorted(SWEEP_COUNTERS)}
                for side, array in (("candidate", actual), ("primary", expected))}
    host_side = "primary" if device_side == "candidate" else "candidate"
    required = host_counters(observed[device_side])
    return {"profile": COUNTER_PROFILE, "device_side": device_side, **observed,
            "expected_without_device": required, "passed": observed[host_side] == required}


def compare_diagnostic_builds(candidate, portable, devices=None):
    """Compare named fields in the same diagnostic protocol and sample order.

    ``devices`` says whether the candidate and the primary build have a CUDA device. Only when exactly one has it
    do the dispatcher counters of a sweep stop being compared and become witnesses of their own build: the build
    without a device must record the counters that the other one implies (`host_counters`). Every other field,
    and every field of any other operation or pair of builds, is compared as before.
    """
    for key in ("name", "kind", "operation", "field_sample_ids", "comparison_tolerance"):
        if candidate.get(key) != portable.get(key):
            raise ValueError(f"Different diagnostic {key}")
    actual, expected = diagnostic_fields(candidate), diagnostic_fields(portable)
    if actual.keys() != expected.keys():
        raise ValueError("Different diagnostic output fields")
    split = (candidate.get("operation") == SWEEP and devices is not None and None not in devices
             and devices[0] != devices[1])
    if split and not SWEEP_COUNTERS <= actual.keys():
        raise ValueError("A sweep without its dispatcher counters has no backend witness")
    fields = {}
    for name in sorted(actual):
        a, b = actual[name], expected[name]
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError(f"{name}: different shape or dtype")
        if split and name in SWEEP_COUNTERS:
            if a.shape != () or a.dtype.kind != "i":
                raise ValueError(f"{name}: a dispatcher counter is a single integer")
            continue
        if a.dtype.kind == "f":
            mask = np.isfinite(a) & np.isfinite(b)
            maximum = float(np.abs(a[mask] - b[mask]).max(initial=0))
            passed = bool(np.allclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=True))
        else:
            maximum = max((abs(int(x) - int(y)) for x, y in zip(a.flat, b.flat, strict=True)), default=0)
            passed = maximum == 0
        fields[name] = {"max_abs_error": maximum, "passed": passed}
    result = {
        "status": "pass" if all(row["passed"] for row in fields.values()) else "fail",
        "max_abs_error": max((row["max_abs_error"] for row in fields.values()), default=0),
        "fields": fields,
    }
    if split:
        witness = counter_witness(actual, expected, "candidate" if devices[0] else "primary")
        passed = result["status"] == "pass" and witness["passed"]
        result.update(backend_counters=witness, status="pass" if passed else "fail")
    return result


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


def compare_build_outputs(kind, actual, expected, devices=None):
    if kind == "classification":
        if [row["name"] for row in actual] != [row["name"] for row in expected]:
            raise ValueError("Classifiers exposed different fields across builds")
        return classification_check({"outputs": actual}, {"outputs": expected}, ATOL, "build", "portable")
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
        return compare_diagnostic_builds(candidate, reference, devices)
    return {**comparison, "status": "pass" if passed else "fail"}


def library_identity(runtime):
    return (runtime.get("methods_revision", runtime.get("library_revision")),
            runtime.get("methods_library_sha256", runtime.get("native_library_sha256", runtime.get("native_sha256"))))


def execution_route(runtime):
    return runtime.get("route", runtime.get("engine_receipt"))


def measurement(kind, comparison):
    if kind == "classification":
        return classification_delta(comparison), describe_classification(comparison)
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
    note = f"Floating-point fields use atol={ATOL:g} and rtol={RTOL:g}. Integer fields agree exactly."
    if "backend_counters" in comparison:
        note += (f" The dispatcher counters differ by design between the builds and are verified as witnesses "
                 f"({comparison['backend_counters']['profile']}): "
                 f"{'verified' if comparison['backend_counters']['passed'] else 'not verified'}.")
    return {"metric": "Max absolute diagnostic difference", "value": comparison["max_abs_error"]}, note


def typed_row(build, archive, candidate, portable, case, revision=None):
    """Recompute one typed CPU-build record of ``case`` from two sealed archive records.

    Each record holds ``run``, ``recipe``, ``result``, ``datasetSha256`` and the ``sha256`` of its archive bytes.
    The build archive must be a replay of the portable one: the same method, recipe, dataset, SDK, host and
    execution route, a run of role ``variant`` on the case's scenario and the requested build, and its own library
    digest, bound to the portable archive by ``source_archive_sha256``. Outside an R host it must also load the
    portable run's Methods revision, and ``revision`` additionally pins it to a release. The build may be the
    portable one itself (`PORTABLE`) when the scope's primary archive ran on another library; ``portable`` is then
    that primary archive. Raises ``ValueError`` otherwise, or when the typed outputs cannot be compared.
    """
    kind = case.get("kind")
    if kind not in TYPED_KINDS:
        raise ValueError(f"{kind!r} is not a typed SDK check")
    run, base = candidate["run"], portable["run"]
    runtime, source = run["runtime"], base["runtime"]
    library_revision, digest = library_identity(runtime)
    if (
        build not in LABELS or runtime.get("build_profile") != build
        or run["method"] != base["method"]
        or (run["role"], run["mode"], run["scenario"]) != ("variant", "in-n4a", case["id"])
        or runtime.get("source_archive_sha256") != portable["sha256"]
        or candidate["datasetSha256"] != portable["datasetSha256"]
        or candidate["recipe"] != portable["recipe"]
        or not library_revision or not digest
        or (build == PORTABLE and digest == library_identity(source)[1])
        or (revision is not None and library_revision != revision)
        or (portable["recipe"]["language"].casefold() != "r" and library_revision != library_identity(source)[0])
        or execution_route(runtime) != execution_route(source)
        or any(runtime.get(key) != source.get(key) for key in HOST)
    ):
        raise ValueError("CPU build archive differs in its recipe, input, source, role or host")
    devices = (cuda_capable(runtime), cuda_capable(source)) if kind == "diagnostics" else None
    comparison = {"kind": kind, **compare_build_outputs(
        kind, candidate["result"]["outputs"], portable["result"]["outputs"], devices)}
    return conformance_row(build, archive, candidate["sha256"], portable["sha256"], comparison, tuple(comparison))


def witnessed(build, runtime):
    """The backend calls the run recorded for this build, if any. The portable build has no accelerator to witness."""
    if build == PORTABLE:
        return []
    return [call for call in runtime.get("backend_dispatch") or () if call["kind"] in DISPATCH[build][2]]


def build_display(build, host, runtime, kind, comparison, calls):
    """The variant row of a build whose dispatch was witnessed or whose comparison failed."""
    label = LABELS[build]
    if calls and build == "blas-omp" and len({call["kind"] == "openmp-team" for call in calls}) < 2:
        label += f" build · {'OpenMP' if calls[0]['kind'] == 'openmp-team' else 'BLAS'} observed"
    else:
        label += " build"
    symbols = ", ".join(sorted({call["symbol"] for call in calls}))
    delta, note = measurement(kind, comparison)
    if build == PORTABLE:
        name = f"{label} · differs from the primary run"
        closing = " The portable build disagrees with the accelerated primary run."
        opening = "Same SDK recipe and input as the accelerated primary run. "
    else:
        name = f"{label} · {symbols}" if calls else f"{label} · dispatch unconfirmed"
        closing = (" Runtime dispatch observed from libn4m during the SDK recipe." if calls
                   else " No target dispatch was witnessed; the build differs from portable.")
        opening = "Same SDK recipe and input as the portable run. "
    return {
        "name": name,
        "language": "R" if host == "r" else "Python", "implementationType": "build",
        "version": runtime.get("methods_version", runtime.get("n4m")),
        "status": "measured", "nativeCheck": comparison["status"], "nativeDelta": delta,
        "note": opening + note + closing,
    }


def apply_sdk_cpu_builds(root, entries, revision, *, sdk=None, node="node"):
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
    yaml = root / "runtime/yaml/index.js" if sdk is None else None
    sdk = sdk or root / "runtime/core/src/index.js"
    while batch := list(islice(pending, 12)):
        names = {path for _, case, _, receipts in batch
                 for path in (case["native"], *(row["archive"] for row in receipts))}
        paths = {name: (root / name).resolve() for name in sorted(names)}
        if any(not path.is_relative_to(root) or path.suffix != ".n4a" for path in paths.values()):
            raise ValueError("Invalid SDK CPU build archive path")
        records = dict(zip(paths, read_archives(list(paths.values()), sdk, node, packaged_yaml=yaml), strict=True))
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
                        "path": receipt["archive"], "label": LABELS[build] + " SDK archive",
                    })
            case[FIELD] = claims


def stage_sdk_cpu_builds(root, entries, sources, sdk, node):
    """Attach grouped SDK CPU replays to the same primary archive in a new preview."""
    indexed = {(method, case["id"]): case for method, entry in entries.items() for case in entry["cases"]}
    affected = set()
    attached = 0
    for source in sources:
        source = source.resolve()
        donor = json.loads((source / "index.json").read_bytes())
        for method, entry in donor.items():
            for case in entry["cases"]:
                field = RECEIPT_KEYS.get(case.get("kind"))
                if not field or not (receipts := case.get(field)):
                    continue
                key = method, case["id"]
                target = indexed.get(key)
                if target is None or target.get("kind") != case["kind"]:
                    raise ValueError(f"{method}/{case['id']}: no matching SDK CPU scope")
                existing = {receipt["archive"]: receipt for receipt in target.get(field, ())}
                for receipt in receipts:
                    name = receipt["archive"]
                    origin, destination = (source / name).resolve(), (root / name).resolve()
                    if not origin.is_relative_to(source) or not destination.is_relative_to(root):
                        raise ValueError(f"{name}: invalid SDK CPU archive path")
                    if name in existing or destination.exists():
                        if existing.get(name) == receipt and destination.is_file() and filecmp.cmp(
                            origin, destination, shallow=False
                        ):
                            continue
                        raise ValueError(f"{name}: conflicting staged SDK CPU archive")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(origin, destination)
                    target.setdefault(field, []).append(receipt)
                    existing[name] = receipt
                    affected.add(key)
                    attached += 1
    checks = {}
    for method, case_id in sorted(affected):
        check = checks.setdefault(method, {"cases": [], "scenarios": []})
        check["cases"].append({**indexed[method, case_id], "variantArchives": []})
        check["scenarios"].append({"id": case_id, "variants": []})
    apply_sdk_cpu_builds(root, checks, None, sdk=sdk, node=node)
    return attached
