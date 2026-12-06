# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Record each SDK build's numerical conformance apart from its displayed variant rows.

A prediction case refits one archived recipe on the portable build and on each
candidate build. Every run is sealed in its own ``.n4a`` archive. A *variant row*
is a display claim: it is shown only when the witness observed a relevant
backend call. A *conformance record* is a verification claim: it states that the
sealed archive of a build reproduces the portable archive's predictions on the
same inputs, and says nothing about dispatch. A build without a dispatched
backend therefore still has its comparison recorded and replayable.

The additive case field ``buildConformance`` is defined here once. Each record
names the build archive and the portable archive by SHA-256 and carries the
comparison. Any consumer, with or without Core, recomputes the record from the
two sealed archives with `build_row` and accepts it only when `rows_agree`.

Two profiles say what the portable archive is. A prediction case seals its
portable run beside the builds, so every pinned runtime field is shared. An
*archive replay* (``archive-replay-v1``) replays an archive sealed earlier, which
cannot carry fields it never recorded. The build archive then names the replayed
archive by its SHA-256 (``input_archive_sha256``), the owner and SDK identity of
both archives must agree, and the tolerance is the profile constant, not a value
either archive declares.

A *typed* record covers the SDK checks that have no prediction values: fold sets,
selected columns, kept calibration rows and diagnostic fields. Its comparison is
the owner's typed comparison of the two archives' outputs, and names that check in
``kind``. Everything else is the same record: the archives are named by SHA-256,
the matrix recomputes the comparison from them and the record makes no dispatch
claim. ``typed_row`` in ``sdk_cpu_build_evidence`` validates and recomputes it.
"""

from __future__ import annotations

import math
import re

import numpy as np

from benchmarks.parity_timing._comparator import align_outputs, reference_parity

FIELD = "buildConformance"
PORTABLE = "dev-release"
# Runtime fields a build archive shares with the portable archive of its case.
PINNED_RUNTIME = (
    "library_revision", "qualification_source_sha256", "input_archive_sha256",
    "methods_version", "abi_version", "sdk_version", "variant_tolerance",
)
PROFILE = "conformance_profile"
REPLAY = "archive-replay-v1"
REPLAY_TOLERANCE = 1e-10
# Identity an earlier SDK archive records and a replay must keep: owner build, SDK and interpreter.
REPLAY_PINNED_RUNTIME = (
    "library_revision", "methods_version", "abi_version", "sdk", "sdk_version", "sdk_git_commit",
    "engine", "entrypoint", "python", "numpy",
)
COMPARISON_KEYS = ("metric", "value", "tolerance", "max_absolute_difference", "status")
# The SDK checks whose record carries a typed comparison instead of a relative RMSE.
TYPED_KINDS = ("diagnostics", "folds", "retention", "selection")
ROW_KEYS = {"build", "archive", "archiveSha256", "sourceArchiveSha256", "comparison"}
SHA256 = re.compile(r"[a-f0-9]{64}")


def matched_values(output: dict, expected: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return two outputs' values once their identities and array shapes agree exactly.

    Every field but ``values`` (name, sample identities, axes, declared shape and
    so on) must be equal. The arrays must be finite and have the very same shape,
    which also equals the declared one and the sample count when those are
    recorded. A vector and a single-column array are different outputs here, so a
    difference of the two can never broadcast.
    """
    if output.get("sample_ids") != expected.get("sample_ids"):
        raise ValueError("Builds returned different sample identities")
    if {key: value for key, value in output.items() if key != "values"} != {
        key: value for key, value in expected.items() if key != "values"
    }:
        raise ValueError("Builds returned different output identities")
    actual, reference = (np.asarray(row["values"], dtype=np.float64) for row in (output, expected))
    if actual.shape != reference.shape:
        raise ValueError(f"Builds returned different output shapes ({actual.shape} vs {reference.shape})")
    if ("shape" in output and list(output["shape"]) != list(actual.shape)) or (
        "sample_ids" in output and (not actual.ndim or len(output["sample_ids"]) != actual.shape[0])
    ):
        raise ValueError("Build outputs disagree with their declared identity")
    return align_outputs(actual, reference)


def compare(left: dict, right: dict, tolerance: float, left_id: str, right_id: str) -> dict:
    """Report the worst relative RMSE across the aligned, named outputs."""
    outputs = [matched_values(output, expected)
               for output, expected in zip(left["outputs"], right["outputs"], strict=True)]
    if not outputs:
        raise ValueError("Builds returned no outputs to compare")
    checks = [reference_parity(actual, reference, tolerance) for actual, reference in outputs]
    return {
        "left": left_id,
        "right": right_id,
        "metric": "rmse_rel",
        "value": max(check.rmse_rel for check in checks),
        "tolerance": tolerance,
        "max_absolute_difference": max(float(np.max(np.abs(actual - reference))) for actual, reference in outputs),
        "status": "pass" if all(check.ok for check in checks) else "fail",
    }


def replay_identity(runtime: dict) -> dict:
    """The owner and SDK identity an archive records, whichever SDK receipt shape wrote it.

    An earlier Python SDK prediction receipt records the interpreter entry as ``sdk``
    (``nirs4all.run``) and the revisions as ``methods_revision``, ``methods_library_sha256``
    and ``sdk_source_revision``. `prediction_runtime_identity` renames those to the pinned
    names. The ABI is the ``+abi.X.Y.Z`` suffix of the recorded ``methods_version``, the
    entrypoint the recorded ``sdk`` value and the engine the SDK's own engine receipt. Every
    value is one the archive recorded; a field it never recorded stays absent and is refused.
    """
    from benchmarks.cross_binding.pipeline_qualification import (
        prediction_runtime_identity,
    )

    identity = prediction_runtime_identity(runtime)
    if runtime.get("sdk") != "nirs4all.run":
        return identity
    derived = {"entrypoint": runtime["sdk"], "engine": (runtime.get("engine_receipt") or {}).get("engine")}
    abi = re.search(r"\+abi\.(\d+)\.(\d+)\.(\d+)$", str(runtime.get("methods_version")))
    if abi:
        derived["abi_version"] = [int(part) for part in abi.groups()]
    return {**{key: value for key, value in derived.items() if value is not None}, **identity}


def require_same_scope(build: str, candidate: dict, portable: dict) -> None:
    """Accept a build archive only for the exact scope of its portable archive.

    Both records hold ``run``, ``recipe`` and ``datasetSha256`` (the portable one
    also its archive ``sha256``). The method, scenario and role, the recipe, the
    input digest and every pinned runtime field must agree, and the run must
    record the requested build. A prediction archive pins the owner revision,
    qualification source, input archive, versions and tolerance. An archive
    replay pins the owner and SDK identity, read with `replay_identity`, and
    names the portable archive.
    """
    run, base = candidate["run"], portable["run"]
    runtime, base_runtime = run["runtime"], base["runtime"]
    profile = runtime.get(PROFILE)
    if profile is None:
        pinned, bound = PINNED_RUNTIME, True
    elif profile == REPLAY:
        pinned = REPLAY_PINNED_RUNTIME
        runtime, base_runtime = replay_identity(runtime), replay_identity(base_runtime)
        bound = (
            runtime.get("input_archive_sha256") == portable.get("sha256")
            and runtime.get("variant_tolerance") == REPLAY_TOLERANCE
        )
    else:
        raise ValueError(f"unknown build conformance profile {profile!r}")
    if (
        not bound
        or any(run.get(key) != base.get(key) for key in ("method", "role", "scenario"))
        or candidate["recipe"] != portable["recipe"]
        or candidate["datasetSha256"] != portable["datasetSha256"]
        or any(key not in runtime or key not in base_runtime or runtime[key] != base_runtime[key] for key in pinned)
        or runtime.get("build_profile") != build
    ):
        raise ValueError("build archive differs in its input, recipe or runtime")


def conformance_row(build: str, archive: str, archive_sha256: str, source_sha256: str, check: dict,
                    keys: tuple[str, ...] = COMPARISON_KEYS) -> dict:
    return {
        "build": build,
        "archive": archive,
        "archiveSha256": archive_sha256,
        "sourceArchiveSha256": source_sha256,
        "comparison": {key: check[key] for key in keys},
    }


def typed(row) -> bool:
    """Whether a record carries a typed comparison, which names the SDK check it ran."""
    comparison = row.get("comparison") if isinstance(row, dict) else None
    return isinstance(comparison, dict) and comparison.get("kind") in TYPED_KINDS


def build_row(build: str, archive: str, candidate: dict, portable: dict) -> dict:
    """Recompute one record from two sealed archive records.

    Each record holds ``run``, ``recipe``, ``result``, ``datasetSha256`` and the
    ``sha256`` of its archive bytes. Raises ``ValueError`` when the candidate is
    not the portable archive's scope or the predictions cannot be compared.
    """
    require_same_scope(build, candidate, portable)
    replay = candidate["run"]["runtime"].get(PROFILE) == REPLAY
    tolerance = REPLAY_TOLERANCE if replay else portable["run"]["runtime"]["variant_tolerance"]
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid variant tolerance")
    check = compare(candidate["result"], portable["result"], tolerance, build, PORTABLE)
    return conformance_row(build, archive, candidate["sha256"], portable["sha256"], check)


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def well_formed(row) -> bool:
    comparison = row.get("comparison") if isinstance(row, dict) else None
    if not (
        isinstance(row, dict) and set(row) == ROW_KEYS
        and all(isinstance(row[key], str) for key in ("build", "archive"))
        and all(isinstance(row[key], str) and SHA256.fullmatch(row[key])
                for key in ("archiveSha256", "sourceArchiveSha256"))
        and isinstance(comparison, dict)
    ):
        return False
    if typed(row):
        return comparison.get("status") in ("pass", "fail")
    return (
        set(comparison) == set(COMPARISON_KEYS)
        and comparison["status"] in {"pass", "fail"} and comparison["metric"] == "rmse_rel"
        and all(_number(comparison[key]) for key in ("value", "tolerance", "max_absolute_difference"))
    )


def rows_agree(recomputed: list[dict], claimed: list[dict]) -> bool:
    """Compare claims by their archive; floating-point values differ only by rounding.

    A typed comparison is recomputed by the same deterministic code from the same
    stored outputs, so it must be equal as stored.
    """
    if len(recomputed) != len(claimed) or not all(well_formed(claim) for claim in claimed):
        return False
    by_archive = {claim["archive"]: claim for claim in claimed}
    for row in recomputed:
        claim = by_archive.pop(row["archive"], None)
        if claim is None or any(row[key] != claim[key] for key in ROW_KEYS - {"comparison"}):
            return False
        a, b = row["comparison"], claim["comparison"]
        if typed(claim) or typed(row):
            if a != b:
                return False
            continue
        if any(a[key] != b[key] for key in COMPARISON_KEYS if key != "value"):
            return False
        if not math.isclose(a["value"], b["value"], rel_tol=1e-12, abs_tol=0):
            return False
    return True
