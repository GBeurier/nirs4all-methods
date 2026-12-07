# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify matched-route qualification receipts against their sealed archives.

A matched receipt (``comparison-index.json``) records one case executed by
several routes: Core-sealed SDK pipelines (``in-n4a``), standalone C ABI
operands and live reference calls outside the SDK (``out-n4a``), and the
declared comparisons between them. Host receipts written later, such as a
sealed Rust Core run or a fresh Core WASM replay, name the primary archive
they used by its SHA-256.

``verify_matched_case`` reopens every sealed archive through Core, checks
that it belongs to the declared method, scenario, role and dataset, checks
that shared effective-input fingerprints agree, and recomputes every declared
comparison with the comparator of the runner that recorded it. It returns the
verified records for a catalog projection; it never creates a comparison.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path, PurePosixPath

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    MIXED_CALIBRATION,
    path_key,
    prediction_runtime_identity,
    read_archives,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    compare as compare_predictions,
)
from benchmarks.cross_binding.spectral_replay_evidence import published_axis
from benchmarks.parity_timing._comparator import align_outputs

PORTABLE = "dev-release"
FINGERPRINTS = ("effective_input_sha256", "effective_input_raw_f64le_sha256")

# What each recorded comparison kind establishes. A new runner must name its
# kinds here before its receipts can be projected.
PRIMARY_KINDS = {"pipeline_vs_reference", "sdk_binding_vs_sdk_reference"}
NUMPY_PREDICTION_REFERENCES = {
    "numpy_reference.O2PLS": ("models.multiblock.o2pls", "NumPy full-basis joint SVD"),
    "numpy_reference.ContinuumRegression": (
        "models.regularized.continuum_regression", "Stone and Brooks continuum regression (NumPy SVD)",
    ),
    "numpy_reference.NPLS": ("models.specialized.tensor_pls", "NumPy supervised rank-one SVD and residual deflation"),
    "numpy_reference.ROSA": ("models.multiblock.rosa", "NumPy ROSA block selection and score deflation"),
}
# Generated rows of two SDKs: each SDK names the rows it generates, so the rows are matched by lineage.
GENERATED_ROWS_KIND = "sdk_generated_rows_vs_portable"
PORTABLE_KINDS = {"pipeline_variant_vs_portable", "sdk_variant_vs_portable", "pipeline_binding_vs_portable",
                  GENERATED_ROWS_KIND}
# Hosts that cannot record the digest of the archive they came from name the recipe member they replayed.
RECIPE_MEMBER_LINK_KINDS = {GENERATED_ROWS_KIND}
GENERATED_LINEAGE = ("partition", "origin_ids", "origin_sample_indices", "y", "axis", "axis_unit")
# A supervised two-parent mixture has no single origin: each row is named by both calibration parents (a row may be its
# own second parent), their convex weights and the mixed target.
MIXTURE_LINEAGE = ("partition", "parent_ids", "parent_weights", "y", "axis", "axis_unit")
GENERATED_PARTITIONS = frozenset({"generated_calibration", MIXED_CALIBRATION})
DIRECT_BASELINE_KINDS = {"alternate_sdk_vs_standalone"}
CONTROL_KINDS = {
    "binding_vs_standalone", "sdk_binding_vs_standalone", "standalone_variant_vs_portable",
    "direct_vs_live_reference", "sdk_reference_vs_live_reference", "alternate_sdk_vs_live_reference",
    "binding_vs_reference", "host_vs_same_build_pipeline",
    "r_vs_standalone", "r_vs_live_reference", "octave_vs_standalone", "octave_vs_live_reference",
    "r_vs_octave",
}
# Fresh-process reruns compared with their own archive; the rerun outputs are not archived.
RECORDED_ONLY_KINDS = {"rerun_vs_archive"}
# A sealed third-party library pipeline compared with the case's canonical reference archive.
LIBRARY_KINDS = {"third_party_sdk_vs_reference"}
KINDS = PRIMARY_KINDS | PORTABLE_KINDS | DIRECT_BASELINE_KINDS | CONTROL_KINDS | RECORDED_ONLY_KINDS

# The Octave DAG runner keys its comparisons by route names.
OCTAVE_R_OPERANDS = {"octave-mex": "octave-dag-mex-binding", "r-portable": "r-portable", "r-reference": "r-reference"}
OCTAVE_R_KINDS = {
    ("r-portable", "r-reference"): "pipeline_vs_reference",
    ("octave-dag-mex-binding", "r-portable"): "pipeline_binding_vs_portable",
    ("octave-dag-mex-binding", "r-reference"): "binding_vs_reference",
}


def edge(runs: dict, left: str, right: str, kind: str, tolerance: dict, *, binary32_right: bool = False,
         named_axis: bool = False) -> dict:
    """Compare two spectral outputs elementwise, as the matched transform runner records them.

    ``named_axis`` compares the right operand's own axis with the left operand's exact
    ``raw_fitted_axis`` (else its archived axis) and records that basis; the published ``axis`` of
    the left operand must be the raw one at 12 significant digits.
    """
    (a,), (b,) = runs[left]["outputs"], runs[right]["outputs"]
    if kind == "sdk_build_replay_vs_portable":
        for key in ("partition", "input_partition", "origin_ids", "origin_sample_indices",
                    "parent_ids", "parent_weights", "y"):
            if a.get(key) != b.get(key):
                raise ValueError(f"{left} vs {right}: different {key}")
    keys = ("axis_unit",) if named_axis else ("axis", "axis_unit")
    if kind == GENERATED_ROWS_KIND:
        # The generated row IDs belong to each SDK and differ by design. The rows are the same rows
        # when they come from the same origins in the same order, with the same targets and axis.
        keys = ()
        mixture = a.get("partition") == MIXED_CALIBRATION
        for key in MIXTURE_LINEAGE if mixture else GENERATED_LINEAGE:
            if key not in a or key not in b or a[key] != b[key]:
                raise ValueError(f"{left} vs {right}: different {key}")
        anchor = "parent_ids" if mixture else "origin_ids"
        for side, output in ((left, a), (right, b)):
            if not (len(output["sample_ids"]) == len(set(output["sample_ids"])) == len(output[anchor])):
                raise ValueError(f"{side}: generated rows need one distinct identity per "
                                 f"{'parent pair' if mixture else 'origin row'}")
    else:
        keys = ("sample_ids", *keys)
    for key in keys:
        if a[key] != b[key]:
            raise ValueError(f"{left} vs {right}: different {key}")
    if named_axis:
        raw = a.get("raw_fitted_axis")
        axis_basis = "archived_axis" if raw is None else "raw_fitted_axis"
        if b["axis"] != (a["axis"] if raw is None else raw):
            raise ValueError(f"{left} vs {right}: the right axis differs from the {axis_basis}")
        if raw is not None and published_axis(raw) != a["axis"]:
            raise ValueError(f"{left}: the published axis is not the raw fitted axis at 12 significant digits")
    actual = np.asarray(a["values"], dtype=np.float64)
    expected = np.asarray(b["values"], dtype=np.float64)
    if binary32_right:
        expected = expected.astype(np.float32).astype(np.float64)
    if actual.shape != expected.shape:
        raise ValueError(f"{left} vs {right}: different shapes")
    error = np.abs(actual - expected)
    bound = tolerance["atol"] + tolerance["rtol"] * np.abs(expected)
    return {
        "left": left,
        "right": right,
        "comparison_kind": kind,
        "metric": "elementwise_allclose",
        **tolerance,
        "right_rounded_to_binary32": binary32_right,
        "max_abs_error": float(error.max()),
        "status": "pass" if np.all(error <= bound) else "fail",
        "comparison_scope": (
            "generated mixed calibration spectra, parent IDs, weights and targets"
            if kind == GENERATED_ROWS_KIND and a.get("partition") == MIXED_CALIBRATION
            else "generated calibration spectra and source-row lineage"
            if kind in {"sdk_build_replay_vs_portable", GENERATED_ROWS_KIND} and a.get("partition")
            else "calibration fit and ordered held-out spectra"
        ),
        **({"axis_basis": axis_basis} if named_axis else {}),
    }


def selection_edge(runs: dict, left: str, right: str, kind: str) -> dict:
    """Compare one host's held-out feature selection with the archived SDK selection, exactly.

    Both operands hold one ``selected-spectra`` output (a host run also holds its predictions). The held-out identities, the selected columns, their
    physical coordinates and unit and every projected value must agree. The archived values are binary32; the
    host's binary64 values are rounded to that storage before the exact comparison and the unrounded distance
    is recorded beside it. Any differing column is listed, never summarised away.
    """
    (a,), (b,) = ([output for output in runs[side]["outputs"] if output.get("name") == "selected-spectra"]
                  for side in (left, right))
    if a["sample_ids"] != b["sample_ids"]:
        raise ValueError(f"{left} vs {right}: different held-out identities")
    changed = sorted(set(a["selected_columns"]) ^ set(b["selected_columns"]))
    axis_equal = (a["selected_columns"] == b["selected_columns"] and a["selected_axis"] == b["selected_axis"]
                  and a["selected_axis_unit"] == b["selected_axis_unit"])
    actual = np.asarray(a["values"], dtype=np.float64)
    expected = np.asarray(b["values"], dtype=np.float64)
    shape_equal = actual.shape == expected.shape
    rounded = actual.astype(np.float32).astype(np.float64) if shape_equal else actual
    projection_equal = bool(shape_equal and np.array_equal(rounded, expected.astype(np.float32).astype(np.float64)))
    return {
        "left": left, "right": right, "comparison_kind": kind, "metric": "selection_exact",
        "different_columns": changed, "membership_differences": len(changed), "axis_equal": axis_equal,
        "projection_equal": projection_equal, "right_rounded_to_binary32": True,
        "max_abs_error": float(np.abs(actual - expected).max()) if shape_equal and actual.size else None,
        "status": "pass" if not changed and axis_equal and projection_equal else "fail",
        "comparison_scope": "selected columns, their coordinates and ordered held-out projection",
    }


def max_abs(runs: dict, left: str, right: str, tolerance: float) -> dict:
    """Compare predictions by sample ID with an absolute bound."""
    (a,), (b,) = runs[left]["outputs"], runs[right]["outputs"]
    if a["sample_ids"] != b["sample_ids"]:
        raise ValueError(f"{left} vs {right}: different prediction identities")
    actual, expected = align_outputs(a["values"], b["values"])
    value = float(np.max(np.abs(actual - expected)))
    return {"left": left, "right": right, "metric": "max_abs", "value": value,
            "tolerance": tolerance, "status": "pass" if value <= tolerance else "fail"}


def _single_target_columns(run: dict, other: dict) -> dict:
    """Store one-response predictions as a column when the other operand does, as the runner aligned them."""
    (output,), (paired,) = run["outputs"], other["outputs"]
    values, paired_values = output["values"], paired["values"]
    if (values and not isinstance(values[0], list) and paired_values
            and all(isinstance(row, list) and len(row) == 1 for row in paired_values)):
        return {"outputs": [{**output, "values": [[value] for value in values]}]}
    return run


def recompute(comparison: dict, runs: dict) -> dict:
    """Recompute a recorded comparison from the verified outputs of its operands."""
    left, right, metric = comparison["left"], comparison["right"], comparison["metric"]
    if metric == "elementwise_allclose":
        tolerance = {key: comparison[key] for key in ("rtol", "atol")}
        return edge(runs, left, right, comparison["comparison_kind"], tolerance,
                    binary32_right=comparison["right_rounded_to_binary32"], named_axis="axis_basis" in comparison)
    if metric == "selection_exact":
        return selection_edge(runs, left, right, comparison["comparison_kind"])
    if metric == "rmse_rel":
        actual = _single_target_columns(runs[left], runs[right])
        expected = _single_target_columns(runs[right], runs[left])
        return compare_predictions(actual, expected, comparison["tolerance"], left, right)
    if metric == "max_abs":
        return max_abs(runs, left, right, comparison["tolerance"])
    raise ValueError(f"Unsupported matched comparison metric {metric!r}")


def normalize_octave_r(case: dict) -> dict:
    """Name the operands and kinds of the Octave DAG runner's route-keyed comparisons."""
    if all("left" in row for row in case["comparisons"]):
        return case
    comparisons = []
    for row in case["comparisons"]:
        first, separator, second = row["id"].partition("-vs-")
        if not separator or set(row) != {"id", "max_absolute_difference", "rmse_difference", "tolerance", "passed"}:
            raise ValueError(f"{case['id']}: unrecognized comparison {row['id']!r}")
        recorded = {"metric": "max_abs", "value": row["max_absolute_difference"], "tolerance": row["tolerance"],
                    "status": "pass" if row["passed"] else "fail", "rmse_difference": row["rmse_difference"]}
        if second == "archive" and first.endswith("-rerun"):
            route = OCTAVE_R_OPERANDS[first.removesuffix("-rerun")]
            comparisons.append({**recorded, "left": f"{route} (fresh process)", "right": route,
                                "comparison_kind": "rerun_vs_archive"})
            continue
        left, right = OCTAVE_R_OPERANDS[first], OCTAVE_R_OPERANDS[second]
        comparisons.append({**recorded, "left": left, "right": right,
                            "comparison_kind": OCTAVE_R_KINDS[(left, right)]})
    return {**case, "comparisons": comparisons}


def _archive_name(run: dict) -> tuple[str, str]:
    path = PurePosixPath(run["archive"])
    if len(path.parts) != 2 or path.name != f"{run['id']}.n4a":
        raise ValueError(f"{run['id']}: archive must be <case directory>/<run id>.n4a")
    return path_key(path.parts[0]), path_key(run["id"])


def sealed_runs(directory: Path, method: str, case: dict) -> tuple[dict, dict]:
    """Admit the receipt runs before any archive is opened: the runs by ID and the path of each sealed run."""
    runs = {run["id"]: run for run in case["runs"]}
    if len(runs) != len(case["runs"]):
        raise ValueError(f"{method}/{case['id']}: duplicate run IDs")
    folders = set()
    sealed = {}
    for identifier, run in runs.items():
        if run["mode"] == "out-n4a":
            if "archive" in run or not run.get("outputs"):
                raise ValueError(f"{method}/{case['id']}/{identifier}: a direct operand records its outputs")
            continue
        if run["mode"] != "in-n4a":
            raise ValueError(f"{method}/{case['id']}/{identifier}: unknown execution mode")
        folder, _ = _archive_name(run)
        folders.add(folder)
        sealed[identifier] = directory / run["archive"]
    if len(folders) != 1:
        raise ValueError(f"{method}/{case['id']}: sealed runs must share one case directory")
    return runs, sealed


def read_runs(directory: Path, method: str, case: dict, sdk: Path, node: str,
              opened: Mapping[Path, dict] | None = None) -> tuple[dict, dict]:
    """Return the receipt runs by ID and the Core-verified record of each sealed run.

    ``opened`` holds records Core already verified, keyed by resolved archive path; the other
    archives are read here in one Core process.
    """
    opened = opened or {}
    runs, sealed = sealed_runs(directory, method, case)
    records = {}
    # A run that its owner sealed under its own wire declares it; every other run is Methods-sealed.
    wires = {identifier: runs[identifier].get("wire", METHODS_WIRE) for identifier in sealed}
    unread = [identifier for identifier, path in sealed.items() if path.resolve() not in opened]
    declared = ({"wires": [wires[identifier] for identifier in unread]}
                if any(wires[identifier] != METHODS_WIRE for identifier in unread) else {})
    fresh = dict(zip(unread, read_archives([sealed[identifier] for identifier in unread], sdk, node, **declared),
                     strict=True))
    for identifier, path in sealed.items():
        record = fresh[identifier] if identifier in fresh else opened[path.resolve()]
        run = runs[identifier]
        observed = record["run"]
        if ((observed["method"], observed["scenario"], observed["mode"], observed["role"])
                != (method, case["id"], "in-n4a", run["role"]) or observed["runtime"] != run["runtime"]
                or record.get("wire", METHODS_WIRE) != wires[identifier]):
            raise ValueError(f"{method}/{case['id']}/{identifier}: archive differs from the receipt run")
        records[identifier] = record
    return runs, records


def _require_one_dataset(label: str, records: dict, runs: dict, dataset: str) -> None:
    for identifier, record in records.items():
        if record["datasetSha256"] != dataset:
            raise ValueError(f"{label}/{identifier}: archive holds a different dataset")
    for identifier, run in runs.items():
        declared = run.get("runtime", {}).get("dataset_sha256")
        if declared is not None and declared != dataset:
            raise ValueError(f"{label}/{identifier}: runtime declares a different dataset")


def _require_effective_inputs(label: str, runs: list[dict]) -> dict:
    """Fingerprints recorded under the same name must agree across every route."""
    shared: dict[str, dict] = {}
    for run in runs:
        for field in FINGERPRINTS:
            for key, digest in (run.get("runtime", {}).get(field) or {}).items():
                if shared.setdefault(field, {}).setdefault(key, digest) != digest:
                    raise ValueError(f"{label}/{run['id']}: {field}.{key} differs between routes")
    return shared


def _check(label: str, recorded: dict, observed: dict) -> None:
    for key, value in observed.items():
        expected = recorded.get(key)
        if key == "value" and isinstance(value, float) and isinstance(expected, (int, float)):
            matches = math.isclose(value, expected, rel_tol=1e-12, abs_tol=0)
        else:
            matches = value == expected
        if not matches:
            raise ValueError(f"{label}: recorded {key} {expected!r} differs from the archived outputs ({value!r})")


def comparable_outputs(record: dict) -> list[dict]:
    """The outputs a host comparison reads from a sealed run.

    A sample-augmentation run sealed under its owner's wire may also seal the held-out predictions its terminal
    step made: the comparison reads only its generated rows, and the other outputs stay with the host's own checks.
    A supervised mixture states its first parent's weight as ``primary_weights`` and the second parent's weight is the
    remainder of the convex combination, exactly as the Python SDK records the pair (``w``, ``1 - w``).
    """
    outputs = record["result"]["outputs"]
    if record.get("wire", METHODS_WIRE) == METHODS_WIRE:
        return outputs
    return [_both_weights(output) for output in outputs if output.get("partition") in GENERATED_PARTITIONS]


def _both_weights(output: dict) -> dict:
    """The output with both parents' weights, when it states only the first parent's."""
    if output.get("partition") == MIXED_CALIBRATION and "parent_weights" not in output and "primary_weights" in output:
        return {**output, "parent_weights": [[weight, 1 - weight] for weight in output["primary_weights"]]}
    return output


def _outputs(runs: dict, records: dict) -> dict:
    return {identifier: {"outputs": comparable_outputs(records[identifier]) if identifier in records
                         else run["outputs"]} for identifier, run in runs.items()}


def _verify_refit_weights(label: str, host: dict, primary: dict) -> None:
    """Check that sealed host weights match the recorded Python refit attestation."""
    runtime = host["run"]["runtime"]
    replay = runtime.get("weight_refit_replay")
    if replay is None:
        return
    primary_runtime = prediction_runtime_identity(primary["run"]["runtime"])
    if "sdk_source_dirty" not in primary_runtime and primary["run"]["runtime"].get("sdk") == "nirs4all.run":
        primary_runtime["sdk_source_dirty"] = False
    provenance = ("library_revision", "native_library_sha256", "sdk_git_commit", "sdk_version",
                  "sdk_source_dirty", "python", "numpy")
    weights = np.asarray(host["recipe"].get("fit_inputs", {}).get("sample_weight", ()), dtype="<f8")
    valid_weights = (weights.shape == (len(host["dataset"]["fit"]["sample_ids"]),)
                     and np.isfinite(weights).all() and (weights >= 0).all() and (weights > 0).any())
    digest = sha256(weights.tobytes()).hexdigest()
    if (not primary["recipe"].get("fit_influence") or not valid_weights
            or replay.get("archive_sha256") != primary["sha256"]
            or any(replay.get(key) != primary_runtime.get(key) for key in provenance)
            or replay.get("sample_weight_sha256") != digest
            or runtime.get("fit_input_raw_f64le_sha256", {}).get("sample_weight") != digest):
        raise ValueError(f"{label}: sealed weights differ from the verified Python refit")


def verify_host_receipt(directory: Path, method: str, case: dict, primary: dict, sdk: Path, node: str,
                        opened: Mapping[Path, dict] | None = None) -> dict:
    """Verify a later host run of one primary archive, such as a sealed Rust Core pipeline."""
    runs, records = read_runs(directory, method, case, sdk, node, opened)
    label = f"{method}/{case['id']}"
    _require_one_dataset(label, records, runs, primary["dataset_sha256"])
    by_sha = {record["sha256"]: identifier for identifier, record in primary["records"].items()}
    outputs = {**primary["outputs"], **_outputs(runs, records)}
    comparisons = []
    for comparison in case["comparisons"]:
        primary_side = "left" if "left_archive_sha256" in comparison else "right"
        host_side = "right" if primary_side == "left" else "left"
        digest = comparison.get(f"{primary_side}_archive_sha256")
        kind = comparison.get("comparison_kind", "host_vs_same_build_pipeline")
        if digest is None and kind in CONTROL_KINDS | DIRECT_BASELINE_KINDS:
            if any(comparison[operand] not in runs for operand in ("left", "right")):
                raise ValueError(f"{label}: host control does not name its own operands")
            _check(label, comparison, recompute(comparison, outputs))
            continue
        host_run, primary_run = comparison[host_side], comparison[primary_side]
        source = runs.get(host_run, {}).get("runtime", {})
        source_key = "recipe_archive_sha256" if "recipe_archive_sha256" in comparison else "input_archive_sha256"
        if by_sha.get(digest) != primary_run or host_run not in records:
            raise ValueError(f"{label}: host comparison does not name a verified primary archive")
        if kind in RECIPE_MEMBER_LINK_KINDS:
            linked = records[host_run]["recipe"].get("source_case", {}).get(
                "python_recipe_sha256") == primary["records"][primary_run]["memberSha256"]["recipe"]
        else:
            linked = source.get(source_key) == digest
        if not linked:
            raise ValueError(f"{label}: host comparison does not name a verified primary archive")
        if kind in LIBRARY_KINDS and (records[host_run]["run"]["role"] != "third_party"
                                      or primary["records"][primary_run]["run"]["role"] != "reference"):
            raise ValueError(f"{label}: a library comparison pairs a third-party run with the reference")
        _verify_refit_weights(f"{label}/{host_run}", records[host_run], primary["records"][primary_run])
        _check(f"{label}/{host_run}", comparison, recompute(comparison, outputs))
        comparisons.append({**comparison, "comparison_kind": kind, "host_run": host_run,
                            "primary_run": primary_run})
    if not comparisons:
        raise ValueError(f"{label}: host receipt records no comparison")
    return {"case": case, "runs": runs, "records": records, "comparisons": comparisons}


# A replay receipt restates the runtime fields that identify the replayed WASM assets.
REPLAY_RUNTIME = {"methods_version", "coreSdkModuleSha256", "coreWasmSha256", "methodsWasmSha256"}


def verify_replay_receipt(replay: dict, primary: dict) -> dict:
    """Verify a fresh Core WASM refit of a saved recipe against the archive it replayed."""
    by_sha = {record["sha256"]: identifier for identifier, record in primary["records"].items()}
    source = by_sha.get(replay["sourceArchiveSha256"])
    if source is None:
        raise ValueError(f"{replay['scenario']}: replay names an unknown archive")
    record = primary["records"][source]
    (saved,) = record["result"]["outputs"]
    if ((replay["method"], replay["scenario"], replay["mode"]) != (record["run"]["method"], record["run"]["scenario"], "in-n4a")
            or replay["datasetSha256"] != record["datasetSha256"]
            or not REPLAY_RUNTIME <= replay["runtime"].keys()
            or any(record["run"]["runtime"].get(key) != value for key, value in replay["runtime"].items())
            or record["recipe"]["language"] != "JavaScript" or replay["sampleIds"] != saved["sample_ids"]):
        raise ValueError(f"{replay['scenario']}: replay differs from the saved WASM archive")
    fresh, stored = align_outputs(replay["predictions"], saved["values"])
    difference = float(np.max(np.abs(fresh - stored)))
    (check,) = replay["comparisons"]
    if (check["archiveSha256"] != replay["sourceArchiveSha256"] or check["maxAbsoluteDifference"] != difference
            or check["passed"] != (difference <= replay["tolerance"])):
        raise ValueError(f"{replay['scenario']}: replay verdict differs from the replayed predictions")
    return {"run": source, "tolerance": replay["tolerance"], "max_abs": difference, "passed": check["passed"],
            "fit_rows": replay["fitRows"], "runtime": replay["runtime"]}


def verify_matched_case(directory: Path, method: str, case: dict, sdk: Path, node: str,
                        hosts: tuple = (), replays: tuple = ()) -> dict:
    """Verify one matched case, its host receipts and replays from their sealed archives."""
    case = normalize_octave_r(case)
    label = f"{method}/{case['id']}"
    runs, records = read_runs(directory, method, case, sdk, node)
    datasets = {record["datasetSha256"] for record in records.values()}
    if len(datasets) != 1:
        raise ValueError(f"{label}: sealed runs hold different datasets")
    (dataset,) = datasets
    _require_one_dataset(label, records, runs, dataset)
    outputs = _outputs(runs, records)
    for comparison in case["comparisons"]:
        if comparison["comparison_kind"] not in KINDS:
            raise ValueError(f"{label}: unclassified comparison kind {comparison['comparison_kind']!r}")
        if comparison["comparison_kind"] in RECORDED_ONLY_KINDS:
            if comparison["right"] not in records:
                raise ValueError(f"{label}: a rerun must name its sealed archive")
            continue
        if comparison["left"] not in runs or comparison["right"] not in runs:
            raise ValueError(f"{label}: comparison names an unknown run")
        if comparison.get("dataset_sha256", dataset) != dataset:
            raise ValueError(f"{label}: comparison declares a different dataset")
        _check(f"{label}/{comparison['left']} vs {comparison['right']}", comparison, recompute(comparison, outputs))
    verified = {"case": case, "runs": runs, "records": records, "outputs": outputs, "dataset_sha256": dataset}
    verified["hosts"] = [verify_host_receipt(path, method, host, verified, sdk, node) for path, host in hosts]
    identifiers = [*runs, *(identifier for host in verified["hosts"] for identifier in host["records"])]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{label}: host run IDs collide with other runs of the case")
    verified["replays"] = [verify_replay_receipt(replay, verified) for replay in replays]
    verified["effective_inputs"] = _require_effective_inputs(
        label, [*runs.values(), *(run for host in verified["hosts"] for run in host["runs"].values())])
    return verified
