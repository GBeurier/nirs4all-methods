# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare matched SDK variant and binding outputs with the actual reference run."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    ENCODER_METHOD, METHODS_WIRE, compare_diagnostic_outputs, compare_fold_outputs, compare_retention, compare_selection,
    read_archives,
)
from benchmarks.cross_binding.r_external_transform_evidence import is_adopted_reference
from benchmarks.cross_binding.sdk_cpu_build_evidence import compare_selector_outputs, measurement
from benchmarks.cross_binding.spectral_replay_evidence import (
    AXIS_STEP_BASES, AXIS_STEP_VOCABULARY, NAMED_AXIS_PROFILE, POSITIONAL_PROFILE, _named_axis_recipe, digest,
    named_axis_inputs, published_axis,
)

# The relative bound on the exact fitted axis that the stager and the C++ pipeline comparison already accept
# between the Python SDK archive and the reference run.
RAW_AXIS_RTOL = 2e-15


def _rule(case):
    if case.get("exploratory"):
        return None
    if case.get("partitionBuilds"):
        return {"metric": case["kind"]}
    if case.get("selectionBuilds"):
        return {"metric": "selection", "prediction_atol": case.get("predictionTolerance")}
    if case.get("kind") == "diagnostics" and (case.get("diagnosticBuilds") or case.get("diagnosticHostReceipt")
                                              or case.get("diagnosticProcedureHostReceipt")):
        return {"metric": "diagnostic_fields"}
    if "tolerance" not in case:
        return None
    metric = case["comparison"]["metric"]
    tolerance = case["tolerance"]
    if case.get("kind") == "spectra":
        if not (case.get("spectralHostReceipt") or case.get("matchedReceipt") or case.get("cppReference")):
            return None
        return {"metric": "elementwise_allclose", "atol": tolerance, "rtol": case.get("relativeTolerance", 0.0),
                "right_rounded_to_binary32": False, "comparison_kind": "pipeline_variant_vs_reference"}
    if case.get("kind") in {None, "prediction"} and metric in {"rmse_rel", "max_abs"}:
        return {"metric": metric, "tolerance": tolerance}
    return None


# The Core WASM profiles that refit an archived Python SDK run on its own binary32 inputs and compare the held-out spectra
# rounded to that storage: the same-axis profile and its paired variant (the target-domain rows are an extra fit input).
WASM_ARCHIVED_SPECTRA_PROFILES = frozenset({"archived-python-sdk-spectra-v1", "archived-python-sdk-paired-spectra-v1"})


def _qualified_cpp_receipt(case):
    """The case's verified C++ pipeline receipt, only when that run agrees exactly as stored.

    The role label (``cppReference`` when the C++ run is the canonical operand, ``cppNative`` when it is checked
    against an external reference) says what the run is compared with, not at which precision. The run qualifies the
    binary32 SDK capture only if every recorded comparison passed on the stored values, without rounding either side.
    A C++ run that disagrees with its reference or with the primary SDK run qualifies nothing, so its discrepancy
    stays visible on every host row.
    """
    receipt = case.get("cppReference") or case.get("cppNative") or {}
    checks = [receipt[key] for key in ("comparison", "referenceComparison", "bindingComparison") if receipt.get(key)]
    qualified = checks and all(check.get("status") == "pass" and check.get("right_rounded_to_binary32") is False
                               for check in checks)
    return receipt if qualified else None


def _at_archived_output_precision(case, path, candidate, row, reference, output, reference_output):
    """Verify that a host replays the binary32 SDK capture that the actual C++ run of this scope reproduces.

    The host must also have matched the portable SDK operand exactly at that precision (its own route check), so the
    precision is a stored fact of the compared archives and never a rounding chosen to make a comparison pass.
    """
    if not case.get("spectralHostReceipt") or row.get("nativeCheck") != "pass":
        return False
    cpp = _qualified_cpp_receipt(case)
    if not cpp:
        return False
    run = candidate["run"]
    runtime = run["runtime"]
    if run["role"] != "binding" or reference_output.get("dtype") != "float32":
        return False
    recipe = candidate["recipe"]
    if run.get("method") == ENCODER_METHOD and case.get("outputKind") == "component_scores":
        # The named-row encoder hosts record their input pin as input_archive_sha256.
        # Their stager has already verified the graph, component identities and binary32 result.
        return (runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"]
                and candidate["datasetSha256"] == reference["datasetSha256"]
                and output.get("name") == reference_output.get("name") == "component_scores"
                and output.get("axis_unit") == reference_output.get("axis_unit") == "component index"
                and row.get("nativeDelta", {}).get("value") == 0)
    if runtime.get("source_archive_sha256") != cpp["sourceArchiveSha256"]:
        return False
    profile, _ = _named_axis_recipe(recipe)
    if profile == POSITIONAL_PROFILE:
        # The stager verified this route's exact dataset, owner-reported width and output positions.
        # The canonical edge uses the same storage precision and retains the unrounded difference.
        return (runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"]
                and runtime.get("source_dataset_sha256", candidate["datasetSha256"]) == reference["datasetSha256"]
                and output.get("axis_provenance") == reference_output.get("axis_provenance") == "One-based output order"
                and runtime.get("owner_output_width") == reference_output["shape"][1])
    if runtime.get("engine") == "nirs4all-r-sdk":
        return (recipe["language"] == "R"
                and runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"])
    if recipe.get("language") == "Rust":
        return (runtime.get("methods_binding_linkage") in {"linked", "dynamic"}
                and runtime.get("spectra_axis_basis") and runtime.get("fitted_state_replay_exact")
                and runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"])
    if recipe.get("language") == "Octave":
        return (runtime.get("engine") == "dag-ml-octave-role-pipeline"
                and runtime.get("spectra_axis_basis") and runtime.get("typed_output", {}).get("replay", {}).get("sha256")
                and runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"])
    return (path == case.get("wasmReplay")
            and runtime.get("engine") == "core-wasm-sdk"
            and profile in WASM_ARCHIVED_SPECTRA_PROFILES)


def _named_axis_operand(case, candidate, reference, output, expected):
    """Verify that a named-axis host stated the reference's axis, or return ``None``.

    The Python SDK and the C++ pipeline store the output axis at 12 significant digits beside the exact
    ``raw_fitted_axis``. A host that fitted the matched SDK archive's own inputs and declared axis states the
    owner's exact axis in ``axis`` instead. Its output is comparable with the reference only when the host ran
    the named-axis profile on the matched SDK archive, every axis step was verified by the owner, its axis agrees
    with the reference's exact axis within ``RAW_AXIS_RTOL`` and, at the stored 12 significant digits, is the axis the
    reference published. Values are rounded to binary32 only when the reference run stored binary32.
    """
    receipt = case.get("cppReference") or case.get("cppNative")
    exact = expected.get("raw_fitted_axis")
    if not receipt or not case.get("spectralHostReceipt") or exact is None:
        return None
    run, recipe = candidate["run"], candidate["recipe"]
    runtime = run["runtime"]
    if (run["role"] != "binding" or _named_axis_recipe(recipe)[0] != NAMED_AXIS_PROFILE
            or runtime.get("source_archive_sha256") != receipt["sourceArchiveSha256"]
            or runtime.get("input_archive_sha256") != receipt["sourceArchiveSha256"]):
        return None
    bases, verified = {"Octave": (AXIS_STEP_BASES, "fit_axis_verified"), **AXIS_STEP_VOCABULARY}.get(
        recipe.get("language"), (set(), None))
    steps = runtime.get("axis_steps")
    if not steps or not all(step.get("basis") in bases and step.get(verified) is True for step in steps):
        return None
    try:
        inputs = named_axis_inputs(reference["dataset"], expected)
    except ValueError:
        return None
    if runtime.get("effective_input_raw_f64le_sha256") != {key: digest(value) for key, value in inputs.items()}:
        return None
    axis, raw = np.asarray(output.get("axis"), dtype=np.float64), np.asarray(exact, dtype=np.float64)
    if axis.shape != raw.shape or not np.isfinite(axis).all():
        return None
    stored = published_axis(output["axis"])
    if stored != expected["axis"] or not np.allclose(axis, raw, atol=0.0, rtol=RAW_AXIS_RTOL):
        return None
    return {"axis": stored, "binary32": expected.get("dtype") == "float32",
            "raw_axis_error": float(np.max(np.abs(axis - raw)))}


def _prediction_variant_rule(case, rule, row):
    """Keep the variant's declared tolerance when its baseline becomes the C++ run."""
    if not case.get("cppReference") or case.get("kind") not in {None, "prediction"}:
        return rule, None
    verified = row.get("nativeDelta", {})
    label = verified.get("metric", "").removesuffix(" vs portable")
    metric = {"Relative RMSE": "rmse_rel", "Maximum absolute error": "max_abs"}.get(label)
    if metric and "tolerance" in verified:
        return {**rule, "metric": metric, "tolerance": verified["tolerance"]}, label
    return rule, None


def _other_wire_archives(root: Path, case: dict) -> set[str]:
    """The case's variant archives its host receipt declares under another owner's wire.

    Such an archive is not a Methods pipeline record, so this step does not read it: the collector that wrote the
    receipt already verified its rows against the reference through its own wire reader. Without a receipt file no
    archive is exempt, and one sealed under another wire is refused by the Methods reader.
    """
    receipt = case.get("spectralHostReceipt")
    if not receipt or not (root / receipt).is_file():
        return set()
    base = Path(receipt).parent
    entries = json.loads((root / receipt).read_bytes())
    return {(base / run["archive"]).as_posix() for _, item in entries for run in item.get("runs", [])
            if run.get("archive") and run.get("wire", METHODS_WIRE) != METHODS_WIRE}


def _declared_wires(root: Path, case: dict) -> dict[str, str]:
    """The wire each variant archive of a fold case is sealed under, when it is not the Methods wire.

    The Core Rust and GNU Octave SDK fold archives keep their owners' own wire. The case's matched receipt declares
    it per run, and the Core reader opens the archive only under that wire; every other archive is read as before.
    """
    receipt = case.get("matchedReceipt")
    if case.get("kind") != "folds" or not receipt or not (root / receipt).is_file():
        return {}
    base = Path(receipt).parent.parent
    stored = json.loads((root / receipt).read_bytes())
    return {(base / run["archive"]).as_posix(): run["wire"] for run in stored.get("case", {}).get("runs", [])
            if run.get("archive") and run.get("wire", METHODS_WIRE) != METHODS_WIRE}


def add_reference_checks(root: Path, entries: dict, node: str = "node") -> None:
    """Derive exact reference edges for mutually verified operands on the same input.

    The route checks from the staging verifier qualify the variant's recipe and
    effective input. This step compares its stored output independently of the
    portable route's reported delta. It leaves the original route check intact.
    """
    sdk = root / "runtime/core/src/index.js"
    yaml = root / "runtime/yaml/index.js"
    jobs = []
    for method, entry in entries.items():
        cases = {case["id"]: case for case in entry["cases"]}
        for scenario in entry["scenarios"]:
            if scenario.get("canonicalReferenceOperand") != "reference" or scenario["reference"].get("standaloneControl"):
                continue
            case = cases[scenario["id"]]
            archives = case.get("variantArchives")
            if not archives or not (rule := _rule(case)):
                continue
            other_wire = _other_wire_archives(root, case)
            operands = [(row, link["path"]) for row, link in zip(scenario["variants"], archives, strict=True)
                        if row.get("nativeCheck") in {"pass", "fail"} and not row.get("referenceCheck")
                        and link["path"] not in other_wire]
            if operands:
                jobs.append((method, case, scenario, rule, operands))

    def resolve(path):
        resolved = (root / path).resolve()
        if not resolved.is_relative_to(root) or resolved.suffix != ".n4a":
            raise ValueError(f"Invalid matched SDK archive path: {path}")
        return resolved

    def evaluate(batch):
        paths = {path: resolve(path) for _, case, _, _, operands in batch
                 for path in (case["reference"], *(path for _, path in operands))}
        declared = {path: wire for _, case, _, _, _ in batch for path, wire in _declared_wires(root, case).items()}
        wires = [declared.get(path, METHODS_WIRE) for path in paths]
        archives = read_archives(list(paths.values()), sdk, node, packaged_yaml=yaml, wires=wires)
        records = dict(zip(paths, archives, strict=True))
        for method, case, scenario, rule, operands in batch:
            reference = records[case["reference"]]
            if reference["run"]["method"] != method or reference["run"]["role"] != "reference":
                raise ValueError(f"Invalid reference archive for {method}/{case['id']}")
            expected_outputs = reference["result"]["outputs"]
            for row, path in operands:
                candidate = records[path]
                if candidate["run"]["method"] != method or candidate["datasetSha256"] != reference["datasetSha256"]:
                    raise ValueError(f"Different method or input for {method}/{case['id']}: {path}")
                actual_outputs = candidate["result"]["outputs"]
                if rule["metric"] in {"folds", "retention", "selection"}:
                    if rule["metric"] == "folds":
                        check = compare_fold_outputs(actual_outputs, expected_outputs)
                    elif rule["metric"] == "selection":
                        if rule["prediction_atol"] is not None:
                            check = compare_selector_outputs(
                                actual_outputs, expected_outputs, prediction_atol=rule["prediction_atol"]
                            )
                        else:
                            # A host that also predicts states its held-out predictions beside the selection; the
                            # reference stores only the selection, so only that output is compared here.
                            (actual,) = (item for item in actual_outputs if item["name"] == "selected-spectra")
                            (expected,) = expected_outputs
                            check = compare_selection(actual, expected)
                            check["order_equal"] = actual["selected_columns"] == expected["selected_columns"]
                    else:
                        (actual,), (expected,) = actual_outputs, expected_outputs
                        check = compare_retention(actual, expected)
                    delta, note = measurement(rule["metric"], check)
                    row.update(referenceCheck="pass" if check["passed"] else "fail", referenceDelta=delta)
                    if rule["metric"] == "folds":
                        row["note"] += f" Within-fold order changes against the reference: {check['order_differences']}."
                    if rule["metric"] == "selection":
                        row["note"] += f" Against the reference: {note}"
                    continue
                (output,), (expected,) = actual_outputs, expected_outputs
                if rule["metric"] == "diagnostic_fields":
                    checks = compare_diagnostic_outputs(output, expected)
                    row["referenceCheck"] = "pass" if all(check["status"] == "pass" for check in checks) else "fail"
                    if len(checks) == 1 and "measured_difference" in checks[0]:
                        check = checks[0]
                        row["referenceDelta"] = {"metric": check["field"], "value": check["measured_difference"]}
                    else:
                        row["referenceDelta"] = {"metric": "Max absolute diagnostic difference",
                                                 "value": max(check["max_absolute_error"] for check in checks)}
                    continue
                named = _named_axis_operand(case, candidate, reference, output, expected)
                if any(output.get(key) != expected.get(key) for key in
                       ("name", "sample_ids", "axis", "axis_unit", "partition", "origin_ids")
                       if not (named and key == "axis")):
                    # A binding can correctly exercise a different output role,
                    # such as generated calibration rows instead of held-out rows.
                    row["note"] = " · ".join(filter(None, (row.get("note"),
                        "Canonical comparison unavailable: the archived output rows or axes differ.")))
                    continue
                effective_rule, variant_metric = _prediction_variant_rule(case, rule, row)
                effective_rule = {**effective_rule, "left": "candidate", "right": "reference"}
                runs = {"candidate": candidate["result"], "reference": reference["result"]}
                if named:
                    # The host states the owner's exact axis; the reference publishes it at 12 significant digits.
                    # The comparison names the host's axis at that stored precision, verified above.
                    runs["candidate"] = {**candidate["result"], "outputs": [{**output, "axis": named["axis"]}]}
                    effective_rule.update(left="reference", right="candidate",
                                          right_rounded_to_binary32=named["binary32"])
                    note = (f"Comparison axis: the owner's exact axis is within {named['raw_axis_error']:.3g} of the "
                            f"reference's exact axis (relative tolerance {RAW_AXIS_RTOL:g}) and equals its published "
                            f"12 significant digits.")
                    if named["binary32"]:
                        raw = recompute({**effective_rule, "right_rounded_to_binary32": False}, runs)
                        note += (f" Values use the reference's binary32 storage precision "
                                 f"(before rounding, max |Δ| {raw['max_abs_error']:.3g}).")
                    row["note"] = " · ".join(filter(None, (row.get("note"), note)))
                elif is_adopted_reference(reference) and (output.get("dtype"), expected.get("dtype")) == ("float32", "float64"):
                    # A stock R SDK run adopted as the reference keeps its binary64 rows, while this candidate stores the
                    # binary32 SDK capture: as in the staged comparison of the portable operand, the reference is compared
                    # at the candidate's storage precision. The delta before rounding stays on the row.
                    effective_rule.update(right_rounded_to_binary32=True)
                    raw = recompute({**effective_rule, "right_rounded_to_binary32": False}, runs)
                    stored = (f"Comparison uses the binary32 storage precision of this archive "
                              f"(before rounding the stock rows, max |Δ| {raw['max_abs_error']:.3g}).")
                    row["note"] = " · ".join(filter(None, (row.get("note"), stored)))
                elif _at_archived_output_precision(case, path, candidate, row, reference, output, expected):
                    # The verified host output retains float64. The SDK capture stores binary32, as the reference
                    # and the C++ archive of this scope do. The delta before rounding stays on the row.
                    effective_rule.update(left="reference", right="candidate", right_rounded_to_binary32=True)
                    raw = recompute({**effective_rule, "right_rounded_to_binary32": False}, runs)
                    stored = (f"Comparison uses the binary32 storage precision of the reference and the C++ archive "
                              f"(before rounding, max |Δ| {raw['max_abs_error']:.3g}).")
                    row["note"] = " · ".join(filter(None, (row.get("note"), stored)))
                comparison = recompute(effective_rule, runs)
                primary = scenario["native"]["referenceDelta"]
                value = comparison.get("max_abs_error", comparison.get("value"))
                row["referenceCheck"] = comparison["status"]
                if variant_metric:
                    row["referenceDelta"] = {"metric": variant_metric, "value": value,
                                             "tolerance": effective_rule["tolerance"]}
                else:
                    row["referenceDelta"] = {"metric": primary["metric"], "value": value,
                                             **({"tolerance": primary["tolerance"]} if "tolerance" in primary else {})}
                if (comparison["status"] == "fail" and scenario["native"].get("referenceCheck") == "fail"
                        and row["nativeCheck"] == "pass" and (limit := case.get("reviewedLimit"))
                        and limit == scenario.get("reviewedLimit")):
                    row["reviewedReferenceLimit"] = limit

    if jobs:
        batches = (jobs[start:start + 8] for start in range(0, len(jobs), 8))
        with ThreadPoolExecutor(max_workers=4) as executor:
            for _ in executor.map(evaluate, batches):
                pass
