# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare matched SDK variant and binding outputs with the actual reference run."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    compare_diagnostic_outputs, compare_fold_outputs, compare_retention, compare_selection, read_archives,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import compare_selector_outputs, measurement


def _rule(case):
    if case.get("exploratory"):
        return None
    if case.get("partitionBuilds"):
        return {"metric": case["kind"]}
    if case.get("selectionBuilds"):
        return {"metric": "selection", "prediction_atol": case.get("predictionTolerance")}
    if case.get("kind") == "diagnostics" and (case.get("diagnosticBuilds") or case.get("diagnosticHostReceipt")):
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


def _at_archived_output_precision(case, path, candidate, reference_output):
    """Verify that a host and the C++ reference replay the binary32 SDK capture."""
    cpp = case.get("cppReference")
    if not cpp or not case.get("spectralHostReceipt"):
        return False
    run = candidate["run"]
    runtime = run["runtime"]
    if run["role"] != "binding" or runtime.get("source_archive_sha256") != cpp["sourceArchiveSha256"]:
        return False
    if runtime.get("engine") == "nirs4all-r-sdk":
        return (reference_output.get("dtype") == "float32" and candidate["recipe"]["language"] == "R"
                and runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"])
    if candidate["recipe"].get("language") == "Rust":
        return (reference_output.get("dtype") == "float32"
                and runtime.get("methods_binding_linkage") in {"linked", "dynamic"}
                and runtime.get("spectra_axis_basis") and runtime.get("fitted_state_replay_exact")
                and runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"])
    if candidate["recipe"].get("language") == "Octave":
        return (reference_output.get("dtype") == "float32"
                and runtime.get("engine") == "dag-ml-octave-role-pipeline"
                and runtime.get("spectra_axis_basis") and runtime.get("typed_output", {}).get("replay", {}).get("sha256")
                and runtime.get("input_archive_sha256") == cpp["sourceArchiveSha256"])
    return (path == case.get("wasmReplay") and runtime.get("engine") == "core-wasm-sdk"
            and candidate["recipe"].get("inputProfile") == "archived-python-sdk-spectra-v1")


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
            operands = [(row, link["path"]) for row, link in zip(scenario["variants"], archives, strict=True)
                        if row.get("nativeCheck") in {"pass", "fail"} and not row.get("referenceCheck")]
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
        archives = read_archives(list(paths.values()), sdk, node, packaged_yaml=yaml)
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
                            (actual,), (expected,) = actual_outputs, expected_outputs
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
                if any(output.get(key) != expected.get(key) for key in
                       ("name", "sample_ids", "axis", "axis_unit", "partition", "origin_ids")):
                    # A binding can correctly exercise a different output role,
                    # such as generated calibration rows instead of held-out rows.
                    row["note"] = " · ".join(filter(None, (row.get("note"),
                        "Canonical comparison unavailable: the archived output rows or axes differ.")))
                    continue
                effective_rule, variant_metric = _prediction_variant_rule(case, rule, row)
                effective_rule = {**effective_rule, "left": "candidate", "right": "reference"}
                runs = {"candidate": candidate["result"], "reference": reference["result"]}
                if _at_archived_output_precision(case, path, candidate, expected):
                    # The verified host output retains float64. The SDK capture stores binary32.
                    effective_rule.update(left="reference", right="candidate", right_rounded_to_binary32=True)
                    if candidate["recipe"].get("language") == "R":
                        raw = recompute({**effective_rule, "right_rounded_to_binary32": False}, runs)
                        row["note"] += (f" · Comparison uses the C++ archive's binary32 storage precision "
                                        f"(before rounding, max |Δ| {raw['max_abs_error']:.3g}).")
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
