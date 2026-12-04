"""Readable and downloadable inventory of the catalog's validation results."""

import csv
from collections import defaultdict
from urllib.parse import urlencode

CATEGORIES = {
    "original": "Original or theory-based method",
    "reproducible_reference": "Reproducible reference",
    "nonreplayable_reference": "Reference cannot be replayed exactly",
    None: "Awaiting classification",
}
STATUSES = {
    "validated": "Validated for the tested settings",
    "failed": "Validation failed",
    "partial": "Partially validated",
    "pending": "Validation pending",
}

FAILED_CASES = {"divergence", "invalid_output", "native_error", "execution_error", "fail",
                "missing_native", "missing_native_output", "missing_or_failed", "oracle_error"}


BINDING_VALIDATION_ROUTES = (
    ("python", "Py", "Python binding"),
    ("r", "R", "R binding"),
    ("js_wasm", "WASM", "JavaScript and WebAssembly binding"),
    ("octave", "Oct", "GNU Octave binding"),
    ("rust_linked", "Rust", "Rust binding linked at build time"),
    ("rust_dynamic", "Dyn", "Rust binding with runtime loading"),
)
VALIDATION_ROUTES = (
    ("reference", "Ref", "Independent reference"),
    ("native_c_abi", "C++", "Direct native C ABI"),
    ("third_party", "Third", "Third-party implementations"),
    *BINDING_VALIDATION_ROUTES,
    ("variants", "CPU", "Native CPU build variants"),
)
SDK_VALIDATION_ROUTES = (
    ("sdk_reference", "Ref", "Independent SDK reference"),
    ("sdk_third_party", "Third", "Third-party pipelines"),
    ("sdk_python", "Py", "Python SDK binding conformance"),
    ("sdk_r", "R", "R SDK binding conformance"),
    ("sdk_wasm", "WASM", "WebAssembly SDK binding conformance"),
    ("sdk_octave", "Oct", "GNU Octave SDK binding conformance"),
    ("sdk_rust", "Rust", "Rust SDK binding conformance"),
    ("sdk_variants", "CPU", "SDK CPU variants"),
)


def _led(state, detail):
    return {"state": state, "detail": detail}


def _binding_comparison(row, against_native, against_reference):
    checks = []
    if against_native:
        checks.append(row.get("nativeCheck"))
    if against_reference:
        checks.append(row.get("referenceCheck"))
    return next((check for check in ("pass", "fail", "informational") if check in checks), None)


def _binding_led(route, report, cases, direct_cases, independent):
    checks = [check for check in report.get("binding_checks", ()) if check["route"] == route and check["verified"]]
    failed = [check for check in checks if check["status"] in {"fail", "failed", "failure"}]
    if failed:
        failures = ", ".join(dict.fromkeys(check.get("operation") or "dedicated conformance" for check in failed))
        return _led("fail", f"Failed · {failures}")
    compared = [result for case in cases for row in (case.get("native") or {}, *case.get("variants", ()))
                if row.get("bindingRoute") == route and row.get("executionRoute") != "native_c_abi"
                if (result := _binding_comparison(row, id(case) in direct_cases, independent and case.get("reference"))) is not None]
    if compared:
        return _measurement_led(compared, "Binding versus the reference or standalone C++")
    if route in report.get("missing_bindings", ()) or not checks:
        scoped = [row for row in report.get("portable_binding_profiles", ()) if row["route"] == route]
        if scoped:
            evidence = ", ".join(f"{row['profile_id']} (max difference {max(row['max_absolute_differences'].values()):.3g})"
                                 for row in scoped)
            status = "fail" if any(row["status"] != "pass" for row in scoped) else "pending"
            return _led(status, f"Fixed recipe evidence · {evidence} · unrestricted workflow pending")
        return _led("pending", "Required conformance evidence is missing")
    executed = [check for check in checks if check["status"] in {"pass", "baseline"}]
    if executed:
        operations = ", ".join(dict.fromkeys(check.get("operation") or "dedicated conformance" for check in executed))
        return _led("pending", f"Binding checks passed · {operations} · comparison against the reference or standalone C++ not recorded")
    return _led("pending", "No passing binding check was recorded")


def _reference_led(method, native):
    category = method["validation"]["category"]
    if category == "original":
        return _led("na", "Original or theory-based method · no independent implementation")
    if category == "nonreplayable_reference":
        return _led("caveat", "An independent implementation exists with a documented replay limit")
    checks = []
    for case, row in native:
        if case.get("reference") is None:
            continue
        check = row.get("referenceCheck")
        if check == "fail" and method["validation"]["status"] != "partial":
            return _led("fail", f"Outside tolerance · {case['label']}")
        checks.append(check)
    if "pass" in checks and "fail" in checks:
        return _led("partial", method["validation"]["reason"])
    return _measurement_led(checks, "Direct native versus independent reference")


def _measurement_led(checks, label):
    if "fail" in checks:
        return _led("fail", f"{label} · observed difference outside tolerance")
    if "informational" in checks:
        return _led("caveat", f"{label} · exploratory comparison")
    if checks and all(check == "pass" for check in checks):
        return _led("pass", f"{label} · agreement for the recorded comparisons")
    return _led("pending", f"{label} · measurements unavailable or incomplete")


def _sdk_qualification_led(checks, label):
    comparisons = [check for check in checks if check != "informational"]
    result = _measurement_led(comparisons or checks, label)
    caveats = len(checks) - len(comparisons)
    if caveats and comparisons:
        caption = "comparison" if caveats == 1 else "comparisons"
        result["detail"] += f" · {caveats} additional {caption} with scientific caveats"
    return result


def _matrix_cells(method, report):
    native = method.get("scenarios", ())
    category = method["validation"]["category"]
    independent = category == "reproducible_reference"
    direct = [(case, row) for case in native for row in (case.get("native") or {}, *case.get("variants", ()))
              if row.get("executionRoute") == "native_c_abi"]
    outputs = [(case, row) for case, row in direct if row.get("status") == "measured"
               or "referenceDelta" in row or "diagnosticDelta" in row]
    direct_cases = {id(case) for case, _ in outputs}
    cells = {"reference": _reference_led(method, direct)}
    for route, _, _ in BINDING_VALIDATION_ROUTES:
        cells[route] = _binding_led(route, report, native, direct_cases, independent)
    measured = [row for _, row in outputs]
    if any(row.get("status") in FAILED_CASES and row not in measured for _, row in direct):
        cells["native_c_abi"] = _led("fail", "Direct execution did not produce the required output")
    elif measured and category == "original":
        cells["native_c_abi"] = _led("pass", f"{len(measured)} direct execution records with measured outputs")
    elif measured:
        cells["native_c_abi"] = cells["reference"]
    else:
        cells["native_c_abi"] = _led("pending", "Standalone C++ output not recorded for these scenarios")
    pipeline = method.get("pipelineScenarios", ())
    for scenarios, prefix, scope in ((native, "", "Native"), (pipeline, "sdk_", "SDK")):
        tiers = [row.get("referenceCheck") if case.get("reference")
                 and method["validation"]["category"] != "nonreplayable_reference"
                 else row.get("nativeCheck") if (prefix and case.get("native")) or id(case) in direct_cases else None
                 for case in scenarios for row in case.get("libraries", ())]
        variants = [row.get("nativeCheck") for case in scenarios for row in case.get("variants", ())
                    if row.get("implementationType") == "build"
                    if row.get("nativeCheck") not in {None, "unavailable"}]
        cells[f"{prefix}third_party"] = _measurement_led(tiers, f"{scope} third-party comparisons")
        if cells[f"{prefix}third_party"]["state"] == "caveat" and any(
            row.get("externalWarning") for case in scenarios for row in case.get("libraries", ())
        ):
            cells[f"{prefix}third_party"] = _led("caveat", f"{scope} external warning · different protocols")
        cells[f"{prefix}variants"] = (_measurement_led(variants, f"{scope} compute variants") if variants
                                      else _led("pending", f"{scope} · no compute variant result recorded"))
    sdk = [(case.get("native") or {}).get("referenceCheck") for case in pipeline if case.get("reference")]
    references = [(case.get("native") or {}).get("referenceCheck") for case in pipeline
                  if case.get("reference") and not case["reference"].get("standaloneControl")]
    qualification = method.get("pipelineValidation")
    partial = qualification and qualification["status"] == "partial"
    cells["n4a"] = (_led("partial", qualification["reason"]) if partial
                     else _sdk_qualification_led(sdk, "Recorded SDK scenarios"))
    cells["sdk_reference"] = (_led("na", "Original method · the SDK result is checked against an analytical or execution control")
                              if method["validation"]["category"] == "original"
                              else cells["n4a"] if partial and references == sdk
                              else _sdk_qualification_led(references, "Independent SDK reference"))
    for route, language in (("sdk_python", "Python"), ("sdk_r", "R"), ("sdk_wasm", "JavaScript"),
                            ("sdk_octave", "Octave"), ("sdk_rust", "Rust")):
        checks = [result for case in pipeline for row in (case.get("native") or {}, *case.get("variants", ()))
                  if row.get("language") == language and row.get("implementationType") != "build"
                  if (result := _binding_comparison(row, case.get("native"),
                                                    independent and case.get("reference")
                                                    and not case["reference"].get("standaloneControl"))) is not None]
        cells[route] = _sdk_qualification_led(checks, f"{language} SDK binding conformance")
    return cells


def _failed_scenarios(method):
    return [scenario for scenario in method.get("scenarios", []) if scenario.get("status") in FAILED_CASES]


def _first_failure_url(method, failures):
    if not failures:
        return None
    return "./index.html?" + urlencode({
        "evidence": "predict", "method": method["id"], "scenario": failures[0]["id"],
    })



def validation_inventory(view, reports=None):
    """List each catalog method once, preserving its documented category and outcome."""
    groups = defaultdict(list)
    for method in sorted(view["methods"], key=lambda m: (m["family"], m["name"].casefold(), m["id"])):
        validation = method.get("validation")
        if validation is None:
            continue
        category = validation["category"]
        failures = _failed_scenarios(method)
        sdk_failures = [case for case in method.get("pipelineScenarios", ())
                        if case.get("status") in FAILED_CASES or (case.get("native") or {}).get("referenceCheck") == "fail"]
        groups[category].append({
            "name": method["name"],
            "id": method["id"],
            "family": method["family"],
            "documentation": method.get("documentation"),
            "category": CATEGORIES[category],
            "status": STATUSES[validation["status"]],
            "status_id": validation["status"],
            "reason": validation["reason"],
            "failed_scenarios": len(failures),
            "first_failure": _first_failure_url(method, failures),
            "sdk_failed_scenarios": len(sdk_failures),
            "sdk_first_failure": "./pipeline-replay.html?" + urlencode({
                "method": method["id"], "scenario": sdk_failures[0]["id"],
            }) if sdk_failures else None,
            "variants": ", ".join(validation.get("variants", [])),
            "cells": _matrix_cells(method, (reports or {}).get(method["id"], {})),
        })
    return [{"name": name, "rows": groups[category]} for category, name in CATEGORIES.items()]


def write_validation_csv(path, groups):
    fields = ("name", "id", "family", "category", "status", "reason", "validation_profiles", "failed_scenarios", "first_failure", "documentation",
              "n4a", "sdk_failed_scenarios", "sdk_first_failure",
              *(route for route, _, _ in (*VALIDATION_ROUTES, *SDK_VALIDATION_ROUTES)))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "validation_profiles": row["variants"],
                          **{route: cell["state"] for route, cell in row["cells"].items()}}
                         for group in groups for row in group["rows"])
