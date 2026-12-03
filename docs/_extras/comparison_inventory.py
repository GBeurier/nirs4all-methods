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
    "pending": "Validation pending",
}

FAILED_CASES = {"divergence", "invalid_output", "native_error", "execution_error", "fail",
                "missing_native", "missing_native_output", "missing_or_failed", "oracle_error"}


VALIDATION_ROUTES = (
    ("reference", "Ref", "Independent reference"),
    ("python", "Py", "Python binding"),
    ("r", "R", "R binding"),
    ("js_wasm", "WASM", "JavaScript and WebAssembly binding"),
    ("octave", "Oct", "GNU Octave binding"),
    ("rust_linked", "Rust", "Statically linked Rust binding"),
    ("rust_dynamic", "Dyn", "Dynamically linked Rust binding"),
    ("variants", "CPU", "Native CPU build variants"),
    ("n4a", "n4a", "nirs4all SDK pipeline evidence"),
)
SDK_VALIDATION_ROUTES = (
    ("sdk_reference", "Ref", "Independent SDK reference"),
    ("sdk_python", "Py", "Python SDK"),
    ("sdk_r", "R", "R SDK"),
    ("sdk_wasm", "WASM", "WebAssembly SDK"),
)


def _led(state, detail):
    return {"state": state, "detail": detail}


def _binding_led(route, report):
    checks = [check for check in report.get("binding_checks", ()) if check["route"] == route and check["verified"]]
    failed = [check for check in checks if check["status"] in {"fail", "failed", "failure"}]
    if failed:
        failures = ", ".join(dict.fromkeys(check.get("operation") or "dedicated conformance" for check in failed))
        return _led("fail", f"Failed · {failures}")
    if route in report.get("missing_bindings", ()) or not checks:
        return _led("pending", "Required conformance evidence is missing")
    executed = [check for check in checks if check["status"] in {"pass", "baseline"}]
    if executed:
        operations = ", ".join(dict.fromkeys(check.get("operation") or "dedicated conformance" for check in executed))
        return _led("pass", f"Passed · {operations}")
    return _led("pending", "No passing binding check was recorded")


def _reference_led(method, report):
    category = method["validation"]["category"]
    if category == "original":
        return _led("na", "Original or theory-based method · no independent implementation")
    if category == "nonreplayable_reference":
        return _led("caveat", "An independent implementation exists with a documented replay limit")
    probes = [probe for probe in report.get("observations", ()) if probe.get("direct_reference")]
    if failed := next((probe for probe in probes if probe["status"] in FAILED_CASES), None):
        return _led("fail", f"Outside tolerance · {failed['scenario_id']}")
    for case in method.get("scenarios", ()):
        primary = [case["native"]] if case.get("native") else [
            row for row in case.get("variants", ()) if row.get("primaryBinding")
        ]
        if case.get("reference") and any(
            row.get("referenceCheck") == "fail" for row in primary
        ):
            return _led("fail", f"Outside tolerance · {case['label']}")
    if any(probe["status"] == "pass" for probe in probes) and not any(
        probe.get("reference_assertion") and not probe.get("direct_reference") for probe in report.get("observations", ())
    ):
        return _led("pass", "Measured independent reference agreement")
    return _led("pending", "Independent reference measurements are incomplete")


def _measurement_led(checks, label):
    if "fail" in checks:
        return _led("fail", f"{label} · observed difference outside tolerance")
    if "informational" in checks:
        return _led("caveat", f"{label} · exploratory comparison")
    if checks and all(check == "pass" for check in checks):
        return _led("pass", f"{label} · agreement for the recorded comparisons")
    return _led("pending", f"{label} · measurements unavailable or incomplete")


def _matrix_cells(method, report):
    cells = {"reference": _reference_led(method, report)}
    for route, _, _ in VALIDATION_ROUTES[1:-2]:
        cells[route] = _binding_led(route, report)
    variants = [row.get("nativeCheck") for case in method.get("scenarios", ()) for row in case.get("variants", ())
                if row.get("implementationType") == "build"]
    cells["variants"] = _measurement_led(variants, "Native CPU builds")
    pipeline = method.get("pipelineScenarios", ())
    sdk = [(case.get("native") or {}).get("referenceCheck") for case in pipeline]
    cells["n4a"] = _measurement_led(sdk, "Recorded SDK scenarios")
    cells["sdk_reference"] = _measurement_led(
        [(case.get("native") or {}).get("referenceCheck") for case in pipeline if case.get("reference")],
        "Independent SDK reference",
    )
    for route, language in (("sdk_python", "Python"), ("sdk_r", "R"), ("sdk_wasm", "JavaScript")):
        checks = [row.get("nativeCheck") or row.get("referenceCheck") for case in pipeline
                  for row in [case.get("native") or {}, *case.get("variants", ())]
                  if row.get("language") == language]
        cells[route] = _measurement_led(checks, f"{language} SDK")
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
            "variants": ", ".join(validation.get("variants", [])),
            "cells": _matrix_cells(method, (reports or {}).get(method["id"], {})),
        })
    return [{"name": name, "rows": groups[category]} for category, name in CATEGORIES.items()]


def write_validation_csv(path, groups):
    fields = ("name", "id", "family", "category", "status", "reason", "variants", "failed_scenarios", "first_failure", "documentation",
              *(route for route, _, _ in (*VALIDATION_ROUTES, *SDK_VALIDATION_ROUTES)))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, **{route: cell["state"] for route, cell in row["cells"].items()}}
                         for group in groups for row in group["rows"])
