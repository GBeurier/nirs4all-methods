"""Readable and downloadable inventory of the catalog's validation results."""

import csv
from collections import Counter, defaultdict
from urllib.parse import urlencode

from comparison_bindings import STANDALONE_DEDICATED_BASIS, STANDALONE_FIXTURE_BASIS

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
    ("reference", "Ref", "Primary reference"),
    ("native_c_abi", "C++", "Direct native C ABI"),
    ("third_party", "Sec", "Secondary references"),
    *BINDING_VALIDATION_ROUTES,
    ("variants", "CPU", "Native CPU build variants"),
)
SDK_VALIDATION_ROUTES = (
    ("sdk_reference", "Ref", "Primary reference in a pipeline"),
    ("sdk_native_c_abi", "C++", "Portable C++ in a pipeline"),
    ("sdk_third_party", "Sec", "Secondary references in pipelines"),
    ("sdk_python", "Py", "Python SDK binding conformance"),
    ("sdk_r", "R", "R SDK binding conformance"),
    ("sdk_wasm", "WASM", "WebAssembly SDK binding conformance"),
    ("sdk_octave", "Oct", "GNU Octave SDK binding conformance"),
    ("sdk_rust", "Rust", "Rust SDK binding conformance"),
    ("sdk_variants", "CPU", "SDK CPU variants"),
)


SDK_RECIPE_NO_REFERENCE = "SDK recipe · no single native operation; each scope is checked against its own control"
SDK_RECIPE_NO_NATIVE = "SDK recipe · no single C ABI operation; the owner fits are recorded as constituent checks"


def _led(state, detail):
    return {"state": state, "detail": detail}


def _binding_comparison(row, against_native, against_reference):
    checks = []
    if against_native:
        checks.append(row.get("nativeCheck"))
    if against_reference:
        checks.append(row.get("referenceCheck"))
    return next((check for check in ("pass", "fail", "informational") if check in checks), None)


def _binding_verdict(reference, cpp):
    return next((check for check in ("pass", "fail", "informational") if check in (reference, cpp)), None)


def _canonical_check(case, row, sdk=False):
    operand = case.get("canonicalReferenceOperand")
    if operand == "reference" and row is not case["reference"] and not (sdk and case["reference"].get("standaloneControl")):
        return row.get("referenceCheck")
    native = case.get("native") or {}
    if (operand == "native" and row is not native and native.get("executionRoute") == "native_c_abi"
            and native.get("language") == "C++" and native.get("implementationType") != "binding"):
        return row.get("nativeCheck")


def _matched_cpp_check(case, row):
    """The check of binding `row` measured against the n4m C++ run of its own scenario, else None.

    Only an exactly matched profile counts: the scenario compared that C++ run with the canonical reference on the
    inputs and parameters the binding also ran, and the binding row records the measured difference from the C++ run.
    A generic fixture supplies direct binding conformance when independently executed with the same portable C++ library
    and matched numerical operands.
    """
    native = case.get("native") or {}
    if (row is not native and row.get("implementationType") == "binding"
            and native.get("executionRoute") == "native_c_abi" and native.get("language") == "C++"
            and row.get("nativeCheck") in {"pass", "fail"} and row.get("nativeDelta") is not None):
        if (case.get("canonicalReferenceOperand") == "reference" and case.get("reference")
                and native.get("referenceCheck") in {"pass", "fail", "informational"}):
            return row["nativeCheck"]
        if row.get("bindingConformance", {}).get("basis") in {STANDALONE_FIXTURE_BASIS, STANDALONE_DEDICATED_BASIS}:
            return row["nativeCheck"]


def _canonical_binding_led(route, cases):
    """An agreement with either the canonical reference or the matched C++ output qualifies a binding row.

    The choice is made row by row, so an agreement on one scenario never stands in for another's measurement. A failing
    binding reads `partial` only by the rule every other cell follows: each failing row carries its own reviewed
    limit and another comparison passes. Scenarios of the method that the binding did not run are named."""
    canonical, matched, gaps = [], [], {}
    for case in cases:
        rows = [row for row in (case.get("native") or {}, *case.get("variants", ()))
                if row.get("bindingRoute") == route and row.get("executionRoute") != "native_c_abi"]
        if not rows and route in case.get("bindingGaps", {}):
            gaps[case["id"]] = case["bindingGaps"][route]
        for row in rows:
            reference = _canonical_check(case, row)
            cpp = _matched_cpp_check(case, row)
            if check := _binding_verdict(reference, cpp):
                (canonical if check == reference else matched).append((case, row, check))
    if not matched:
        led = _qualification_led([check for *_, check in canonical], "Binding versus the canonical reference")
    else:
        label = ("Binding versus n4m C++ on the exact matched inputs" if not canonical else
                 "Binding versus the canonical reference or n4m C++ on the exact matched inputs")
        led = _qualification_led([check for *_, check in (*canonical, *matched)], label)
        scenarios = {id(case): case for case, _, _ in matched}.values()
        differing = sum(case["native"].get("referenceCheck") == "fail" for case in scenarios)
        if led["state"] == "pass" and differing:
            led["detail"] += (f" · n4m C++ differs from the canonical reference in {differing} of {len(scenarios)} "
                              "matched scenarios, see the reference column")
    led = _with_reviewed_limit(led, [*canonical, *matched])
    if gaps and led["state"] != "pending":
        noun = "scenario has" if len(gaps) == 1 else "scenarios have"
        led["detail"] += (f" · {len(gaps)} further direct {noun} no run of this binding "
                          f"({'; '.join(dict.fromkeys(gaps.values()))})")
    return led


def _binding_led(route, report, cases, direct_cases, independent, canonical=None):
    if canonical:
        return _canonical_binding_led(route, cases)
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
    canonical = method.get("canonicalReference")
    if canonical and canonical["kind"] == "native":
        return _led("na", "n4m C++ is the scientific reference")
    if method.get("sdkRecipe"):
        return _led("na", SDK_RECIPE_NO_REFERENCE)
    if category == "original":
        return _led("na", "Original or theory-based method · no independent implementation")
    if category == "nonreplayable_reference":
        return _led("caveat", "An independent implementation exists with a documented replay limit")
    checks = []
    for case, row in native:
        if case.get("reference") is None or (canonical and case.get("canonicalReferenceOperand") != "reference"):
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


def _qualification_led(checks, label):
    comparisons = [check for check in checks if check != "informational"]
    result = _measurement_led(comparisons or checks, label)
    caveats = len(checks) - len(comparisons)
    if caveats and comparisons:
        caption = "comparison" if caveats == 1 else "comparisons"
        result["detail"] += f" · {caveats} additional {caption} with scientific caveats"
    return result


def _sdk_cpp_led(pipeline, canonical):
    label = "Portable C++ in a pipeline versus the canonical reference"
    matched = [case for case in pipeline if case.get("canonicalReferenceOperand") == "reference"
               and not case["reference"].get("standaloneControl")]
    if canonical and canonical["kind"] == "native":
        ran = any(case["reference"].get("executionRoute") == "native_c_abi" for case in matched)
        return _led("pass" if ran else "pending", "Portable C++ is the pipeline reference" if ran else
                    "Portable C++ reference was not executed in a pipeline")
    rows = [row for case in matched for row in (case.get("native") or {}, *case.get("variants", ()))
            if row.get("executionRoute") == "native_c_abi" and row.get("implementationType") != "binding"]
    checks = [row.get("referenceCheck") for row in rows]
    failures = [row for row in rows if row.get("referenceCheck") == "fail"]
    if failures and "pass" in checks and all(row.get("reviewedReferenceLimit") for row in failures):
        return _led("partial", " · ".join(dict.fromkeys(row["reviewedReferenceLimit"] for row in failures)))
    return _qualification_led(checks, label)



def _row_reviewed_limit(case, row):
    """The reviewed limit that excuses one failing SDK row of `case`, else None.

    The scenario's limit is never inherited by its other rows. A variant, binding or build is excused only by the
    `reviewedReferenceLimit` that `add_reference_checks` (or the C++ pipeline operand) writes onto that very row after its
    own native conformance passed, and only when it equals the scenario's limit. The primary SDK run has no such row marker:
    it is excused by the scenario limit, which the stager grants only to the exact archived scenario it replays."""
    limit = case.get("reviewedLimit")
    if limit and (row is case.get("native") or row.get("reviewedReferenceLimit") == limit):
        return limit
    return None


def _with_reviewed_limit(led, results):
    """Measured failures stay failures. A failing cell reads `partial` only when every failing row carries its own reviewed
    limit and another comparison of the cell passes; any unreviewed failing row keeps the cell `fail`.
    `results` holds one (case, row, check) per comparison."""
    failing = [_row_reviewed_limit(case, row) for case, row, check in results if check == "fail"]
    if led["state"] == "fail" and any(check == "pass" for *_, check in results) and all(failing):
        return _led("partial", " · ".join(dict.fromkeys(failing)))
    return led


def _sdk_binding_check(case, row, canonical, independent, recipe):
    primary = case.get("native")
    reference = case.get("reference")
    if recipe and row is primary and reference:
        return row.get("referenceCheck")
    if canonical:
        matched = row.get("cppCheck")
        if matched is None and row is not primary and row.get("nativeDelta") is not None:
            matched = row.get("nativeCheck")
        return _binding_verdict(_canonical_check(case, row, True), matched)
    return _binding_comparison(row, primary, independent and reference and not reference.get("standaloneControl"))


def _matrix_cells(method, report):
    native = method.get("scenarios", ())
    canonical = method.get("canonicalReference")
    category = method["validation"]["category"]
    independent = category == "reproducible_reference"
    direct = [(case, row) for case in native for row in (case.get("native") or {}, *case.get("variants", ()))
              if row.get("executionRoute") == "native_c_abi"]
    outputs = [(case, row) for case, row in direct if row.get("status") == "measured"
               or "referenceDelta" in row or "diagnosticDelta" in row]
    direct_cases = {id(case) for case, _ in outputs}
    cells = {"reference": _reference_led(method, direct)}
    for route, _, _ in BINDING_VALIDATION_ROUTES:
        cells[route] = (_led("na", SDK_RECIPE_NO_NATIVE) if method.get("sdkRecipe")
                        else _binding_led(route, report, native, direct_cases, independent, canonical))
    measured = [row for _, row in outputs]
    if any(row.get("status") in FAILED_CASES and row not in measured for _, row in direct):
        cells["native_c_abi"] = _led("fail", "Direct execution did not produce the required output")
    elif measured and (category == "original" or (canonical and canonical["kind"] == "native")):
        cells["native_c_abi"] = _led("pass", f"{len(measured)} direct execution records with measured outputs")
    elif measured:
        cells["native_c_abi"] = cells["reference"]
    else:
        cells["native_c_abi"] = _led("pending", "Standalone C++ output not recorded for these scenarios")
    pipeline = method.get("pipelineScenarios", ())
    cells["sdk_native_c_abi"] = _sdk_cpp_led(pipeline, canonical)
    if method.get("sdkRecipe"):
        # A recipe owes no C++ operand. The cells say so and credit nothing.
        cells["native_c_abi"] = cells["sdk_native_c_abi"] = _led("na", SDK_RECIPE_NO_NATIVE)
    for scenarios, prefix, scope in ((native, "", "Native"), (pipeline, "sdk_", "SDK")):
        tiers, variants, failures = [], [], []
        for case in scenarios:
            for row in case.get("libraries", ()):
                if row.get("canonicalImplementation") or row.get("analyticalControl"):
                    continue
                if canonical:
                    check = _canonical_check(case, row, bool(prefix))
                elif case.get("reference") and category != "nonreplayable_reference":
                    check = row.get("referenceCheck")
                else:
                    check = row.get("nativeCheck") if (prefix and case.get("native")) or id(case) in direct_cases else None
                if check in {"pass", "fail", "informational"}:
                    tiers.append(check)
                if check == "fail":
                    failures.append(row)
            for row in case.get("variants", ()):
                if row.get("implementationType") == "build":
                    check = row.get("nativeCheck")
                    if check not in {None, "unavailable"}:
                        variants.append(check)
        cells[f"{prefix}third_party"] = _measurement_led(tiers, f"{scope} secondary reference comparisons")
        if failures and "pass" in tiers and all(row.get("reviewedReferenceLimit") for row in failures):
            # The failures stay measured failures; each one points at the reviewed limit it matched.
            cells[f"{prefix}third_party"] = _led(
                "partial", " · ".join(dict.fromkeys(row["reviewedReferenceLimit"] for row in failures)))
        if cells[f"{prefix}third_party"]["state"] == "caveat" and any(
            row.get("externalWarning") for case in scenarios for row in case.get("libraries", ())
        ):
            cells[f"{prefix}third_party"] = _led("caveat", f"{scope} external warning · different protocols")
        cells[f"{prefix}variants"] = (
            _measurement_led(variants, f"{scope} compute builds compared with portable n4m")
            if variants else _led("pending", f"{scope} · no compute variant result recorded"))
    sdk = [_canonical_check(case, case.get("native") or {}, True) if canonical else
           (case.get("native") or {}).get("referenceCheck") for case in pipeline if case.get("reference")]
    sdk = [check for check in sdk if check]
    references = [(case.get("native") or {}).get("referenceCheck") for case in pipeline
                  if case.get("reference") and not case["reference"].get("standaloneControl")
                  and (not canonical or case.get("canonicalReferenceOperand") == "reference")]
    qualification = method.get("pipelineValidation")
    partial = qualification and qualification["status"] == "partial"
    cells["n4a"] = (_led("partial", qualification["reason"]) if partial
                     else _qualification_led(sdk, "Recorded SDK scenarios"))
    cells["sdk_reference"] = (_led("na", "Original method · the SDK result is checked against an analytical or execution control")
                              if method["validation"]["category"] == "original"
                              else cells["n4a"] if partial and references == sdk
                              else _qualification_led(references, "Independent SDK reference"))
    if canonical and canonical["kind"] == "native":
        cells["sdk_reference"] = _measurement_led(references, "n4m C++ reference in a pipeline")
    for route, language in (("sdk_python", "Python"), ("sdk_r", "R"), ("sdk_wasm", "JavaScript"),
                            ("sdk_octave", "Octave"), ("sdk_rust", "Rust")):
        results = [(case, row, result) for case in pipeline for row in (case.get("native") or {}, *case.get("variants", ()))
                   if row.get("language") == language and row.get("implementationType") != "build"
                   if (result := _sdk_binding_check(case, row, canonical, independent, method.get("sdkRecipe"))) is not None]
        cells[route] = _with_reviewed_limit(
            _qualification_led([check for *_, check in results], f"{language} SDK binding conformance"), results)
        fallback = sum(check == "pass" and row.get("cppCheck") == "pass"
                       and _canonical_check(case, row, True) != "pass" for case, row, check in results) if canonical else 0
        if fallback:
            scenarios = "scenario agrees" if fallback == 1 else "scenarios agree"
            cells[route]["detail"] += f" · {fallback} {scenarios} with the matching C++ pipeline"
    return cells


def _failed_scenarios(method):
    return [scenario for scenario in method.get("scenarios", []) if scenario.get("status") in FAILED_CASES]


def _first_failure_url(method, failures):
    if not failures:
        return None
    return "./matrix.html?" + urlencode({
        "evidence": "predict", "method": method["id"], "scenario": failures[0]["id"],
    })


def _binding_validation(cells):
    keys = ("python", "r", "js_wasm", "octave")
    sdk_keys = ("sdk_python", "sdk_r", "sdk_wasm", "sdk_octave")
    native = {key: cells[key] for key in keys}
    rust, dynamic = cells["rust_linked"], cells["rust_dynamic"]
    if rust["state"] == dynamic["state"]:
        native["rust"] = _led(rust["state"], f"Linked Rust · {rust['detail']}. Dynamic Rust · {dynamic['detail']}.")
    return {"native": native, "n4a": {**{key: cells[sdk] for key, sdk in zip(keys, sdk_keys, strict=True)},
                                       "rust": cells["sdk_rust"]}}


def apply_audited_validation(view, matrix, reports):
    """Resolve pending catalog statuses from the current Native and SDK evidence."""
    if matrix["errors"]:
        return
    for method in view["methods"]:
        validation = method.get("validation")
        if not validation:
            continue
        audit = matrix["methods"].get(method["id"])
        if not audit or not audit["complete"]:
            if validation["status"] == "validated":
                method["validation"] = {**validation, "status": "pending",
                                        "reason": "Required n4a comparisons remain open."}
            continue
        failures = _failed_scenarios(method)
        if any(not scenario.get("reviewedLimit") for scenario in failures):
            continue
        cells = _matrix_cells(method, reports.get(method["id"], {}))
        native = cells["native_c_abi"]["state"]
        missing = native_binding_gaps({"cells": cells})
        native_failed = native == "fail" and not failures
        if missing or native_failed or native == "pending":
            if validation["status"] == "validated":
                if native_failed or any(cells[route]["state"] == "fail" for route in missing):
                    status, reason = "failed", "A required standalone comparison is outside tolerance."
                else:
                    status, reason = "pending", "Required standalone C++ or binding comparisons remain open."
                method["validation"] = {**validation, "status": status, "reason": reason}
            continue
        method["bindingValidation"] = _binding_validation(cells)
        limits = [scenario["reviewedLimit"] for scenario in failures]
        current = method.get("pipelineValidation") or {}
        if current.get("status") == "partial":
            limits.append(current["reason"])
        # Keep the original validation object intact when it belongs to a verified receipt.
        status = "partial" if limits else "validated"
        reason = " · ".join(dict.fromkeys(limits)) if limits else "The required checks passed for the tested configurations."
        method["validation"] = {**validation, "status": status, "reason": reason}


def _apply_audited_third_parties(cells, audit, reference, method_id, cli_gaps):
    """Project the verified route coverage without counting the reference twice."""
    from comparison_reference import _same_reference
    from scripts.sdk_release_matrix import _library_call, _third_party

    canonical = _third_party(reference, method_id)
    excluded = {"c++:n4m"}
    if canonical:
        excluded.add(canonical[0])
    canonical_call = _library_call(reference)
    statuses = set()
    for scope in audit["scopes"]:
        for package, result in scope.get("third_parties", {}).items():
            other_call = (
                canonical and package == canonical[0] and canonical_call
                and any(
                    not _same_reference({**reference, "symbol": call, "version": version}, reference, {})
                    for call, version in scope.get("third_party_calls", {}).get(package, ())
                )
            )
            if package not in excluded or other_call:
                statuses.add(result["status"])

    for route, label in (("third_party", "Native"), ("sdk_third_party", "SDK")):
        if route == "third_party" and cli_gaps:
            continue
        if cells[route]["state"] not in {"pending", "pass"}:
            continue
        if "documented_external_difference" in statuses:
            cells[route] = _led("caveat", f"{label} external warning · different protocols")
        elif cells[route]["state"] == "pending":
            covered = "covered" in statuses or (
                route == "sdk_third_party" and "covered_not_declared" in statuses)
            cells[route] = (_led("pass", f"{label} secondary reference comparisons verified on the shared fixtures")
                            if covered else _led("na", "No applicable additional implementation in this mode"))


def validation_inventory(view, reports=None, matrix=None, cli_gaps=()):
    """List each catalog method once, preserving its documented category and outcome."""
    groups = defaultdict(list)
    open_routes = defaultdict(Counter)
    for gap in cli_gaps:
        column = {"third_party": "third_party", "compute": "variants"}.get(gap["kind"], gap["route"])
        open_routes[gap["method"]][column] += 1
    for method in sorted(view["methods"], key=lambda m: (m["family"], m["name"].casefold(), m["id"])):
        validation = method.get("validation")
        if validation is None:
            continue
        category = validation["category"]
        canonical = method.get("canonicalReference")
        if canonical and canonical["kind"] == "native":
            category = "original"
        reference = canonical["measurement"] if canonical else {}
        name = reference.get("implementationName") or reference.get("name")
        call = reference.get("symbol")
        reference_details = " · ".join(dict.fromkeys(filter(None, (reference.get("language"), name, call, reference.get("version")))))
        failures = _failed_scenarios(method)
        sdk_failures = [case for case in method.get("pipelineScenarios", ())
                        if case.get("status") in FAILED_CASES or (case.get("native") or {}).get("referenceCheck") == "fail"
                        or (case.get("canonicalReferenceOperand") == "reference" and any(
                            row.get("executionRoute") == "native_c_abi" and row.get("referenceCheck") == "fail"
                            for row in case.get("variants", ())))]
        method_id = method["id"]
        cells = _matrix_cells(method, (reports or {}).get(method_id, {}))
        for route, count in open_routes.get(method_id, {}).items():
            if cells[route]["state"] not in {"fail", "partial"}:
                details = (f"{count} shared fixture comparisons still require CLI results" if count != 1
                           else "One shared fixture comparison still requires a CLI result")
                cells[route] = _led("pending", details)
        if matrix and not matrix["errors"] and (audit := matrix["methods"].get(method_id)) and audit["complete"]:
            _apply_audited_third_parties(cells, audit, reference, method_id, open_routes[method_id]["third_party"])
            if not any(cell.get("comparator") == "portable" for case in audit["scopes"]
                       for cell in case["compute"].values()):
                for column in ("variants", "sdk_variants"):
                    if cells[column]["state"] == "pending":
                        cells[column] = _led("na", "No applicable compute variant")
        groups[category].append({
            "name": method["name"],
            "id": method["id"],
            "family": method["family"],
            "documentation": method.get("documentation"),
            "category": CATEGORIES[category],
            "reference_details": reference_details,
            "reference_library": name,
            "reference_callable": call,
            "reference_language": reference.get("language"),
            "reference_version": reference.get("version"),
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
            "cells": cells,
        })
    return [{"name": name, "rows": groups[category]} for category, name in CATEGORIES.items()]


def native_binding_gaps(row):
    """Direct binding routes without measured agreement in the Native matrix."""
    return [route for route, _, _ in BINDING_VALIDATION_ROUTES
            if row["cells"].get(route, {}).get("state") not in {"pass", "na"}]


def write_validation_csv(path, groups, sdk_matrix=None):
    fields = ("name", "id", "family", "category", "reference_language", "reference_library", "reference_callable", "reference_version",
              "status", "reason", "validation_profiles", "failed_scenarios", "first_failure", "documentation",
              "n4a", "sdk_failed_scenarios", "sdk_first_failure", "sdk_coverage_complete", "sdk_open_checks",
              "native_binding_open_checks", "both_modes_covered",
              *(route for route, _, _ in (*VALIDATION_ROUTES, *SDK_VALIDATION_ROUTES)))
    sdk_methods = sdk_matrix["methods"] if sdk_matrix else {}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for group in groups:
            for row in group["rows"]:
                missing = native_binding_gaps(row)
                record = {**row, "validation_profiles": row["variants"],
                          "native_binding_open_checks": len(missing),
                          **{route: cell["state"] for route, cell in row["cells"].items()}}
                if sdk_matrix and (sdk := sdk_methods.get(row["id"])):
                    complete = sdk["complete"] and not sdk_matrix["errors"]
                    record.update(sdk_coverage_complete=complete, sdk_open_checks=len(sdk["gaps"]),
                                  both_modes_covered=complete and not missing and row["status_id"] in {"validated", "partial"})
                writer.writerow(record)
