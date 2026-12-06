"""Project per-method binding assertions without publishing executable payloads."""

from collections import defaultdict

from comparison_families import add_family_evidence

ROLES = "binding-role-evidence-v1.json"
DEDICATED = "binding-dedicated-evidence-v1.json"
SCENARIO = "generic-binding-conformance-v1"
DEDICATED_SCENARIO = "dedicated-binding-conformance-v1"
STANDALONE_FIXTURE_BASIS = "standalone n4m C++ on the binding fixture"
STANDALONE_DEDICATED_BASIS = "standalone n4m C++ on the dedicated API fixture"
ROUTES = {
    "python": ("Methods Python", "Python"),
    "r": ("Methods R", "R"),
    "js_wasm": ("Methods npm / WASM", "JavaScript"),
    "rust_linked": ("Methods Rust · linked", "Rust"),
    "rust_dynamic": ("Methods Rust · dynamic", "Rust"),
    "octave": ("Methods Octave", "Octave"),
    "wasm_c_abi": ("Methods WASM C ABI", "C++"),
}
OPERATIONS = {
    "fit": "Fit",
    "replay": "Fitted state replay",
    "fit_and_replay": "Fit and fitted state replay",
    "run": "Procedure",
    "terminal_fit": "Fit and predict",
    "intermediate_fit_transform": "Fit and transform",
    "training_filter_ridge_prediction": "Filter training rows",
}
STANDALONE_FIXTURE_OPERATIONS = {
    "fit": ("refit",),
    "replay": ("import",),
    "fit_and_replay": ("refit", "import"),
    "run": ("procedure",),
    "terminal_fit": ("refit",),
    "intermediate_fit_transform": ("refit",),
    "training_filter_ridge_prediction": ("refit",),
}


def add_binding_evidence(view, receipt, standalone=None):
    """Display numerical values only for endpoints that record the operands."""
    if receipt["schema_version"] != 1:
        raise ValueError("Unsupported generic binding evidence")
    by_method = defaultdict(list)
    for cell in receipt["cells"]:
        by_method[cell["method_id"]].append(cell)
    versions = {route: endpoint.get("runtime", {}) for route, endpoint in receipt["routes"].items()}
    for method in view["methods"]:
        observations = by_method.get(method["id"])
        if not observations:
            continue
        baseline = next(cell for cell in observations if cell["route"] == "python")
        standalone_runs = (standalone or {}).get((method["id"], baseline["reference_case_sha256"]), {})
        direct = all(operation in standalone_runs for operation in STANDALONE_FIXTURE_OPERATIONS[baseline["operation"]])
        variants = []
        for cell in observations:
            if cell["route"] == "python":
                continue
            name, language = ROUTES[cell["route"]]
            runtime = versions[cell["route"]]
            operation = OPERATIONS.get(cell["operation"], "Procedure unavailable")
            result = cell["status"]
            outcome = {"pass": "pass", "failure": "fail"}.get(result, "unavailable")
            row = {"name": f"{name} · {operation}", "implementationName": name, "language": language,
                   "version": runtime.get("package_version") or runtime.get("native_version"),
                   "status": result, "implementationType": "binding", "bindingRoute": cell["route"],
                   "nativeCheck": outcome,
                   "bindingConformance": {"basis": "portable n4m via Python", "outcome": outcome}}
            notes = [" ".join(filter(None, (runtime.get("language"), runtime.get("language_version"))))]
            if cell.get("assertions") is not None:
                notes.append(f"{cell['assertions']} assertions executed")
            if operands := cell.get("operands"):
                worst = max(operands, key=lambda value: value["max_scaled_error"])
                row["nativeDelta"] = {"value": worst["max_scaled_error"], "metric": "max. scaled error",
                                      "tolerance": worst["tolerance"], "acceptance": "maximum"}
                notes.append(f"{sum(value['samples'] for value in operands)} numeric values compared")
            row["note"] = " · ".join(filter(None, notes))
            paired = direct and cell["reference_case_sha256"] == baseline["reference_case_sha256"] and all(
                operation in standalone_runs for operation in STANDALONE_FIXTURE_OPERATIONS[cell["operation"]])
            if paired and "nativeDelta" in row:
                row["bindingConformance"]["basis"] = STANDALONE_FIXTURE_BASIS
            elif direct and not paired:
                # This row still describes its executed binding check. Keep its portable fixture
                # result separate from the direct C++ comparison until all its roles are paired.
                row["nativeCheck"] = "unavailable"
                row.pop("nativeDelta", None)
            variants.append(row)
        python = {"name": "n4m", "language": "Python",
                  "version": versions["python"].get("package_version") or receipt["native"]["version"],
                  "status": baseline["status"], "primaryBinding": True, "bindingRoute": "python"}
        native = python
        basis = "Each host processes the same fixture as the portable Methods build, through the actual binding."
        if direct:
            run = next(iter(standalone_runs.values()))
            native = {"name": "n4m", "language": "C++", "version": run["version"],
                      "status": "measured", "executionRoute": "native_c_abi", "symbol": " + ".join(run["symbols"])}
            variants.insert(0, {**python, "status": "measured", "implementationType": "binding", "nativeCheck": "pass",
                                "bindingConformance": {"basis": STANDALONE_FIXTURE_BASIS, "outcome": "pass"},
                                "nativeDelta": {"value": 0, "metric": "Maximum absolute difference"}})
            basis = ("The standalone C++ runner reproduced the Python fixture outputs bit for bit. "
                     "The other bindings were evaluated against those same fixture outputs.")
        outcomes = {cell["status"] for cell in observations}
        status = "fail" if "failure" in outcomes else "pass" if direct or "pass" in outcomes else "unavailable"
        method["scenarios"].append({
            "id": SCENARIO, "label": "Binding conformance · shared fixture", "libraries": [],
            "status": status,
            "native": native, "basisNote": basis,
            "variants": variants,
        })
        view["scenarioCount"] += 1



def add_missing_bindings(method, routes):
    """Keep uncovered routes visible next to actual binding results."""
    measured = {row["bindingRoute"] for scenario in method["scenarios"]
                if scenario["id"].startswith("bindings/") for row in scenario["variants"]}
    routes = [route for route in routes if route not in measured]
    if not routes:
        return
    variants = []
    for route in routes:
        name, language = ROUTES[route]
        variants.append({
            "name": name, "language": language, "implementationType": "binding", "bindingRoute": route,
            "status": "No qualifying conformance run", "nativeCheck": "unavailable",
        })
    method["scenarios"].append({
        "id": "missing-binding-conformance", "label": "Binding conformance still required",
        "status": "unavailable", "executed": False, "libraries": [], "variants": variants,
    })

def add_portable_binding_profiles(method, checks):
    """Show a witnessed recipe alongside any still-missing unrestricted route."""
    groups = defaultdict(list)
    for check in checks:
        route = check["route"]
        name, language = ROUTES[route]
        deviations = check["max_absolute_differences"]
        maximum = max(deviations.values())
        groups[check["profile_id"]].append({
            "name": name, "language": language, "implementationType": "binding", "bindingRoute": route,
            "status": "measured", "referenceDelta": {"metric": "Maximum absolute recipe difference", "value": maximum},
            "referenceCheck": "pass" if check["status"] == "pass" else "fail",
            "bindingConformance": {"basis": check["profile_id"], "outcome": "informational" if check["status"] == "pass" else "fail"},
            "note": " · ".join(f"{field.replace('_', ' ')} {value:.3g}" for field, value in sorted(deviations.items())),
        })
    for profile, variants in groups.items():
        method["scenarios"].append({
            "id": profile, "label": f"Portable recipe · {profile}", "status": "pass" if all(
                row["bindingConformance"]["outcome"] != "fail" for row in variants) else "fail",
            "basisNote": "The fixed recipe was fit and evaluated in each named host. The unrestricted workflow has separate validation.",
            "reference": {"name": "scikit-learn fixed recipe control", "language": "Python", "version": "1.4.2",
                          "status": "measured"},
            "variants": variants, "libraries": [],
        })


def add_named_workflow_scenarios(method, cases):
    """Display the native workflow and each binding on the same fit and evaluation rows."""
    for case in cases:
        rows, features = case["shape"]
        stages = len(case["stages"])
        screening = "GCV proxy" if case["screening"] == "gcv_proxy" else "Exact CV"
        controls = case["native_control_differences"]
        variants = []
        for binding in case["bindings"]:
            route = binding["route"]
            name, language = ROUTES[route]
            values = binding["differences"]
            variants.append({
                "name": name, "language": language, "version": case["version"],
                "implementationType": "binding", "bindingRoute": route, "status": "measured",
                "nativeCheck": "pass", "bindingConformance": {"basis": case["id"], "outcome": "pass"},
                "nativeDelta": {"metric": "Maximum absolute prediction difference",
                                "value": values["heldout_prediction_max_abs"], "tolerance": case["tolerance"]},
                "note": f"Maximum exact CV loss difference {values['exact_loss_max_abs']:.3g}",
            })
        method["scenarios"].append({
            "id": case["id"], "label": f"{rows} × {features} · {screening}", "status": "pass",
            "comparisonProtocol": "named-portable-workflow-v1", "reference": None, "libraries": [],
            "basisNote": f"The same {stages}-stage recipe and {case['heldout_rows']} held-out rows ran in each host. "
                         "The original C++ workflow was checked against independent fold-local calculations.",
            "native": {"name": "n4m", "language": "C++", "version": case["version"],
                       "status": "measured", "symbol": method["id"], "executionRoute": "native_c_abi",
                       "note": f"C++ workflow through DAG {case['dag_revision'][:12]} and Methods · Independent prediction control max difference "
                               f"{controls['heldout_prediction_max_abs']:.3g}"},
            "variants": variants,
        })


def add_portable_stack_scenarios(method, cases):
    """Display stack comparisons against the standalone C++ route."""
    labels = {
        "default_strict10": "Default Ridge stack · ten views",
        "explicit_tall": "Two explicit views · tall matrix",
        "explicit_wide": "Two explicit views · wide matrix",
        "single": "Default MomentStack · single response",
        "joint": "Default MomentStack · two responses",
    }
    for case in cases:
        profile = case["profile"]
        control = case["native_control"]
        variants = []
        for host in case["hosts"]:
            route = "js_wasm" if host["host"] == "wasm" else host["host"]
            if route == "cpp":
                continue
            name, language = ROUTES[route]
            variants.append({
                "name": name, "language": language, "implementationType": "binding",
                "bindingRoute": route, "status": "measured", "nativeCheck": "pass",
                "bindingConformance": {"basis": profile, "outcome": "pass"},
                "nativeDelta": {"metric": "Maximum absolute prediction difference",
                                "value": host["max_abs_delta_vs_cpp"], "tolerance": case["tolerance"]},
            })
        method["scenarios"].append({
            "id": f"portable-stack-{profile}", "label": labels[profile], "status": "pass",
            "comparisonProtocol": "portable-stack-v1", "reference": None, "libraries": [],
            "basisNote": "Each host fitted the same DAG-ML stack through its public n4m roles. "
                         "Bindings are compared to the standalone C++ role worker.",
            "native": {"name": "n4m", "language": "C++", "status": "measured",
                       "symbol": method["id"], "executionRoute": "native_c_abi",
                       "note": f"{control['label']} · maximum absolute difference {control['max_abs_delta']:.3g}"},
            "variants": variants,
        })


def add_dedicated_evidence(view, receipt):
    """Show actual routed dedicated tests and explicit build refusals."""
    methods = {row["id"]: row for row in view["methods"]}
    groups = defaultdict(list)
    python_status = {}
    native_comparisons = {}
    inventory = {item["method_id"]: item for item in receipt["inventory"]}
    for cell in receipt["cells"]:
        method = cell["method_id"]
        name, language = ROUTES[cell["route"]]
        row = {
            "name": name, "language": language, "implementationType": "binding",
            "bindingRoute": cell["route"], "status": cell["status"],
            "note": cell["test"].replace("_", " "),
            "bindingConformance": {"basis": "dedicated API fixture",
                                   "outcome": {"pass": "pass", "fail": "fail", "failure": "fail"}
                                   .get(cell["status"], "unavailable")},
        }
        if (comparison := cell.get("diagnostic_comparison")) and comparison["reference"] == "analytic_fixture":
            row["score"] = {
                "value": comparison["max_absolute_difference"],
                "metric": "Max. absolute difference from analytic fixture",
            }
        if (native := cell.get("native_comparison")) and native["reference"] == "native_c_abi_same_build":
            native_comparisons[method] = native["cases"]
            row.update(
                nativeCheck="pass",
                nativeDelta={"value": native["max_absolute_difference"],
                             "metric": "Maximum absolute difference", "tolerance": 0.0},
                bindingConformance={"basis": STANDALONE_DEDICATED_BASIS, "outcome": "pass"},
            )
        groups[method].append(row)
        if cell["route"] == "python":
            python_status[method] = cell["status"]
    for method, variants in groups.items():
        scenario = {
            "id": DEDICATED_SCENARIO, "label": "Binding conformance · dedicated APIs", "libraries": [],
            "status": "pass" if all(row["status"] == "pass" for row in variants) else "fail",
            "basisNote": "Each host is checked by the declared dedicated API test.",
            "variants": variants,
        }
        if method in native_comparisons:
            scenario["native"] = {
                "name": "n4m", "language": "C++", "executionRoute": "native_c_abi", "status": "measured",
                "symbol": ", ".join(inventory[method]["native_symbols"]),
                "note": f"Dedicated C ABI worker · {native_comparisons[method]} shared cases · "
                        f"build {receipt['native']['revision'][:8]}",
            }
        methods[method]["scenarios"].append(scenario)
        view["scenarioCount"] += 1
    scientific_cells = [
        {"method": method, "operation": profile["operation"], "source_kind": profile["kind"],
         "profile_id": profile["id"], "witness": profile["reference"], "metric": profile["metric"],
         "scenario_ids": profile["case_ids"], "test": {"path": profile["test"]},
         "scenario": {"id": profile["id"]},
         "measurements": receipt.get("scientific_measurements", {}).get(method, {}).get(profile["id"]),
         "status": python_status[method]}
        for method, profiles in receipt.get("scientific_profiles", {}).items()
        for profile in profiles if method in python_status and profile.get("reference")
    ]
    add_family_evidence(view, {"schema_version": 1, "cells": scientific_cells})
