"""Project per-method binding assertions without publishing executable payloads."""

from collections import defaultdict

ROLES = "binding-role-evidence-v1.json"
SCENARIO = "generic-binding-conformance-v1"
ROUTES = {
    "r": ("Methods R", "R"),
    "js_wasm": ("Methods npm / WASM", "JavaScript"),
    "rust_linked": ("Methods Rust · linked", "Rust"),
    "rust_dynamic": ("Methods Rust · dynamic", "Rust"),
    "octave": ("Methods Octave", "Octave"),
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


def add_binding_evidence(view, receipt):
    """Display numerical values only for endpoints that record the operands."""
    if receipt["schema_version"] != 1:
        raise ValueError("Unsupported generic binding evidence")
    by_method = defaultdict(list)
    for cell in receipt["cells"]:
        by_method[cell["method_id"]].append(cell)
    version = receipt["native"]["version"]
    for method in view["methods"]:
        observations = by_method.get(method["id"])
        if not observations:
            continue
        baseline = next(cell for cell in observations if cell["route"] == "python")
        variants = []
        for cell in observations:
            if cell["route"] == "python":
                continue
            name, language = ROUTES[cell["route"]]
            operation = OPERATIONS.get(cell["operation"], "Procedure unavailable")
            result = cell["status"]
            row = {"name": f"{name} · {operation}", "language": language, "version": version,
                   "status": result, "implementationType": "binding",
                   "nativeCheck": {"pass": "pass", "failure": "fail"}.get(result, "unavailable")}
            if cell.get("assertions") is not None:
                row["note"] = f"{cell['assertions']} assertions executed"
            if operands := cell.get("operands"):
                worst = max(operands, key=lambda value: value["max_scaled_error"])
                row["nativeDelta"] = {"value": worst["max_scaled_error"], "metric": "max. scaled error",
                                      "tolerance": worst["tolerance"], "acceptance": "maximum"}
                row["note"] = f"{sum(value['samples'] for value in operands)} numeric values compared"
            variants.append(row)
        method["scenarios"].append({
            "id": SCENARIO, "label": "Binding conformance · shared fixture", "libraries": [],
            "status": "pass" if all(row["status"] == "pass" for row in variants) else "fail",
            "native": {"name": "Methods portable via Python", "language": "Python", "version": version,
                       "status": baseline["status"], "primaryBinding": True},
            "basisNote": "Each host processes the same fixture as the portable Methods build, through the actual binding.",
            "variants": variants,
        })
        view["scenarioCount"] += 1
