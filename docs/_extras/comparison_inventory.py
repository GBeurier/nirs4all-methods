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


def _failed_scenarios(method):
    return [scenario for scenario in method.get("scenarios", []) if scenario.get("status") in FAILED_CASES]


def _first_failure_url(method, failures):
    if not failures:
        return None
    return "./index.html?" + urlencode({
        "evidence": "predict", "method": method["id"], "scenario": failures[0]["id"],
    })



def validation_inventory(view):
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
        })
    return [{"name": name, "rows": groups[category]} for category, name in CATEGORIES.items()]


def write_validation_csv(path, groups):
    fields = ("name", "id", "family", "category", "status", "reason", "variants", "failed_scenarios", "first_failure", "documentation")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row for group in groups for row in group["rows"])
