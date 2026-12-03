"""Add executed scientific reference comparisons and native test receipts."""
from pathlib import PurePosixPath

from comparison_data import check_outcome, seed_fields

from benchmarks.parity_timing.reference_identity import (
    independent_implementation,
    is_owner_reference,
)
from catalog.scripts.validation_status import archived_reference


def scientific_reference(cell):
    """Distinguish a scientific reference from regression-fixture provenance."""
    kind = cell["source_kind"]
    if kind == "frozen_replay":
        review = cell.get("reference")
        if isinstance(review, dict) and review.get("id"):
            return independent_implementation(review)
    declared = cell.get("profile_id") or cell.get("scenario", {}).get("id")
    if kind == "independent_reference" or (kind == "frozen_output" and declared):
        witness = cell.get("witness") or cell.get("reference")
        if isinstance(witness, str) and witness:
            return None if is_owner_reference(witness) else witness
    if "fixture" in cell and (
        kind == "frozen_external" or (kind == "frozen_output" and declared)
    ):
        return PurePosixPath(cell["fixture"]["path"]).name
    return None


def _reference_version(symbol, versions):
    if "::" in symbol:
        package = symbol.split("::", 1)[0]
        version = versions.get(package, versions.get("R") if package == "stats" else None)
        language = "R"
    else:
        package = symbol.split(".", 1)[0]
        version = versions.get(package)
        language = "Python"
    return language, ", ".join(version) if isinstance(version, list) else version


def _replay(cell):
    case = cell["scenario"]
    operands = cell["operands"]
    frozen = "frozen_external" in operands
    reference = operands.get("frozen_external") or operands.get("r_stats")
    binding = operands.get("python_roles") or operands.get("python_c_abi", {})
    if reference is None:
        return {"id": case["id"], "label": f"{case['id']} · {cell['status']}", "libraries": [],
                "variants": [{"name": "Scientific comparison", "status": cell["status"],
                              "note": cell.get("reason")}]}
    language, version = _reference_version(reference["symbol"], reference["versions"])
    shape = " × ".join(str(n) for n in next(iter(case["inputs"].values()))["shape"])
    scenario = {"id": f"replay/{case['id']}" if frozen else case["id"],
                "label": f"{case['id']} · {shape} · {cell['status']}",
                "reference": {"name": reference["symbol"], "language": language, "version": version,
                              "status": "Frozen external output" if frozen else "Measured"},
                "variants": [], "libraries": []}
    if measured := reference.get("timing"):
        scenario["reference"].update(milliseconds=measured["value"], note=measured["scope"],
                                     statistic=measured["statistic"], samples=measured["sample_count"])
    # Each output has its own tolerance and can fail independently of the spectrum.
    for comparison in cell["comparisons"]:
        product = comparison.get("output", "spectrum" if frozen else "adjusted probabilities")
        row = {"name": f"Methods {'generic roles' if frozen else 'C ABI'} · {product}", "language": "Python",
               "version": binding.get("version"), "status": comparison["status"],
               "referenceCheck": check_outcome(comparison["status"]),
               "note": comparison.get("reason") or
                       f"Elementwise allclose · rtol {comparison['rtol']:g} · atol {comparison['atol']:g}"}
        if comparison.get("max_absolute_delta") is not None:
            row["referenceDelta"] = {"value": comparison["max_absolute_delta"], "metric": "max. absolute error"}
        measured = binding.get("timing")
        if measured and not scenario["variants"]:
            if measured["unit"] != "ms":
                raise ValueError(f"Unknown family timing unit for {case['id']}")
            row.update(milliseconds=measured["value"], statistic=measured["statistic"],
                       samples=measured["sample_count"])
            row["note"] += f" · {measured['scope']} (shared by outputs)"
        row["primaryBinding"] = True
        scenario["variants"].append(row)
    if not scenario["variants"]:
        scenario["variants"].append({"name": "Methods generic roles" if frozen else "Methods C ABI", "language": "Python",
                                     "status": cell["status"], "note": cell.get("reason")})
    return scenario


def _receipt(cell):
    test = cell["test"]
    witness = test.get("case") or test.get("suite") or test["path"].split(":")[-1]
    kind = cell["source_kind"]
    notes = [cell.get("witness"), cell.get("expected_output"), cell.get("metric"), cell.get("fixture", {}).get("path"),
             ", ".join(cell.get("scenario_ids", [])), test.get("path")]
    native_test = "suite" in test
    row = {"name": test.get("suite") or "Methods Python binding", "language": "C++" if native_test else "Python",
           "status": cell["status"], "note": " · ".join(filter(None, notes))}
    scenario = {"id": f"test/{witness}", "label": f"{cell['operation']} · {witness}", "libraries": [], "variants": []}
    if native_test:
        scenario["native"] = row
    else:
        scenario["variants"].append(row)
    if reference := scientific_reference(cell):
        if cell["status"] in {"pass", "fail", "missing_or_failed"}:
            row["referenceCheck"] = {"pass": "pass", "fail": "fail", "missing_or_failed": "unavailable"}[cell["status"]]
        language = ("R" if reference.startswith("R ") else "Python") if (
            cell.get("witness") or kind == "independent_reference"
        ) else "Fixture"
        scenario["reference"] = {"name": reference, "language": language, "status": kind.replace("_", " ")}
        if kind == "frozen_replay":
            scenario["reference"]["version"] = ", ".join(
                f"{name} {version}" for name, version in cell["reference"]["environment"].items()
            )
    return scenario


def add_family_evidence(view, evidence):
    if evidence["schema_version"] != 1:
        raise ValueError("Unsupported family evidence schema")
    methods = {m["id"]: m for m in view["methods"]}
    count = 0
    for cell in evidence["cells"]:
        if "method" not in cell:
            raise ValueError(f"Unattributed family evidence: {cell['status']}")
        if archived_reference(cell):
            continue
        method = methods[cell["method"]]
        scenario = _replay(cell) if "operands" in cell else _receipt(cell)
        scenario["status"] = cell["status"]
        scenario.update(seed_fields(method, cell.get("scenario", {}).get("parameters")))
        method["scenarios"].append(scenario)
        count += 1
    view["scenarioCount"] += count
