"""Project verified standalone C++ outputs and pair shared binding fixtures."""

import json
from collections import defaultdict
from math import isfinite

from comparison_bindings import ROUTES, STANDALONE_DEDICATED_BASIS

from benchmarks.cross_binding.project_standalone_originals import ARTIFACT, project
from benchmarks.cross_binding.replay_witness_bindings import ARTIFACT as MATCHED_WITNESSES
from benchmarks.cross_binding.replay_witness_bindings import verification_errors as witness_errors
from benchmarks.cross_binding.run_matched_diagnostic_hosts import ARTIFACT as MATCHED_DIAGNOSTICS
from benchmarks.cross_binding.run_matched_diagnostic_hosts import verification_errors


def load_standalone(directory, revision, native_sha256):
    """Admit standalone C++ outputs measured on the exact candidate library of the evidence root."""
    path = directory / ARTIFACT
    data = json.loads(path.read_bytes())
    projection = project(directory, revision, native_sha256)
    if not projection["verified"] or data["driver"]["source_dirty"]:
        raise ValueError(f"Invalid standalone C++ evidence: {projection['errors']}")
    return data, path


def exact_role_fixtures(data, bindings):
    """Join each binding case to bitwise identical standalone outputs of the same role."""
    candidate, native = data["candidate"], bindings["native"]
    if (candidate["library_revision"], candidate["library_sha256"]) != (native["revision"], native["sha256"]):
        return {}
    fixture_sha = bindings["reference"]["fixture"]["sha256"]
    cases = defaultdict(dict)
    for cell in data["cells"]:
        provenance = cell["provenance"]
        (comparison,) = cell["comparisons"]
        if (cell["cohort"] != "role_fixture" or cell["expected_refusal"]
                or provenance["fixture_sha256"] != fixture_sha or not comparison["bitwise_identical"]):
            continue
        key = cell["method"], provenance["fixture_case_sha256"]
        cases[key][cell["operation"]] = cell["operands"]["native_c_abi"]
    return cases


def _admitted(cell, witnessed):
    """A passing C++ run is a direct scenario when an owning test recorded it, or when it is the fresh refit of the
    generic role fixture of a method that no owning test exercises. Binding-state imports and refusals never are."""
    if cell["expected_refusal"]:
        return False
    if cell["cohort"] != "role_fixture":
        return True
    return cell["operation"] == "refit" and cell["status"] == "pass" and cell["method"] not in witnessed


def add_standalone_evidence(view, receipt):
    methods = {method["id"]: method for method in view["methods"]}
    witnessed = {cell["method"] for cell in receipt["cells"]
                 if cell["cohort"] != "role_fixture" and not cell["expected_refusal"]}
    for cell in receipt["cells"]:
        if not _admitted(cell, witnessed):
            continue
        operands = cell["operands"]
        run = operands["native_c_abi"]
        (comparison,) = cell["comparisons"]
        scope = cell["provenance"]
        fixture = cell["cohort"] == "role_fixture"
        title = ("Role fixture refit" if fixture
                 else scope.get("invariant") or scope["test"].split("::")[-1].removeprefix("test_").replace("_", " "))
        result = {"name": "n4m", "language": "C++", "version": run["version"], "status": "measured",
                  "executionRoute": "native_c_abi", "symbol": " + ".join(run["symbols"])}
        delta = {"value": comparison["max_abs"], "metric": "Maximum absolute difference"}
        bindings = []
        if comparison["right"] == "python_binding":
            bindings.append({"name": "n4m", "language": "Python", "version": run["version"], "status": "measured",
                             "implementationType": "binding", "bindingRoute": "python", "nativeCheck": "pass",
                             "nativeDelta": delta})
        else:
            result["diagnosticDelta"] = delta
        methods[cell["method"]]["scenarios"].append({
            "id": cell["case_id"], "label": title, "status": "pass", "reference": None,
            "native": result, "variants": bindings, "libraries": [],
            "comparisonProtocol": "Standalone C++ role fixture refit" if fixture else "Standalone C++ scientific witness",
            "basisNote": ("The C++ role runner refits the method through the public C ABI with the parameters and inputs of "
                          "the generic binding fixture; the fixture data are not the SDK scope data."
                          if fixture else
                          "Same-input C ABI execution with a recorded numerical or exact typed-output check."),
        })
        view["scenarioCount"] += 1


def standalone_protocols(receipt):
    """Use the original test scope, inputs and comparisons in the generated method docs."""
    return {
        "release_sha": receipt["driver"]["source_revision"], "source_dirty": receipt["driver"]["source_dirty"],
        "host": {"python": receipt["driver"]["python"]},
        "cells": [{**cell, "status": "expected_refusal" if cell["expected_refusal"] else cell["status"],
                   "scenario": {"id": cell["case_id"], "inputs": cell["inputs"], "parameters": cell["params"]},
                   "witness": cell["provenance"].get("invariant"),
                   "test": {"path": cell["provenance"]["test"]} if "test" in cell["provenance"] else {}}
                  for cell in receipt["cells"]],
    }


def load_matched_diagnostics(directory, revision, native_sha256):
    path = directory / MATCHED_DIAGNOSTICS
    receipt = json.loads(path.read_bytes())
    candidate = receipt["candidate"]
    if (candidate["git_revision"] != revision or candidate["sha256"] != native_sha256
            or receipt["driver_source"]["dirty"] or not receipt["host_source"]["clean"]):
        raise ValueError("Matched diagnostics have different source or library provenance")
    if errors := verification_errors(directory, receipt):
        raise ValueError(f"Invalid matched diagnostic evidence: {errors[:5]}")
    return receipt, path


def load_matched_witnesses(directory, revision, native_sha256):
    """Verify direct dedicated operations with their actual portable and analysis builds."""
    path = directory / MATCHED_WITNESSES
    receipt = json.loads(path.read_bytes())
    portable = receipt["builds"]["portable"]
    if (receipt["candidate"]["revision"] != revision or portable["sha256"] != native_sha256
            or receipt["bindings"]["dirty"] or receipt["driver_source"]["dirty"]):
        raise ValueError("Dedicated witness source or library differs from the qualification")
    if errors := witness_errors(directory, receipt):
        raise ValueError(f"Invalid dedicated witness evidence: {errors[:5]}")
    return receipt, path


def _diagnostic_delta(comparison):
    difference = comparison.get("max_abs")
    if difference is None or not isfinite(difference):
        return None
    value = {"metric": "Maximum absolute difference", "value": difference}
    if not comparison["rtol"]:
        value["tolerance"] = comparison["atol"]
    return value


def add_matched_diagnostics(view, receipt):
    methods = {method["id"]: method for method in view["methods"]}
    cells = defaultdict(list)
    for cell in receipt["cells"]:
        cells[cell["scenario_id"]].append(cell)
    version = receipt["candidate"].get("version") or receipt["builds"]["portable"]["version"]
    for case in receipt["scenarios"]:
        if case["expected_refusal"]:
            continue
        native = {"name": "n4m", "language": "C++", "version": version,
                  "status": "measured", "executionRoute": "native_c_abi", "symbol": case["native"]["symbol"]}
        if build := receipt.get("builds", {}).get(case.get("build")):
            native["note"] = f"{case['build']} build · SHA-256 {build['sha256']}"
        reference = None
        if check := case.get("native_vs_reference"):
            external = case["reference"]
            if external.get("kind") == "analytic_witness":
                native["diagnosticDelta"] = _diagnostic_delta(check)
            else:
                packages = external.get("packages", {})
                library = next((name for name in packages if external["symbol"].lower().startswith(name.lower())),
                               next(iter(packages), external["language"]))
                namespace = {"scikit-learn": "sklearn", "scipy": "scipy"}.get(library)
                external_api = namespace and external["symbol"].startswith(f"{namespace}.")
                reference = {"name": library, "language": external["language"], "version": packages.get(library),
                             "status": "measured" if external_api else "Executed witness", "symbol": external["symbol"]}
                native.update(referenceCheck="pass" if check["pass"] else "fail", referenceDelta=_diagnostic_delta(check))
        variants = []
        for cell in cells[case["id"]]:
            name, language = ROUTES[cell["route"]]
            outcome = cell["outcome"]
            row = {"name": name, "language": language, "version": version, "implementationType": "binding",
                   "bindingRoute": cell["route"], "status": "measured" if cell["status"] == "ok" else cell["status"]}
            if outcome in {"route_refused", "api_limit"}:
                row["status"] = "Binding API limit"
                row["nativeCheck"] = "informational" if outcome == "api_limit" else "unavailable"
            if outcome == "runtime_limit":
                row["status"] = "Runtime reproducibility limit"
            for operand, prefix in (("vs_native", "native"), ("vs_reference", "reference")):
                if check := cell.get(operand):
                    result = "informational" if outcome == "api_limit" else "pass" if check["pass"] else "fail"
                    row[f"{prefix}Check"] = result
                    if delta := _diagnostic_delta(check):
                        row[f"{prefix}Delta"] = delta
                    if prefix == "native" and outcome in {"pass", "fail"}:
                        row["bindingConformance"] = {"basis": STANDALONE_DEDICATED_BASIS, "outcome": result}
            if note := cell.get("api_limit") or cell.get("runtime_limit") or cell.get("message"):
                row["note"] = note
            variants.append(row)
        methods[case["method"]]["scenarios"].append({
            "id": f"bindings/{case['id']}", "label": case["description"], "status": "pass",
            "comparisonProtocol": "Live diagnostic binding comparison", "reference": reference, "native": native,
            "variants": variants, "libraries": [],
            "basisNote": "The standalone C++ probe and the default binding APIs received the same recorded inputs.",
        })
        view["scenarioCount"] += 1


def diagnostic_protocols(receipt):
    limits = defaultdict(list)
    for cell in receipt["cells"]:
        if cell["outcome"] in {"route_refused", "api_limit", "runtime_limit"}:
            route = ROUTES[cell["route"]][0]
            reason = cell.get("api_limit") or cell.get("runtime_limit") or cell["message"]
            limits[cell["scenario_id"]].append(f"{route}: {reason}")
    return {
        "release_sha": receipt["driver_source"]["revision"], "source_dirty": receipt["driver_source"]["dirty"],
        "cells": [{"catalog_id": case["method"], "status": "expected_refusal" if case["expected_refusal"] else "pass",
                   "scenario": {"id": case["id"], "parameters": case.get("parameters"), "inputs": case["inputs"]},
                   "operation": case["native"]["symbol"], "witness": case["description"],
                   "test": {"source": case["inputs_embedded_in"]["native"]} if case.get("inputs_embedded_in") else {},
                   "expected_output": "Every supported binding is compared on the recorded data and parameter values.",
                   "route_limits": limits.get(case["id"], [])}
                  for case in receipt["scenarios"]],
    }
