"""Project verified standalone C++ outputs and pair shared binding fixtures."""

import json
from collections import defaultdict

from benchmarks.cross_binding.project_standalone_originals import ARTIFACT, project


def load_standalone(directory, revision, binding_receipt):
    """Use the same candidate and fixture identity as the verified binding campaign."""
    path = directory / ARTIFACT
    native = binding_receipt["native"]
    data = json.loads(path.read_bytes())
    projection = project(directory, revision, native["sha256"])
    if not projection["verified"] or data["driver"]["source_dirty"]:
        raise ValueError(f"Invalid standalone C++ evidence: {projection['errors']}")
    return data, path


def exact_role_fixtures(data, bindings):
    """Join each binding case to bitwise identical standalone outputs of the same role."""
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


def add_standalone_evidence(view, receipt):
    methods = {method["id"]: method for method in view["methods"]}
    for cell in receipt["cells"]:
        if cell["cohort"] == "role_fixture" or cell["expected_refusal"]:
            continue
        operands = cell["operands"]
        run = operands["native_c_abi"]
        (comparison,) = cell["comparisons"]
        scope = cell["provenance"]
        title = scope.get("invariant") or scope["test"].split("::")[-1].removeprefix("test_").replace("_", " ")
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
            "comparisonProtocol": "Standalone C++ scientific witness",
            "basisNote": "Same-input C ABI execution with a recorded numerical or exact typed-output check.",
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
