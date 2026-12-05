"""Publish the binding runs made on the exact inputs of the direct spectral scenarios.

The receipt holds, per scenario, the output of the Python binding (carried from the frozen live-spectral receipt)
and of the R, npm/WASM, Octave and Rust bindings run on the same bytes, each compared with the C++ output bit for
bit and with the independent reference by the rule the frozen receipt recorded for the C++ output. The rows added
here join the scenario the frozen receipt already published; nothing creates a scenario, relabels a shared fixture
or changes a recorded verdict, delta or tolerance.
"""

import hashlib
import json

from comparison_bindings import ROUTES
from comparison_data import check_outcome

from benchmarks.cross_binding.run_matched_direct_spectral_hosts import (
    ARTIFACT,
    REFERENCE_ROUTES,
    data_errors,
    operand_name,
)
from benchmarks.cross_binding.run_matched_direct_spectral_hosts import (
    ROUTES as HOST_FAMILY,
)
from benchmarks.cross_binding.validation_limits import native_numerical_limit

MATCHED_DIRECT_SPECTRAL = ARTIFACT
HOST_ROUTES = tuple(route for route in REFERENCE_ROUTES if route != "python")
# The version each host reports for the library it loaded, by the key its runtime record uses.
HOST_VERSION = {"r": "native_version", "js_wasm": "package_version", "octave": "package_version",
                "rust_linked": "version", "rust_dynamic": "version"}
DELTA = "max. absolute error"


def admitted_spectral_cells(companions):
    """The live-spectral cells the release gate admitted, by scenario id, from the receipt the site itself publishes."""
    coverage = companions["coverage-v1.json"][0]
    direct = companions.get("live-spectral-v1.json")
    if direct:
        from comparison_direct import verified_cases

        receipt, path = direct
        return {cell["scenario"]["id"]: cell for cell in verified_cases(path.name, receipt, path, coverage)}
    family, path = companions["family-evidence-v1.json"]
    check = coverage.get("family_reference_check") or {}
    if hashlib.sha256(path.read_bytes()).hexdigest() != check.get("sha256"):
        raise ValueError("Family evidence is not the receipt the coverage report admitted")
    admitted = set(check["direct_reference_scenario_ids"])
    return {cell["scenario"]["id"]: cell for cell in family["cells"]
            if cell.get("scenario", {}).get("id") in admitted and cell.get("operation") and "operands" in cell}


def host_errors(receipt):
    """Each host must report the library version and revision the receipt was measured on."""
    errors = []
    for route in HOST_ROUTES:
        runtime = receipt["hosts"].get(HOST_FAMILY[route])
        if runtime is None:
            continue
        if runtime.get(HOST_VERSION[route]) != receipt["native"]["version"]:
            errors.append(f"{route}: loaded library version {runtime.get(HOST_VERSION[route])!r} is not the candidate's")
        if route.startswith("rust") and runtime.get("git_revision") != receipt["revision"]:
            errors.append(f"{route}: library revision {runtime.get('git_revision')!r} is not the candidate's")
    return errors


def load_matched_direct_spectral(directory, revision, companions):
    """Read the receipt only when every cell is the frozen, admitted scenario it claims to be."""
    path = directory / ARTIFACT
    receipt = json.loads(path.read_bytes())
    archived = admitted_spectral_cells(companions)
    release = {receipt["revision"], receipt["native"]["git_revision"], receipt["source_archive"]["release_sha"]}
    if release != {revision}:
        raise ValueError("Matched direct spectral evidence has a different source revision")
    if receipt["harness"]["status"] or any(not cell["fresh_native_equals_recorded"] for cell in receipt["cells"]):
        raise ValueError("Matched direct spectral evidence was not measured by a clean harness on the recorded C++ output")
    direct = companions.get("live-spectral-v1.json")
    if direct and hashlib.sha256(direct[1].read_bytes()).hexdigest() != receipt["source_archive"]["sha256"]:
        raise ValueError("Matched direct spectral evidence ran on another live-spectral receipt")
    if errors := [*host_errors(receipt), *data_errors(directory, receipt, archived)]:
        raise ValueError(f"Invalid matched direct spectral evidence: {errors[:5]}")
    return receipt, path


def _edge(cell, left, right):
    return next((edge for edge in cell["comparisons"] if edge["left"] == left and edge["right"] == right), None)


def _delta(edge):
    value = {"value": edge["max_absolute_delta"], "metric": DELTA}
    if edge["rtol"] == 0:
        value["tolerance"] = edge["atol"]
    return value


def _rule(edge):
    return f"elementwise allclose · rtol {edge['rtol']:g} · atol {edge['atol']:g}"


def _runtime(receipt, route):
    host = receipt["hosts"].get(HOST_FAMILY[route], {})
    packages = receipt["packages"]
    return {
        "r": f"R {host.get('r')} · n4m R package {host.get('package_version')}",
        "js_wasm": f"Node {host.get('node')} · n4m.wasm {str(host.get('wasm_sha256'))[:12]}",
        "octave": f"Octave {host.get('octave')} · n4m MEX package {host.get('package_version')}",
        "rust_linked": f"n4m crate {packages['rust_crate']} · linked to libn4m",
        "rust_dynamic": f"n4m crate {packages['rust_crate']} · libn4m loaded at run time",
    }[route]


def _package_version(receipt, route):
    """The version of the binding package that ran, as the other binding rows of the scenario state it."""
    packages, host = receipt["packages"], receipt["hosts"].get(HOST_FAMILY[route], {})
    found = {"r": packages.get("r_package"), "js_wasm": packages.get("npm"), "octave": host.get("package_version"),
             "rust_linked": packages.get("rust_crate"), "rust_dynamic": packages.get("rust_crate")}[route]
    return str(found or receipt["native"]["version"]).split("+", 1)[0]


def _identity(measure):
    if measure["identical"]:
        return "bit-identical to the C++ output"
    detail = (f"{measure['differing_entries']} of {measure['entries']} entries differ from the C++ output"
              if measure["differing_entries"] is not None else "the shape differs from the C++ output")
    return detail + (f", by up to {measure['max_ulp']} ulp" if measure["max_ulp"] else "")


def _binding_checks(cell, route, reviewed):
    """Verdicts of one binding against the independent reference, and against C++ when the receipt measured it."""
    canonical = cell["canonical_reference"]
    reference, native = _edge(cell, operand_name(route), canonical), _edge(cell, operand_name(route), "native_c_abi")
    cpp = _edge(cell, "native_c_abi", canonical)
    fields = {"referenceCheck": check_outcome(reference["status"]), "referenceDelta": _delta(reference)}
    exact = native is not None and native["status"] == "pass"
    # A measured failure stays a failure. It points at the reviewed limit only when this binding's output is the
    # bit-identical output of the C++ run whose failure that limit documents, with the same measured delta.
    if (reviewed and fields["referenceCheck"] == "fail" and exact and cpp["status"] == reference["status"]
            and cpp["max_absolute_delta"] == reference["max_absolute_delta"]):
        fields["reviewedReferenceLimit"] = reviewed
    return fields, reference, native


def _host_row(receipt, cell, route, reviewed):
    name, language = ROUTES[route]
    operand = cell["operands"][operand_name(route)]
    row = {"name": f"{name} · output", "implementationName": name, "language": language,
           "version": _package_version(receipt, route), "implementationType": "binding",
           "bindingRoute": route, "primaryBinding": False}
    if operand["status"] != "measured":
        return {**row, "status": "Binding run refused", "nativeCheck": "unavailable", "note": operand["reason"]}
    fields, reference, native = _binding_checks(cell, route, reviewed)
    measure = cell["bit_identity_vs_native"][route]
    cpp = _edge(cell, "native_c_abi", cell["canonical_reference"])
    notes = [operand["symbol"], _runtime(receipt, route), f"libn4m {receipt['native']['version']}",
             f"Output {_identity(measure)}",
             f"Against the reference: {_rule(reference)}", f"Against C++: {_rule(native)}"]
    if cpp["status"] != "pass":
        notes.append("The C++ output of this scenario is outside the reference tolerance; this binding's own value is the delta shown")
    if operand.get("terminal_targets"):
        notes.append(f"Pipeline terminal fit on {operand['terminal_targets']}")
    return {**row, "status": "measured", "nativeCheck": check_outcome(native["status"]), "nativeDelta": _delta(native),
            "bitIdentity": measure, **fields, "note": " · ".join(notes)}


def _python_row(case, cell, reviewed):
    """The Python binding row the frozen receipt already published gains its own verdict against the reference."""
    row = next((item for item in case["variants"]
                if item.get("bindingRoute") == "python" and item.get("implementationType") == "binding"), None)
    if row is None or _edge(cell, "python_roles", cell["canonical_reference"]) is None:
        return
    fields, reference, _ = _binding_checks(cell, "python", reviewed)
    row.update(fields)
    row["note"] = " · ".join(filter(None, (row.get("note"), f"Against the reference: {_rule(reference)}")))


GAP_NOTE = ("The R, npm/WASM, Octave and Rust bindings ran the generic fit and transform role on the exact arrays of "
            "this scenario. Each output is compared with the C++ output bit for bit and with the independent "
            "reference by the rule recorded for the C++ output.")


def _gap_reason(cell):
    if cell["operation"] != "fit_transform":
        return f"the {cell['operation']} operation is outside the generic fit and transform role"
    return "the scenario needs a dedicated entry or returns a fitted axis that the host adapters do not read"


def add_matched_direct_spectral(view, receipt, archived):
    methods = {method["id"]: method for method in view["methods"]}
    ran = {cell["scenario"]["id"] for cell in receipt["cells"]}
    for cell in receipt["cells"]:
        case = next((item for item in methods.get(cell["method"], {}).get("scenarios", ())
                     if item["id"] == cell["scenario"]["id"]), None)
        if case is None:
            raise ValueError(f"{cell['scenario']['id']}: the frozen scenario is not published")
        # The exact documented configuration of the archived cell, never a pattern over this cohort's own edges.
        reviewed = native_numerical_limit(archived[cell["scenario"]["id"]])
        _python_row(case, cell, reviewed)
        for route in HOST_ROUTES:
            case["variants"].append(_host_row(receipt, cell, route, reviewed))
        case["basisNote"] = " ".join(filter(None, (case.get("basisNote"), GAP_NOTE)))
    # Scenarios of the same methods that no host ran stay visible instead of silently counting as covered.
    for scenario, cell in archived.items():
        method = methods.get(cell["method"])
        if method is None or scenario in ran:
            continue
        if any(entry["method"] == cell["method"] for entry in receipt["cells"]):
            case = next((item for item in method["scenarios"] if item["id"] == scenario), None)
            if case is not None:
                case["bindingGaps"] = {route: _gap_reason(cell) for route in HOST_ROUTES}


def matched_direct_spectral_protocols(receipt):
    """The recorded procedure of every scenario, for the generated method pages."""
    cells = []
    for cell in receipt["cells"]:
        canonical = cell["canonical_reference"]
        limits = []
        for route in HOST_ROUTES:
            operand = cell["operands"][operand_name(route)]
            label = ROUTES[route][0]
            if operand["status"] != "measured":
                limits.append(f"{label}: {operand['reason']}")
            elif not cell["bit_identity_vs_native"][route]["identical"]:
                limits.append(f"{label}: {_identity(cell['bit_identity_vs_native'][route])}; against the reference "
                              f"{cell['binding_reference_status'][route]}")
        failed = [route for route, status in cell["binding_reference_status"].items() if status not in {"pass", "unmeasured"}]
        cells.append({
            "catalog_id": cell["method"], "source_kind": cell["source_kind"],
            "status": "fail" if failed or cell["reference_status"] != "pass" else "pass",
            "scenario": cell["scenario"], "operation": cell["operation"],
            "witness": "Each binding output is compared with the C++ output bit for bit and with the independent reference by the recorded rule.",
            "expected_output": "Agreement with the independent reference within the recorded tolerance; bit identity with C++ is recorded separately.",
            "operands": {key: cell["operands"][key] for key in ("native_c_abi", canonical)},
            "comparisons": [edge for edge in cell["comparisons"] if edge["right"] == canonical and edge["left"] == "native_c_abi"],
            "route_limits": limits,
        })
    return {"release_sha": receipt["revision"], "source_dirty": bool(receipt["harness"]["status"]), "cells": cells}
