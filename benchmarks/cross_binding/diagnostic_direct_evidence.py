# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Match fresh standalone diagnostic calls to their versioned SDK operands."""

import argparse
import json
import os
import shutil
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmarks.cross_binding.pipeline_qualification import (
    compare_diagnostic_outputs,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed

FIELD = "diagnosticDirectReceipt"
SCHEMA = "nirs4all-methods.diagnostic-direct.v1"
BUILD_FIELDS = ("library_revision", "library_version", "methods_library_sha256", "native_probe_sha256", "build_profile")


def _operands(root, case):
    native = (case.get("cppReference") or case["cppNative"])["archive"]
    relatives = [native]
    if not case.get("cppReference"):
        relatives.append(case["reference"])
    paths = [(root / relative).resolve() for relative in relatives]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError(f"{case['id']}: a diagnostic archive path leaves the evidence directory")
    records = [read_sealed(path) for path in paths]
    return records[0], records[1] if len(records) == 2 else None


def _identity(native, reference):
    cpp = native["run"]["runtime"]
    source = reference["run"]["runtime"] if reference else None
    identity = {
        "build": {key: cpp[key] for key in BUILD_FIELDS},
        "nativeArchiveSha256": native["sha256"],
        "datasetSha256": native["dataset_sha256"],
    }
    if source:
        identity.update(reference_versions=source["reference_versions"], python=source["python"],
                        referenceArchiveSha256=reference["sha256"])
    return identity


def _checks(method, identifier, native, reference, revision, receipt):
    if (receipt["schema"], receipt["method"], receipt["case"], receipt["identity"]) != (
            SCHEMA, method, identifier, _identity(native, reference)):
        raise ValueError(f"{method}/{identifier}: standalone diagnostic names a different experiment")
    operands = ((native, "methods"), (reference, "reference")) if reference else ((native, "reference"),)
    for archived, role in operands:
        run = archived["run"]
        if ((run["method"], run["scenario"], run["mode"], run["role"]) != (method, identifier, "in-n4a", role)
                or archived["dataset_sha256"] != receipt["identity"]["datasetSha256"]):
            raise ValueError(f"{method}/{identifier}: the two SDK archives have different inputs or roles")
    if receipt["identity"]["build"]["library_revision"] != revision:
        raise ValueError(f"{method}/{identifier}: the standalone run used a different Methods revision")
    [source] = native["result"]["outputs"]
    if receipt["native"] != source:
        raise ValueError(f"{method}/{identifier}: a standalone operand differs from its SDK execution")
    if reference is None:
        if receipt["reference"] is not None or receipt["checks"]:
            raise ValueError(f"{method}/{identifier}: a native reference has no external comparison")
        return []
    [expected] = reference["result"]["outputs"]
    if receipt["reference"] != expected:
        raise ValueError(f"{method}/{identifier}: the standalone reference differs from its SDK execution")
    fields = compare_diagnostic_outputs(receipt["native"], receipt["reference"])
    if fields != receipt["checks"]:
        raise ValueError(f"{method}/{identifier}: standalone comparisons differ from the measured diagnostic fields")
    return fields


def project(root, method, case, scenario, revision):
    """Project a verified native/third-party comparison over the archived rows."""
    path = (root / case[FIELD]).resolve()
    expected = root / method / case["id"] / "diagnostic-direct.json"
    if path != expected:
        raise ValueError(f"{method}/{case['id']}: invalid standalone diagnostic receipt path")
    native, reference = _operands(root, case)
    receipt = json.loads(path.read_bytes())
    checks = _checks(method, case["id"], native, reference, revision, receipt)
    [node] = native["recipe"]["pipeline"]
    measured = native["run"]["runtime"]
    symbol = measured.get("symbol") or node["entry"]
    if reference is None:
        row = {"name": "n4m", "language": "C++", "symbol": symbol, "status": "measured",
               "version": measured["library_version"], "executionRoute": "native_c_abi"}
        return {"id": f"cli/{case['id']}", "label": case["label"], "status": "pass",
                "comparisonProtocol": "Direct C++ and C++ diagnostic pipeline on matched inputs",
                "canonicalReferenceOperand": "native", "reference": row.copy(), "native": row,
                "libraries": [], "variants": []}
    verdict = "pass" if all(field["status"] == "pass" for field in checks) else "fail"
    row = scenario["reference"]
    named = {key: row[key] for key in ("name", "language", "symbol", "version", "composition", "analyticalControl")
             if key in row}
    return {
        "id": f"cli/{case['id']}", "label": case["label"], "status": verdict,
        "comparisonProtocol": "Direct C++ and reference on matched pipeline inputs",
        "reference": {**named, "status": "measured", "note": "Direct call on the same typed operands and package versions."},
        "native": {"name": "n4m", "language": "C++", "symbol": symbol, "status": "measured",
                   "version": receipt["identity"]["build"]["library_version"], "executionRoute": "native_c_abi",
                   "referenceCheck": verdict, "referenceDelta": {"metric": "Maximum absolute diagnostic difference",
                                                                 "value": max(field["max_absolute_error"] for field in checks)}},
        "libraries": [], "variants": [],
        "basisNote": "The two standalone calls reproduce their respective SDK outputs on the same numeric inputs.",
    }


def measure(root, method, case, build_root, revision):
    """Repeat both operations directly, outside the SDK scheduler, on archived operands."""
    import platform

    import numpy as np

    from benchmarks.cross_binding import cpp_pipeline_diagnostics as cpp
    from benchmarks.cross_binding import sdk_diagnostic_profiles as profiles
    from benchmarks.cross_binding.run_diagnostic_qualification import (
        SPECTRAL_DIAGNOSTICS,
        archive_parameters,
        decode_tensor,
        primary_roles,
        spectral_diagnostic,
        tensor,
    )

    native, reference = _operands(root, case)
    [node], [reference_node] = (record["recipe"]["pipeline"] for record in (native, reference))
    entry, label = node["entry"], node["label"]
    profile = profiles.profiles().get((entry, label))
    if entry not in SPECTRAL_DIAGNOSTICS or profile is None or reference_node["implementation"] != profile.implementation:
        raise ValueError(f"{entry}/{label}: no standalone extended diagnostic profile for the archived call")
    identity = _identity(native, reference)
    packages = identity["reference_versions"]
    if (not packages or any(version(package) != pin for package, pin in packages.items())
            or platform.python_version() != identity["python"]):
        raise ValueError(f"{entry}/{label}: standalone reference did not load the archived Python and packages")
    params = archive_parameters(node["parameters"], decode=True)
    if (params != profile.parameters
            or any(node[key] != reference_node[key] for key in ("entry", "label", "parameters"))):
        raise ValueError(f"{entry}/{label}: diagnostic recipe parameters differ")
    dataset = native["dataset"]
    arrays = {key: decode_tensor(value) for key, value in dataset["auxiliary"].items()}
    for role, (x_name, y_name) in primary_roles(entry, label).items():
        arrays[x_name] = decode_tensor(dataset[role]["x"])
        if y_name is not None:
            arrays[y_name] = decode_tensor(dataset[role]["y"])
    probe = cpp.identify(build_root, revision, entry, None)
    if any(probe.get(key) != value for key, value in identity["build"].items()):
        raise ValueError(f"{entry}/{label}: the standalone diagnostic probe differs from the SDK run")

    def output(record, values):
        [saved] = record["result"]["outputs"]
        if values.keys() != saved["fields"].keys():
            raise ValueError(f"{entry}/{label}: standalone diagnostic emitted different fields")
        return {**saved, "fields": {name: tensor(np.asarray(value, dtype=saved["fields"][name]["dtype"]))
                                    for name, value in values.items()}}

    direct_cpp = output(native, spectral_diagnostic(probe["probe"], profile, arrays, params))
    direct_reference = output(reference, profiles.evaluate(profile, arrays, reference=True))
    receipt = {"schema": SCHEMA, "method": method, "case": case["id"], "identity": identity,
               "native": direct_cpp, "reference": direct_reference,
               "checks": compare_diagnostic_outputs(direct_cpp, direct_reference)}
    _checks(method, case["id"], native, reference, revision, receipt)
    return receipt


def measure_recorded(root, method, case, build_root, revision, role_runner):
    """Call the numerical executor directly on the same recorded inputs as the SDK controller."""
    import platform

    from benchmarks.cross_binding import cpp_pipeline_diagnostics as cpp
    from benchmarks.cross_binding.run_diagnostic_qualification import (
        decode_tensor,
        evaluate_diagnostic,
        primary_roles,
    )
    from benchmarks.parity_timing.registry import R_PACKAGE_VERSIONS

    native, reference = _operands(root, case)
    identity = _identity(native, reference)
    [node] = native["recipe"]["pipeline"]
    entry, label = node["entry"], node["label"]
    probe = cpp.identify(build_root, revision, entry, role_runner)
    if any(probe.get(key) != value for key, value in identity["build"].items()):
        raise ValueError(f"{entry}/{label}: the standalone diagnostic probe differs from the SDK run")
    dataset = native["dataset"]
    arrays = {key: decode_tensor(value) for key, value in dataset["auxiliary"].items()}
    for role, (x_name, y_name) in primary_roles(entry, label).items():
        arrays[x_name] = decode_tensor(dataset[role]["x"])
        if y_name is not None:
            arrays[y_name] = decode_tensor(dataset[role]["y"])
    [saved] = native["result"]["outputs"]
    configured = {**probe["probe"], "shapes": {name: field["shape"] for name, field in saved["fields"].items()}}
    direct_cpp = evaluate_diagnostic(node, arrays, dataset, native=configured)
    direct_reference = None
    if reference:
        [reference_node] = reference["recipe"]["pipeline"]
        packages = identity["reference_versions"]
        if "R" in packages:
            installed = {name: R_PACKAGE_VERSIONS.get("base" if name == "R" else name.lower()) for name in packages}
        else:
            installed = {name: version(name) for name in packages}
        if not packages or installed != packages or platform.python_version() != identity["python"]:
            raise ValueError(f"{entry}/{label}: standalone reference did not load the archived Python and packages")
        if any(node[key] != reference_node[key] for key in ("entry", "label", "parameters")):
            raise ValueError(f"{entry}/{label}: diagnostic recipe parameters differ")
        direct_reference = evaluate_diagnostic(reference_node, arrays, dataset)
    receipt = {"schema": SCHEMA, "method": method, "case": case["id"], "identity": identity,
               "native": direct_cpp, "reference": direct_reference,
               "checks": compare_diagnostic_outputs(direct_cpp, direct_reference) if reference else []}
    _checks(method, case["id"], native, reference, revision, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    preview = args.preview.resolve(strict=True)
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(preview):
        parser.error("--out must be a new directory outside the measured preview")
    index = json.loads((preview / "index.json").read_bytes())
    results, errors = Counter(), []
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "preview"
        copy_file = os.link if preview.stat().st_dev == Path(temp).stat().st_dev else shutil.copy2
        shutil.copytree(preview, stage, copy_function=copy_file)
        for method, entry in index.items():
            for case in entry["cases"]:
                if case.get("kind") != "diagnostics" or not case.get("cppNative"):
                    continue
                try:
                    receipt = measure(preview, method, case, args.build_root, args.revision)
                except (KeyError, ValueError, RuntimeError) as error:
                    errors.append({"method": method, "case": case["id"], "reason": str(error)})
                    continue
                path = Path(case["reference"]).parent / "diagnostic-direct.json"
                if (stage / path).exists():
                    raise FileExistsError(stage / path)
                write_json(stage / path, receipt)
                case[FIELD] = path.as_posix()
                results[method] += 1
        temporary = stage / "index.tmp"
        write_json(temporary, index)
        temporary.replace(stage / "index.json")
        if results:
            stage.rename(args.out)
    print(json.dumps({"comparisons": results, "refused": errors}, indent=2))
    return int(bool(errors) or not results)


if __name__ == "__main__":
    raise SystemExit(main())
