# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay stock spectral alternatives on their shared CLI and SDK fixtures."""

import argparse
import hashlib
import json
import platform
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.cross_binding import spectral_direct_evidence as direct
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import spectral_comparison
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.reference_identity_proof import read_sealed

FIELD = "standaloneSpectralLibrariesReceipt"
SCHEMA = "nirs4all-methods.standalone-spectral-libraries.v1"
FILENAME = "standalone-spectral-libraries.json"
PINS = {"numpy": "numpy", "scipy": "scipy", "scikit_learn": "scikit-learn",
        "pybaselines": "pybaselines"}
PROSPECTR = {"prospectr::standardNormalVariate": "snv", "prospectr::msc": "msc"}
R_TRANSFER = "base::qr + base::qr.coef"


def operands(root, method, case, revision):
    native, reference, identity = direct.operands(root, method, case, revision)
    measurement = json.loads((root / case[direct.FIELD]).read_bytes())
    direct.check(case, native, reference, identity, measurement)
    return native, reference, identity, measurement["reference"]


def measure(archive, reference, native, factories):
    from threadpoolctl import threadpool_limits

    from benchmarks.cross_binding.run_transform_qualification import Float64Transformer

    runtime = archive["run"]["runtime"]
    if (runtime["python"] != platform.python_version()
            or any(runtime[key] != version(package) for key, package in PINS.items() if key in runtime)):
        raise ValueError("the standalone spectral library environment does not match the SDK run")
    step, observer = archive["recipe"]["pipeline"]
    if observer != reference["recipe"]["pipeline"][-1] or archive["dataset_sha256"] != native["dataset_sha256"]:
        raise ValueError("the spectral alternative names a different protocol or fixture")
    fit, query, target = direct._batch(native["run"]["runtime"], native["dataset"])
    orient = observer.get("params", {}).get("output") == "component_scores"
    with threadpool_limits(limits=1):
        started = perf_counter()
        model = Float64Transformer(factories[step["operator"]](**step["params"]), orient_components=orient)
        values = model.fit(fit, target).transform(query)
        elapsed = (perf_counter() - started) * 1000
    return direct._typed_output(archive, values, None), elapsed


def measure_r(archive, reference, rscript):
    from benchmarks.cross_binding.run_r_calibration_transfer import execute
    from benchmarks.cross_binding.spectral_live_evidence import r_prospectr

    step = archive["recipe"]["pipeline"][0]
    data = reference["dataset"]
    if archive["dataset_sha256"] != reference["dataset_sha256"]:
        raise ValueError("the R alternative names another fixture")
    recipe, symbol = archive["recipe"], step["operator"]
    recorded = archive["run"]["runtime"]
    if symbol == R_TRANSFER:
        values, runtime = execute(recipe, data, rscript, "direct")
        observed = hashlib.sha256(values.astype("<f8", copy=False).tobytes()).hexdigest()
        if observed != recorded["direct_sha256"]:
            raise ValueError("the R transfer output differs from the direct output bound to the SDK archive")
    else:
        fit, query = (np.asarray(data[partition]["x"], dtype=np.float64) for partition in ("fit", "evaluate"))
        values, runtime = r_prospectr(PROSPECTR[symbol], fit, query, with_timing=True, rscript=rscript)
    elapsed = runtime.pop("elapsed_ms")
    if any(recorded[key] != value for key, value in runtime.items()):
        raise ValueError("the R alternative used a different language or library version")
    return direct._typed_output(archive, values, None), elapsed


def comparison(direct_reference, output, declared):
    tolerance = declared["referenceDelta"]["tolerance"]
    return spectral_comparison({"alternative": {"outputs": [output]}, "reference": {"outputs": [direct_reference]}},
                               "alternative", "reference", "direct_vs_live_reference",
                               {"atol": tolerance, "rtol": 0.0})


def project(root, method, case, scenario, revision):
    path = (root / case[FIELD]).resolve()
    if path != root / method / case["id"] / FILENAME:
        raise ValueError("invalid standalone spectral library receipt path")
    _, _, identity, reference = operands(root, method, case, revision)
    receipt = json.loads(path.read_bytes())
    if receipt["schema"] != SCHEMA or receipt["identity"] != identity:
        raise ValueError("the standalone spectral libraries name another experiment")
    declared = dict(zip((link["path"] for link in case["libraryArchives"]), scenario["libraries"], strict=True))
    result = []
    for relative, row in receipt["libraries"].items():
        archived = read_sealed(root / relative)
        if row["archiveSha256"] != archived["sha256"] or archived["dataset_sha256"] != identity["datasetSha256"]:
            raise ValueError("the standalone spectral alternative names a different SDK archive or fixture")
        direct._check_spectral_output(case, relative, archived, row["output"])
        baseline = declared[relative]
        check = comparison(reference, row["output"], baseline)
        warning = check["status"] == "fail" and baseline.get("externalWarning") and baseline.get("note")
        result.append({**baseline, "status": "measured", "milliseconds": row["milliseconds"],
                       "referenceCheck": "informational" if warning else check["status"],
                       "referenceDelta": {"metric": "Max absolute spectral difference", "value": check["max_abs_error"],
                                          "tolerance": baseline["referenceDelta"]["tolerance"]}})
    return result


def run(args):
    from benchmarks.cross_binding.run_python_spectral_libraries import FACTORIES
    from benchmarks.cross_binding.run_transform_qualification import transform_estimator

    root, out = args.preview.resolve(strict=True), args.out.resolve()
    if out.is_relative_to(root):
        raise ValueError("--out must be outside the measured preview")
    out.mkdir()
    factories = {**FACTORIES, "pybaselines.Baseline.beads": lambda **params: transform_estimator(
        "pybaselines.Baseline.beads", params)}
    index = json.loads((root / "index.json").read_bytes())
    summary, refused = Counter(), []
    for method, entry in index.items():
        scenarios = {item["id"]: item for item in entry["scenarios"]}
        for case in entry["cases"]:
            if direct.FIELD not in case or not case.get("libraryArchives"):
                continue
            rows, baseline = {}, None
            scenario = scenarios[case["id"]]
            for link, declaration in zip(case["libraryArchives"], scenario["libraries"], strict=True):
                archived = read_sealed(root / link["path"])
                operator = archived["recipe"]["pipeline"][0].get("operator")
                is_r = operator in PROSPECTR or operator == R_TRANSFER
                if (args.rscript and not is_r) or (not args.rscript and operator not in factories):
                    continue
                try:
                    if baseline is None:
                        baseline = operands(root, method, case, args.revision)
                    native, reference, identity, paired = baseline
                    output, elapsed = (measure_r(archived, reference, args.rscript) if is_r
                                       else measure(archived, reference, native, factories))
                    direct._check_spectral_output(case, link["path"], archived, output)
                    check = comparison(paired, output, declaration)
                    rows[link["path"]] = {"archiveSha256": archived["sha256"], "output": output,
                                          "milliseconds": elapsed, "comparison": check}
                    summary[check["status"]] += 1
                except (KeyError, OSError, subprocess.SubprocessError, TypeError, ValueError) as error:
                    refused.append({"scope": f"{method}/{case['id']}", "archive": link["path"], "reason": str(error)})
            if rows:
                folder = out / method / case["id"]
                folder.mkdir(parents=True)
                write_json(folder / FILENAME, {"schema": SCHEMA, "identity": identity, "libraries": rows})
    write_json(out / "summary.json", {"checks": summary, "refused": refused})
    print(json.dumps({"checks": summary, "refused": len(refused)}))
    return int(bool(refused) or not summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--rscript", type=Path, help="Run the pinned standalone R spectral comparisons")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
