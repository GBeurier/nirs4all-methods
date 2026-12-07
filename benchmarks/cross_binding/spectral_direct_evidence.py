# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure standalone spectral transforms on the inputs of a qualified SDK comparison."""

import argparse
import hashlib
import json
import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import spectral_comparison
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.reference_identity_proof import read_sealed

FIELD = "spectralDirectReceipt"
SCHEMA = "nirs4all-methods.spectral-direct.v1"
REFERENCES = {
    "preprocessing.scaling.baseline": ("sklearn.preprocessing.StandardScaler", "scikit-learn", "scikit_learn"),
    "preprocessing.scaling.row_l2_normalize": ("sklearn.preprocessing.Normalizer", "scikit-learn", "scikit_learn"),
    "preprocessing.scatter.localized_msc": ("scipy.linalg.lstsq (windowed MSC)", "scipy", "scipy"),
    "preprocessing.scatter.piecewise_msc": ("scipy.linalg.lstsq (windowed MSC)", "scipy", "scipy"),
}


def operands(root, method, case, revision):
    """Check the archived comparison operands, methods build and actual estimator inputs."""
    paths = [(root / rel).resolve() for rel in (case["cppNative"]["archive"], case["reference"])]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError(f"{method}/{case['id']}: archive path leaves the evidence directory")
    cpp, reference = (read_sealed(path) for path in paths)
    runtime = cpp["run"]["runtime"]
    expected = reference["run"]["runtime"]
    operator, package, key = REFERENCES[method]
    step = reference["recipe"]["pipeline"][0]
    fit, query = (cpp["dataset"][part]["x"] for part in ("fit", "evaluate"))
    fit_call, query_call, combined_call = ({"call": call, "shape": [len(rows), len(rows[0])],
                                           "raw_f64le_sha256": hashlib.sha256(np.asarray(rows, dtype="<f8").tobytes()).hexdigest()}
                                          for call, rows in (("fit", fit), ("transform", query),
                                                             ("transform", fit + query)))
    for archive, role in ((cpp, "methods"), (reference, "reference")):
        run = archive["run"]
        if (run["method"], run["scenario"], run["mode"], run["role"]) != (method, case["id"], "in-n4a", role):
            raise ValueError(f"{method}/{case['id']}: archive run identity differs")
    if (runtime["library_revision"] != revision or runtime["build_profile"] != "dev-release"
            or runtime["estimator_calls"] not in ([fit_call, query_call], [fit_call, combined_call])
            or step["operator"] != operator
            or reference["recipe"]["compute_dtype"] != "float64"
            or cpp["dataset_sha256"] != reference["dataset_sha256"]):
        raise ValueError(f"{method}/{case['id']}: different build, estimator inputs or reference operation")
    identity = {"nativeArchiveSha256": cpp["sha256"], "referenceArchiveSha256": reference["sha256"],
                "datasetSha256": cpp["dataset_sha256"], "revision": revision,
                "librarySha256": runtime["native_library_sha256"], "probeSha256": runtime["native_probe_sha256"],
                "python": expected["python"], "versions": {package: expected[key], "numpy": expected["numpy"]}}
    return cpp, reference, identity


def check(case, cpp, reference, identity, receipt):
    if (receipt["schema"], receipt["identity"]) != (SCHEMA, identity):
        raise ValueError(f"{case['id']}: standalone receipt names another experiment")
    observed = {side: {"outputs": [receipt[side]]} for side in ("cpp", "reference")}
    for side, run in (("cpp", cpp), ("reference", reference)):
        [archived] = run["result"]["outputs"]
        fresh = receipt[side]
        keys = ("name", "sample_ids", "axis", "axis_unit", "shape")
        if (fresh["dtype"] != "float64" or any(fresh[key] != archived[key] for key in keys)
                or not np.array_equal(np.asarray(fresh["values"], dtype=archived["dtype"]), archived["values"])):
            raise ValueError(f"{case['id']}: standalone {side} differs at the archived SDK storage precision")
    comparison = spectral_comparison(observed, "cpp", "reference", "direct_vs_live_reference",
                                     {"atol": case["tolerance"], "rtol": case.get("relativeTolerance", 0.0)})
    if comparison["status"] != "pass" or comparison != receipt["comparison"]:
        raise ValueError(f"{case['id']}: numerical comparison does not reproduce")
    return comparison


def measure(root, method, case, build, revision):
    from threadpoolctl import threadpool_limits

    from benchmarks.cross_binding.run_transform_qualification import transform_estimator
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    cpp, reference, identity = operands(root, method, case, revision)
    metadata = build["metadata"]
    if (identity["python"] != platform.python_version()
            or any(version(package) != pin for package, pin in identity["versions"].items())
            or (identity["librarySha256"], identity["probeSha256"]) != (
                metadata["library_sha256"], metadata["native_probe_sha256"])):
        raise ValueError(f"{method}/{case['id']}: standalone runtime identity differs from the archives")
    x, query = (np.asarray(cpp["dataset"][part]["x"], dtype=np.float64) for part in ("fit", "evaluate"))
    step = reference["recipe"]["pipeline"][0]
    native_params = cpp["recipe"]["pipeline"][0]["params"]
    actual, cpp_ms = probe_transform(build["probe"], build["library_path"], revision, metadata["library_version"],
                                    method, native_params, x, query, None, None, False, env=build["env"], threads=1)
    with threadpool_limits(limits=1):
        start = perf_counter()
        expected = transform_estimator(step["operator"], step["params"]).fit(x).transform(query)
        reference_ms = (perf_counter() - start) * 1000
    outputs = {side: {**run["result"]["outputs"][0], "dtype": "float64", "values": values.tolist(),
                      "axis_provenance": "Held-out axis in the archived dataset"}
               for side, run, values in (("cpp", cpp, actual), ("reference", reference, expected))}
    comparison = spectral_comparison({side: {"outputs": [item]} for side, item in outputs.items()}, "cpp", "reference",
                                     "direct_vs_live_reference", {"atol": case["tolerance"],
                                                                  "rtol": case.get("relativeTolerance", 0.0)})
    receipt = {"schema": SCHEMA, "identity": identity, **outputs, "comparison": comparison,
               "timing": {"cpp": cpp_ms, "reference": reference_ms, "host": {**execution_host(), "threads_per_cell": 1}}}
    check(case, cpp, reference, identity, receipt)
    return receipt


def campaign(args):
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build

    base = args.preview.resolve(strict=True)
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(base):
        raise ValueError("The output must be a new directory outside the measured preview")
    index = json.loads((base / "index.json").read_bytes())
    build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "preview"
        copy_file = os.link if base.stat().st_dev == Path(temp).stat().st_dev else shutil.copy2
        selected = {}
        for method in REFERENCES:
            selected[method] = entry = index[method]
            shutil.copytree(base / method, stage / method, copy_function=copy_file)
            cases = [case for case in entry["cases"] if not case.get("exploratory") and case.get("cppNative")]
            if not cases:
                raise ValueError(f"{method}: no qualified transform inputs")
            for case in cases:
                receipt = measure(base, method, case, build, args.revision)
                relative = Path(method) / case["id"] / "spectral-direct.json"
                if (stage / relative).exists():
                    raise FileExistsError(stage / relative)
                write_json(stage / relative, receipt)
                case[FIELD] = relative.as_posix()
                print(f"{method}/{case['id']}: pass", flush=True)
        write_json(stage / "index.json", selected)
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    campaign(parser.parse_args())
