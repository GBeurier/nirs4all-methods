# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Use the standalone C++ probe as the reference node of a spectral SDK pipeline."""

import argparse
import copy
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_REFERENCE_BASIS,
    CPP_REFERENCE_OPERATOR,
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_transform_qualification import (
    Float64Transformer,
    runtime_versions,
    sdk_run_runtime,
    sdk_transform,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform


class CppProbeTransformer(TransformerMixin, BaseEstimator):
    """Forward calibration and transform matrices to the standalone C ABI probe."""

    def __init__(self, method, params, library, probe, revision, version):
        self.method = method
        self.params = params
        self.library = library
        self.probe = probe
        self.revision = revision
        self.version = version

    def fit(self, X, y=None):
        self.calibration_ = np.asarray(X, dtype=np.float64).copy()
        return self

    def transform(self, X):
        values, _ = probe_transform(
            Path(self.probe), Path(self.library), self.revision, self.version, self.method,
            self.params, self.calibration_, X, None, None, False, threads=1,
        )
        return values


def _fingerprint(matrix):
    values = np.ascontiguousarray(matrix, dtype="<f8")
    return {"shape": list(values.shape), "raw_f64le_sha256": hashlib.sha256(values.tobytes()).hexdigest()}


def _run(method, archive, inputs, build, sdk_runtime):
    recipe = copy.deepcopy(archive["recipe"])
    tested, _ = recipe["pipeline"]
    tested["operator"] = CPP_REFERENCE_OPERATOR
    tested["method"] = method
    metadata = build["metadata"]
    tested["library_version"] = metadata["library_version"]
    recorded_calls = []
    Float64Transformer.input_digests = recorded_calls
    try:
        output, route, elapsed = sdk_transform(
            archive["run"]["scenario"], inputs, recipe,
            estimator_factory=lambda _, params: CppProbeTransformer(
                method, params, str(build["library_path"]), str(build["probe"]),
                metadata["library_revision"], metadata["library_version"],
            ),
        )
    finally:
        Float64Transformer.input_digests = None
    fit = _fingerprint(inputs["fit"]["x"])
    if [item for item in recorded_calls if item["call"] == "fit"] != [{"call": "fit", **fit}]:
        raise ValueError(f"{method}/{archive['run']['scenario']}: SDK passed unexpected calibration rows")
    evaluation = _fingerprint(inputs["evaluate"]["x"])
    combined = _fingerprint(inputs["fit"]["x"] + inputs["evaluate"]["x"])
    if not any(item in recorded_calls for item in ({"call": "transform", **evaluation}, {"call": "transform", **combined})):
        raise ValueError(f"{method}/{archive['run']['scenario']}: SDK never transformed the declared held-out inputs")
    return {
        "id": "cpp-sdk-reference", "mode": "in-n4a", "role": "reference",
        "recipe": recipe, "outputs": [output],
        "runtime": {**sdk_run_runtime(sdk_runtime, route, elapsed), **metadata,
                    "evidence_basis": CPP_REFERENCE_BASIS, "implementation_language": "C++",
                    "build_profile": "dev-release", "native_library_sha256": metadata["library_sha256"],
                    "source_archive_sha256": archive["sha256"], "dataset_sha256": archive["datasetSha256"],
                    "estimator_calls": recorded_calls},
    }


def _eligible(case, scenario, archive, revision):
    pipeline = archive["recipe"].get("pipeline", [])
    return (len(pipeline) == 2 and pipeline[0].get("id") == "transform"
            and pipeline[0].get("operator", "").startswith("n4m.roles.")
            and pipeline[1].get("operator") == "qualification_capture_spectra"
            and archive["recipe"].get("compute_dtype") == "float64"
            and "y" not in archive["dataset"]["fit"]
            and archive["run"]["runtime"].get("library_revision") == revision
            and archive["run"]["mode"] == "in-n4a"
            and archive["run"]["role"] in {"binding", "methods"}
            and not case.get("exploratory") and not scenario["libraries"]
            and len(archive["result"]["outputs"]) == 1)


def campaign(args):
    source = args.preview.resolve()
    index = json.loads((source / "index.json").read_bytes())
    catalog = json.loads(args.composition.read_bytes())["methods"]
    methods = {row["id"] for row in catalog if (row.get("canonicalReference") or {}).get("kind") == "native"}
    if args.method:
        methods &= set(args.method)
    build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
    _, sdk_runtime = runtime_versions(build["library_path"])
    counts = Counter()
    methods_run = set()
    with TemporaryDirectory(dir=args.out.parent) as work_dir:
        work = Path(work_dir)
        stage = work / "preview"
        copy_file = os.link if source.stat().st_dev == work.stat().st_dev else shutil.copy2
        shutil.copytree(source, stage, copy_function=copy_file)
        for method in sorted(methods & index.keys()):
            entry = index[method]
            measurements, published = [], []
            by_id = {scenario["id"]: scenario for scenario in entry["scenarios"]}
            candidates = [case for case in entry["cases"] if case.get("kind") == "spectra"
                          and case["language"] == "Python" and not case.get("partition") and not case.get("cppReference")]
            archives = read_archives([source / case["native"] for case in candidates], args.core_sdk, args.node)
            for case, archive in zip(candidates, archives, strict=True):
                if not _eligible(case, by_id[case["id"]], archive, args.revision):
                    counts["outside_supported_profile"] += 1
                    continue
                with ZipFile(source / case["native"]) as bundle:
                    inputs = json.loads(bundle.read("dataset.json"))
                reference = _run(method, archive, inputs, build, sdk_runtime)
                outputs = {"binding": archive["result"], "reference": reference}
                comparison = edge(outputs, "binding", "reference", "pipeline_vs_native_cpp",
                                  {"atol": 0.0, "rtol": 0.0})
                methods_run.add(method)
                counts[comparison["status"]] += 1
                identifier = archive["run"]["scenario"]
                measurements.append({"id": identifier, "inputs": inputs, "runs": [reference]})
                published.append((case, identifier, comparison))
            if not measurements:
                continue
            package = work / method
            collect({"method_id": method, "cases": measurements}, "transform", package, args.core_sdk, args.node)
            fresh_paths = [package / identifier / "cpp-sdk-reference.n4a" for _, identifier, _ in published]
            fresh = read_archives(fresh_paths, args.core_sdk, args.node)
            for (case, identifier, comparison), path, record in zip(published, fresh_paths, fresh, strict=True):
                runtime = record["run"]["runtime"]
                if record["datasetSha256"] != runtime["dataset_sha256"]:
                    raise ValueError(f"{method}/{identifier}: the sealed C++ reference holds a different dataset")
                relative = Path(method) / identifier / path.name
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
                case["cppReference"] = {"archive": relative.as_posix(), "comparison": comparison,
                                        "sourceArchiveSha256": runtime["source_archive_sha256"]}
        temporary_index = stage / "index.tmp"
        write_json(temporary_index, index)
        temporary_index.replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"methods": sorted(methods_run), "checks": dict(counts)}, indent=2))
    return int(not methods_run or bool(counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "composition", "out", "build-root", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the matched preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
