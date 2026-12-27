# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure standalone C++ and the live filter reference on sealed calibration rows."""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.retention import direct_evidence as evidence
from benchmarks.cross_binding.run_filter_qualification import (
    PROFILE,
    REFERENCES,
    CppSampleFilter,
    calibration_sha256,
    reference_mask,
)
from benchmarks.cross_binding.run_selector_qualification import read_sealed
from benchmarks.cross_binding.spectral_estimator_probe import transform_symbol


def measure(root, method, case, runner, metadata):
    reference_path = root / case["reference"]
    reference = read_sealed(reference_path)
    binding = read_sealed(root / case["native"])
    node, _ = reference["recipe"]["pipeline"]
    native_node, _ = binding["recipe"]["pipeline"]
    runtime = reference["run"]["runtime"]
    versions = runtime["reference_versions"]
    if (
        reference["recipe"]["profile"] != PROFILE
        or (node["method"], node["operator"], node["operand"])
        != (method, REFERENCES[method], "reference")
        or (native_node["method"], native_node["operand"]) != (method, "binding")
        or node["params"] != native_node["params"]
        or binding["dataset"] != reference["dataset"]
        or binding["run"]["runtime"]["native_library_sha256"]
        != metadata["library_sha256"]
        or versions != {name: version(name) for name in ("numpy", "scipy")}
        or runtime["python"] != python_version()
    ):
        raise ValueError(
            f"{method}/{case['id']}: reference packages, parameters, dataset or library differ"
        )
    fit = reference["dataset"]["fit"]
    x, y = (np.asarray(fit[key], dtype=np.float32) for key in ("x", "y"))
    params, ids = node["params"], fit["sample_ids"]
    live = evidence.observation(
        ids,
        reference_mask(
            method, x.astype(np.float64), y.astype(np.float64), params
        ).tolist(),
    )
    native = CppSampleFilter(
        method,
        params,
        runner,
        len(x),
        calibration_sha256(x),
        calibration_sha256(y) if method == "filters.y_outlier" else None,
    ).fit(x, y)
    cpp = evidence.observation(ids, native.get_mask(x, y).tolist())
    (sealed,) = reference["result"]["outputs"]
    masks = {evidence.SEALED: sealed, evidence.LIVE: live, evidence.CLI: cpp}
    link = evidence.comparison(evidence.LINK, evidence.SEALED, evidence.LIVE, masks)
    if sealed != live:
        raise ValueError(
            f"{method}/{case['id']}: the live reference did not recreate the archived mask"
        )
    with ZipFile(reference_path) as archive:
        dataset_sha = hashlib.sha256(archive.read("dataset.json")).hexdigest()
    shared = {
        "dataset_sha256": dataset_sha,
        "effective_input_sha256": evidence.input_digests(fit),
    }
    runs = [
        {
            "id": evidence.LIVE,
            "mode": "out-n4a",
            "role": "reference",
            "observation": live,
            "recipe": {"language": "Python", "pipeline": [node]},
            "runtime": {
                **shared,
                "python": runtime["python"],
                "reference_versions": versions,
            },
        },
        {
            "id": evidence.CLI,
            "mode": "out-n4a",
            "role": "direct",
            "observation": cpp,
            "recipe": {
                "language": "C++",
                "pipeline": [
                    {
                        **native_node,
                        "operator": transform_symbol(method, {}),
                        "operand": "direct",
                    }
                ],
            },
            "runtime": {**metadata, **shared},
        },
    ]
    return {
        "id": case["id"],
        "method": method,
        "runs": runs,
        "reference_archive": {
            "path": case["reference"],
            "sha256": reference["sha256"],
            "dataset_sha256": dataset_sha,
        },
        "comparisons": [
            link,
            evidence.comparison(evidence.DIRECT, evidence.CLI, evidence.LIVE, masks),
        ],
    }


def campaign(args):
    index = json.loads((args.preview / "index.json").read_bytes())
    build = identify_build(
        args.build_root, "native_c_abi", evidence.PORTABLE, args.revision
    )
    metadata = {
        **build["metadata"],
        "build_profile": evidence.PORTABLE,
        "native_probe_sha256": hashlib.sha256(build["probe"].read_bytes()).hexdigest(),
    }
    runner = {
        "executable": build["probe"],
        "library": build["library_path"],
        "revision": args.revision,
        "version": metadata["library_version"],
    }
    counts = Counter()
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "preview"
        link = (
            os.link
            if args.preview.stat().st_dev == stage.parent.stat().st_dev
            else shutil.copy2
        )
        shutil.copytree(args.preview, stage, copy_function=link)
        for method, entry in sorted(index.items()):
            for case in entry["cases"]:
                if case["kind"] != "retention" or "directControls" in case:
                    continue
                receipt = measure(args.preview, method, case, runner, metadata)
                direct = receipt["comparisons"][-1]
                relative = Path(method) / case["id"] / evidence.RECEIPT
                destination = stage / relative
                destination.parent.mkdir(exist_ok=True)
                write_json(destination, {"schema": evidence.SCHEMA, "cases": [receipt]})
                case["directControls"] = {
                    "receipt": relative.as_posix(),
                    "sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
                    "comparisons": [
                        {
                            key: direct[key]
                            for key in ("comparison_kind", "left", "right", "status")
                        }
                    ],
                }
                counts[direct["status"]] += 1
        if counts:
            (stage / "index.json").unlink()
            write_json(stage / "index.json", index)
            stage.rename(args.out)
    print(json.dumps({"comparisons": counts}, indent=2))
    return int(not counts or bool(counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("preview", "build-root", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    args = parser.parse_args()
    args.preview, args.out = args.preview.resolve(), args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
