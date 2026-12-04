# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived portable diagnostic SDK recipes on the CPU builds."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.cross_binding.diagnostic_build_evidence import BUILDS, HOST, compare
from benchmarks.cross_binding.pipeline_qualification import collect, path_key, read_archives, write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_matched_transform_routes import PORTABLE, PRESETS


def worker(plan, result):
    from threadpoolctl import threadpool_limits

    from benchmarks.cross_binding.run_diagnostic_qualification import runtime, sdk_run

    identity = runtime()
    outputs = []
    with threadpool_limits(limits=1):
        for design in json.loads(plan.read_bytes()):
            try:
                output, route, _ = sdk_run(design["inputs"], design["recipe"])
                outputs.append({"output": output, "route": route})
            except (ArithmeticError, KeyError, RuntimeError, TypeError, ValueError) as error:
                outputs.append({"error": str(error)})
    write_json(result, {"runtime": identity, "results": outputs})


def select(root, index, core, node, digest):
    selected = [(method, case, root / case["native"]) for method, entry in sorted(index.items())
                for case in entry["cases"] if case.get("kind") == "diagnostics" and not case.get("exploratory")
                and not case.get("diagnosticBuilds")]
    records = read_archives([path for _, _, path in selected], core, node)
    batch = []
    for (method, case, path), record in zip(selected, records, strict=True):
        source = record["run"]["runtime"]
        if source.get("methods_library_sha256") != digest or source.get("python") != platform.python_version():
            continue
        with ZipFile(path) as archive:
            data = archive.read("dataset.json")
        if hashlib.sha256(data).hexdigest() != record["datasetSha256"]:
            raise ValueError(f"{path}: dataset bytes differ from the verified archive")
        record["dataset"] = json.loads(data)
        batch.append((method, case, record))
    return batch


def campaign(args):
    root = args.preview.resolve()
    index = json.loads((root / "index.json").read_bytes())
    builds = {preset: identify_build(args.build_root, key, preset, args.revision)
              for key, preset in PRESETS.items()}
    batch = select(root, index, args.core_sdk, args.node, builds[PORTABLE]["metadata"]["library_sha256"])
    if not batch:
        raise ValueError("No matching portable diagnostic recipes for this SDK and Python interpreter")
    measurements, errors, counts = defaultdict(list), [], Counter()
    with TemporaryDirectory(prefix="diagnostic-builds-", dir=args.out.parent) as temp:
        directory = Path(temp)
        plan = directory / "recipes.json"
        write_json(plan, [{"inputs": record["dataset"], "recipe": record["recipe"]} for _, _, record in batch])
        runs = {}
        for preset, build in builds.items():
            path = directory / f"{preset}.json"
            subprocess.run(
                [sys.executable, "-m", __spec__.name, "--worker", str(plan), str(path)],
                env={**build["env"], "N4M_LIB_PATH": str(build["library_path"])}, check=True, timeout=3600,
            )
            runs[preset] = json.loads(path.read_bytes())
            runtime = runs[preset]["runtime"]
            if (runtime["methods_library_sha256"] != build["metadata"]["library_sha256"]
                    or runtime["methods_revision"] != args.revision
                    or len(runs[preset]["results"]) != len(batch)):
                raise ValueError(f"{preset}: wrong library or incomplete execution batch")
        for position, (method, case, record) in enumerate(batch):
            source = record["run"]["runtime"]
            (archived,) = record["result"]["outputs"]
            portable = runs[PORTABLE]["results"][position]
            if portable.get("output") != archived or portable.get("route") != source.get("route"):
                errors.append({"method": method, "case": case["id"], "build": PORTABLE,
                               "reason": portable.get("error", "Fresh portable run differs from the archive")})
                continue
            measured = []
            for preset in BUILDS:
                observed = runs[preset]["results"][position]
                runtime = runs[preset]["runtime"]
                if any(runtime.get(key) != source.get(key) for key in HOST):
                    raise ValueError(f"{preset}: worker differs from the archived SDK")
                try:
                    if "error" in observed or observed["route"] != source["route"]:
                        raise ValueError(observed.get("error", "Different diagnostic SDK execution route"))
                    comparison = compare(observed["output"], archived)
                except ValueError as error:
                    errors.append({"method": method, "case": case["id"], "build": preset, "reason": str(error)})
                    continue
                counts[comparison["status"]] += 1
                measured.append(({"id": f"python-diagnostic-{preset}", "role": "variant", "mode": "in-n4a",
                                  "recipe": record["recipe"], "outputs": [observed["output"]],
                                  "runtime": {**runtime, "route": observed["route"], "build_profile": preset,
                                              "source_archive_sha256": record["sha256"]}}, comparison))
            if measured:
                measurements[method].append((case, record, measured))
        stage = directory / "preview"
        shutil.copytree(root, stage, copy_function=os.link if root.stat().st_dev == directory.stat().st_dev else shutil.copy2)
        for method, entries in measurements.items():
            sealed = directory / method
            collect({"method_id": method, "cases": [
                {"id": case["id"], "inputs": record["dataset"], "runs": [run for run, _ in measured]}
                for case, record, measured in entries
            ]}, "diagnostic", sealed, args.core_sdk, args.node)
            for case, record, measured in entries:
                receipts = []
                for run, comparison in measured:
                    name = f"{run['id']}.n4a"
                    relative = Path(path_key(method)) / path_key(case["id"]) / "diagnostic-builds" / name
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(sealed / case["id"] / name, target)
                    receipts.append({"archive": relative.as_posix(), "sourceArchiveSha256": record["sha256"],
                                     "comparison": comparison})
                case["diagnosticBuilds"] = receipts
        # Replacing the index keeps the source tree unchanged when archives are hard-linked.
        write_json(stage / "index.tmp", index)
        (stage / "index.tmp").replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"cases": len(batch), "comparisons": dict(counts), "errors": errors}, indent=2))
    return int(bool(errors or counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    for key in ("preview", "build-root", "out", "core-sdk"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
        return 0
    if not all((args.preview, args.build_root, args.out, args.core_sdk, args.revision)):
        parser.error("Provide preview, build root, output, Core SDK and revision")
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
