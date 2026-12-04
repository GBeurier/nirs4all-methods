# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay archived portable SDK recipes on the CPU builds."""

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

from benchmarks.cross_binding.pipeline_qualification import collect, path_key, read_archives, write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_matched_transform_routes import PORTABLE, PRESETS
from benchmarks.cross_binding.sdk_cpu_build_evidence import (
    BUILDS, HOST, RECEIPT_KEYS, TESTED_NODES, compare_build_outputs, execution_route, library_identity,
)


def worker(kind, plan, result):
    from threadpoolctl import threadpool_limits

    if kind == "diagnostics":
        from benchmarks.cross_binding.run_diagnostic_qualification import runtime, sdk_run

        identity = runtime()
    else:
        from n4m._ffi import library_path

        from benchmarks.cross_binding.run_transform_qualification import runtime_versions

        native, sdk = runtime_versions(Path(library_path()).resolve())
        identity = {**native, **sdk}
        if kind == "folds":
            from benchmarks.cross_binding.run_splitter_qualification import sdk_split as sdk_run
        else:
            from benchmarks.cross_binding.run_filter_qualification import sdk_filter as sdk_run
    outputs = []
    with threadpool_limits(limits=1):
        for design in json.loads(plan.read_bytes()):
            try:
                inputs, recipe = design["inputs"], design["recipe"]
                if kind == "diagnostics":
                    output, route, _ = sdk_run(inputs, recipe)
                else:
                    output, route, _ = sdk_run(design["id"], inputs, recipe)
                outputs.append({"outputs": output if kind == "folds" else [output], "route": route})
            except (ArithmeticError, KeyError, RuntimeError, TypeError, ValueError) as error:
                outputs.append({"error": str(error)})
    write_json(result, {"runtime": identity, "results": outputs})


def select(root, index, kind, core, node, digest):
    selected = [(method, case, root / case["native"]) for method, entry in sorted(index.items())
                for case in entry["cases"] if case.get("kind") == kind and not case.get("exploratory")
                and not case.get(RECEIPT_KEYS[kind])]
    records = read_archives([path for _, _, path in selected], core, node)
    batch = []
    for (method, case, path), record in zip(selected, records, strict=True):
        source = record["run"]["runtime"]
        if library_identity(source)[1] != digest or source.get("python") != platform.python_version():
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
    kind = args.kind
    index = json.loads((root / "index.json").read_bytes())
    builds = {preset: identify_build(args.build_root, key, preset, args.revision)
              for key, preset in PRESETS.items()}
    batch = select(root, index, kind, args.core_sdk, args.node, builds[PORTABLE]["metadata"]["library_sha256"])
    if not batch:
        raise ValueError(f"No matching portable {kind} recipes for this library and Python interpreter")
    measurements, errors, counts = defaultdict(list), [], Counter()
    with TemporaryDirectory(prefix="sdk-cpu-builds-", dir=args.out.parent) as temp:
        directory = Path(temp)
        plan = directory / "recipes.json"
        write_json(plan, [{"id": case["id"], "inputs": record["dataset"], "recipe": record["recipe"]}
                          for _, case, record in batch])
        runs = {}
        for preset, build in builds.items():
            path = directory / f"{preset}.json"
            subprocess.run(
                [sys.executable, "-m", __spec__.name, "--kind", kind, "--worker", str(plan), str(path)],
                env={**build["env"], "N4M_LIB_PATH": str(build["library_path"])}, check=True, timeout=3600,
            )
            runs[preset] = json.loads(path.read_bytes())
            runtime = runs[preset]["runtime"]
            if (library_identity(runtime) != (args.revision, build["metadata"]["library_sha256"])
                    or len(runs[preset]["results"]) != len(batch)):
                raise ValueError(f"{preset}: wrong library or incomplete execution batch")
        for position, (method, case, record) in enumerate(batch):
            source = record["run"]["runtime"]
            archived = record["result"]["outputs"]
            route = execution_route(source)
            portable = runs[PORTABLE]["results"][position]
            if portable.get("outputs") != archived or portable.get("route") != route:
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
                    if "error" in observed or observed["route"] != route:
                        raise ValueError(observed.get("error", "Different SDK execution route"))
                    comparison = compare_build_outputs(kind, observed["outputs"], archived)
                except ValueError as error:
                    errors.append({"method": method, "case": case["id"], "build": preset, "reason": str(error)})
                    continue
                counts[comparison["status"]] += 1
                measured.append(({"id": f"python-{kind}-{preset}", "role": "variant", "mode": "in-n4a",
                                  "recipe": record["recipe"], "outputs": observed["outputs"],
                                  "runtime": {**runtime, "route": route, "build_profile": preset,
                                              "build_capabilities": builds[preset]["metadata"]["build_capabilities"],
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
            ]}, TESTED_NODES[kind], sealed, args.core_sdk, args.node)
            for case, record, measured in entries:
                receipts = []
                for run, comparison in measured:
                    name = f"{run['id']}.n4a"
                    relative = Path(path_key(method)) / path_key(case["id"]) / "cpu-builds" / name
                    target = stage / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(sealed / case["id"] / name, target)
                    receipts.append({"archive": relative.as_posix(), "sourceArchiveSha256": record["sha256"],
                                     "comparison": comparison})
                case[RECEIPT_KEYS[kind]] = receipts
        # Replacing the index keeps the source tree unchanged when archives are hard-linked.
        write_json(stage / "index.tmp", index)
        (stage / "index.tmp").replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"cases": len(batch), "comparisons": dict(counts), "errors": errors}, indent=2))
    return int(bool(errors or counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=RECEIPT_KEYS, default="diagnostics")
    parser.add_argument("--worker", nargs=2, type=Path, help=argparse.SUPPRESS)
    for key in ("preview", "build-root", "out", "core-sdk"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.worker:
        worker(args.kind, *args.worker)
        return 0
    if not all((args.preview, args.build_root, args.out, args.core_sdk, args.revision)):
        parser.error("Provide preview, build root, output, Core SDK and revision")
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
