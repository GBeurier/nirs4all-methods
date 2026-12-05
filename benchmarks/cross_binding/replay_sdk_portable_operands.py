# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay accelerated-primary SDK diagnostic recipes on the portable build.

A scope whose primary archive ran on a CUDA build has no portable baseline. This tool replays each such archived
recipe and input with the archived SDK on the portable library, seals the run as a results-only ``variant`` archive
and records its typed comparison with the primary run as a ``diagnosticBuilds`` receipt. ``apply_sdk_cpu_builds``
turns the receipt into the scope's portable ``buildConformance`` record. The primary archive is never rewritten.
"""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from benchmarks.cross_binding.pipeline_qualification import collect, path_key, read_archives, write_json
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_matched_transform_routes import PRESETS
from benchmarks.cross_binding.sdk_cpu_build_evidence import (
    HOST,
    PORTABLE,
    RECEIPT_KEYS,
    TESTED_NODES,
    compare_build_outputs,
    cuda_capable,
    execution_route,
    library_identity,
)

KIND = "diagnostics"


def select(root, index, core, node, digest, methods):
    """The unreplayed diagnostic cases whose primary archive ran on a CUDA library other than the portable one."""
    selected = [(method, case, root / case["native"]) for method, entry in sorted(index.items())
                if not methods or method in methods
                for case in entry["cases"] if case.get("kind") == KIND and not case.get("exploratory")
                and not case.get(RECEIPT_KEYS[KIND])]
    records = read_archives([path for _, _, path in selected], core, node)
    batch = []
    for (method, case, path), record in zip(selected, records, strict=True):
        source = record["run"]["runtime"]
        if (record["recipe"]["language"].casefold() != "python" or library_identity(source)[1] == digest
                or cuda_capable(source) is not True or source.get("python") != platform.python_version()):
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
    key = next(name for name, preset in PRESETS.items() if preset == PORTABLE)
    build = identify_build(args.build_root, key, PORTABLE, args.revision)
    digest = build["metadata"]["library_sha256"]
    batch = select(root, index, args.core_sdk, args.node, digest, set(args.method))
    if not batch:
        raise ValueError("No diagnostic scope has a primary archive on a CUDA library to replay on the portable build")
    counts, errors = Counter(), []
    with TemporaryDirectory(prefix="sdk-portable-operands-", dir=args.out.parent) as temp:
        directory = Path(temp)
        plan, result = directory / "recipes.json", directory / "portable.json"
        write_json(plan, [{"id": case["id"], "inputs": record["dataset"], "recipe": record["recipe"]}
                          for _, case, record in batch])
        subprocess.run(
            [sys.executable, "-m", "benchmarks.cross_binding.replay_sdk_cpu_builds", "--kind", KIND,
             "--worker", str(plan), str(result)],
            env={**build["env"], "N4M_LIB_PATH": str(build["library_path"])}, check=True, timeout=3600,
        )
        run = json.loads(result.read_bytes())
        runtime = run["runtime"]
        if library_identity(runtime) != (args.revision, digest) or len(run["results"]) != len(batch):
            raise ValueError("The worker loaded another library or did not complete the batch")
        measured = []
        for (method, case, record), observed in zip(batch, run["results"], strict=True):
            source = record["run"]["runtime"]
            if any(runtime.get(name) != source.get(name) for name in HOST):
                raise ValueError("The portable worker differs from the archived SDK")
            route = execution_route(source)
            try:
                if "error" in observed or observed["route"] != route:
                    raise ValueError(observed.get("error", "Different SDK execution route"))
                devices = (cuda_capable(runtime), cuda_capable(source))
                if devices != (False, True):
                    raise ValueError("The portable run and the primary run do not differ by a CUDA device")
                comparison = compare_build_outputs(KIND, observed["outputs"], record["result"]["outputs"], devices)
            except ValueError as error:
                errors.append({"method": method, "case": case["id"], "reason": str(error)})
                continue
            counts[comparison["status"]] += 1
            measured.append((method, case, record, comparison, {
                "id": f"python-{KIND}-{PORTABLE}", "role": "variant", "mode": "in-n4a", "recipe": record["recipe"],
                "outputs": observed["outputs"],
                "runtime": {**runtime, "route": route, "build_profile": PORTABLE,
                            "build_capabilities": build["metadata"]["build_capabilities"],
                            "source_archive_sha256": record["sha256"]},
            }))
        stage = directory / "preview"
        shutil.copytree(root, stage, copy_function=os.link if root.stat().st_dev == directory.stat().st_dev
                        else shutil.copy2)
        for method in sorted({method for method, *_ in measured}):
            entries = [item for item in measured if item[0] == method]
            sealed = directory / method
            collect({"method_id": method, "cases": [
                {"id": case["id"], "inputs": record["dataset"], "runs": [archive_run]}
                for _, case, record, _, archive_run in entries
            ]}, TESTED_NODES[KIND], sealed, args.core_sdk, args.node)
            for _, case, record, comparison, archive_run in entries:
                name = f"{archive_run['id']}.n4a"
                relative = Path(path_key(method)) / path_key(case["id"]) / "cpu-builds" / name
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(sealed / case["id"] / name, target)
                case[RECEIPT_KEYS[KIND]] = [{"archive": relative.as_posix(), "sourceArchiveSha256": record["sha256"],
                                             "comparison": comparison}]
        # Replacing the index keeps the source tree unchanged when archives are hard-linked.
        write_json(stage / "index.tmp", index)
        (stage / "index.tmp").replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"cases": len(batch), "comparisons": dict(counts), "errors": errors}, indent=2))
    return int(bool(errors or counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "out", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append", default=[], help="Replay only this method (repeatable)")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
