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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_matched_transform_routes import PORTABLE, PRESETS
from benchmarks.cross_binding.sdk_cpu_build_evidence import (
    BUILDS,
    HOST,
    RECEIPT_KEYS,
    SWEEP,
    TESTED_NODES,
    compare_build_outputs,
    cuda_capable,
    execution_route,
    library_identity,
    typed_row,
)


def worker(kind, plan, result):
    from threadpoolctl import threadpool_limits

    if kind == "diagnostics":
        from benchmarks.cross_binding.run_diagnostic_qualification import (
            runtime,
            sdk_run,
        )

        identity = runtime()
    else:
        from n4m._ffi import library_path

        from benchmarks.cross_binding.run_transform_qualification import (
            runtime_versions,
        )

        native, sdk = runtime_versions(Path(library_path()).resolve())
        identity = {**native, **sdk}
        if kind == "classification":
            from benchmarks.cross_binding.run_classification_qualification import (
                sdk_classify as sdk_run,
            )
        elif kind == "folds":
            from benchmarks.cross_binding.run_splitter_qualification import (
                sdk_split as sdk_run,
            )
        elif kind == "selection":
            from benchmarks.cross_binding.run_selector_qualification import (
                sdk_select as sdk_run,
            )
        else:
            from benchmarks.cross_binding.run_filter_qualification import (
                sdk_filter as sdk_run,
            )
    outputs = []
    with threadpool_limits(limits=1):
        for design in json.loads(plan.read_bytes()):
            try:
                inputs, recipe = design["inputs"], design["recipe"]
                if kind == "diagnostics":
                    output, route, _ = sdk_run(inputs, recipe)
                elif kind == "classification":
                    output, route, _ = sdk_run(design["id"], inputs, recipe, tuple(design["fields"]))
                else:
                    output, route, _ = sdk_run(design["id"], inputs, recipe)
                outputs.append({"outputs": output if kind in {"classification", "folds"} else [output], "route": route})
            except (ArithmeticError, KeyError, RuntimeError, TypeError, ValueError) as error:
                outputs.append({"error": str(error)})
    write_json(result, {"runtime": identity, "results": outputs})


def sweep_portable(root, case, primary, core, node, digest):
    """Recover the verified portable operand of a CUDA sweep and its remaining CPU builds."""
    if not cuda_capable(primary["run"]["runtime"]):
        return None
    receipts = case.get(RECEIPT_KEYS["diagnostics"], [])
    if not receipts:
        return None
    paths = [(root / receipt["archive"]).resolve() for receipt in receipts]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError(f"{case['id']}: a diagnostic build archive is outside the preview")
    portable, measured = None, set()
    for receipt, archive in zip(receipts, read_archives(paths, core, node), strict=True):
        runtime = archive["run"]["runtime"]
        build = runtime.get("build_profile")
        claim = typed_row(build, receipt["archive"], archive, primary, case)
        comparison = {key: value for key, value in claim["comparison"].items() if key != "kind"}
        if (build in measured or claim["sourceArchiveSha256"] != receipt["sourceArchiveSha256"]
                or comparison != receipt["comparison"]):
            raise ValueError(f"{case['id']}: a recorded diagnostic build check does not replay")
        measured.add(build)
        if build == PORTABLE and comparison["status"] == "pass" and library_identity(runtime)[1] == digest:
            portable = archive
    missing = tuple(build for build in BUILDS if build not in measured)
    return (portable, missing) if portable is not None and missing else None


def select(root, index, kind, core, node, digest, host):
    selected = [(method, case, root / case["native"]) for method, entry in sorted(index.items())
                for case in entry["cases"] if case.get("kind") == kind and not case.get("exploratory")
                and (not case.get(RECEIPT_KEYS[kind]) or (kind == "diagnostics" and method == SWEEP))]
    records = read_archives([path for _, _, path in selected], core, node)
    batch = []
    for (method, case, path), record in zip(selected, records, strict=True):
        source = record["run"]["runtime"]
        if (record["recipe"]["language"].casefold() != host
                or (host == "python" and source.get("python") != platform.python_version())):
            continue
        if library_identity(source)[1] == digest and not case.get(RECEIPT_KEYS[kind]):
            portable, needed = record, tuple(BUILDS)
        elif kind == "diagnostics" and method == SWEEP:
            extension = sweep_portable(root, case, record, core, node, digest)
            if extension is None:
                continue
            portable, needed = extension
        else:
            continue
        with ZipFile(path) as archive:
            data = archive.read("dataset.json")
        if hashlib.sha256(data).hexdigest() != record["datasetSha256"]:
            raise ValueError(f"{path}: dataset bytes differ from the verified archive")
        record["dataset"] = json.loads(data)
        batch.append((method, case, record, portable, needed))
    return batch


def run_r_build(args, build, batch):
    """Replay the recorded R selection recipe with the same SDK and a different library build."""
    from benchmarks.cross_binding.run_selection_pipeline_qualification import (
        r_environment,
        run_r,
    )

    source = batch[0][2]["run"]["runtime"]
    metadata = build["metadata"]
    env = r_environment(build["library_path"], args.r_sdk_source, source["sdk_revision"])
    if env["N4M_QUALIFICATION_R_SDK_HASH"] != source["sdk_source_sha256"]:
        raise ValueError("The supplied R SDK source differs from the archived selection SDK")
    for key in ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = build["env"][key]
    driver = SimpleNamespace(rscript=args.rscript, native_sha256=metadata["library_sha256"],
                             r_sdk_version=source["sdk_version"], r_sdk_revision=source["sdk_revision"],
                             sdk_hash=source["sdk_source_sha256"])

    def run(item):
        method, case, record, _, _ = item
        recipe = record["recipe"]
        (observed,) = run_r(driver, env, record["dataset"],
                           [{"id": "r-build-selection", "role": "methods", "recipe": recipe}], method, case["id"])
        return {"runtime": observed["runtime"], "outputs": observed["outputs"], "route": None}

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        results = list(executor.map(run, batch))
    runtime = results[0]["runtime"]
    if any(row.pop("runtime") != runtime for row in results):
        raise ValueError("R selection runs reported different environments")
    runtime.update(
        library_revision=metadata["library_revision"],
        qualification_git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        qualification_source_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], text=True)),
    )
    return {"runtime": runtime, "results": results}


def campaign(args):
    root = args.preview.resolve()
    kind = args.kind
    index = json.loads((root / "index.json").read_bytes())
    builds = {preset: identify_build(args.build_root, key, preset, args.revision)
              for key, preset in PRESETS.items()}
    host = args.host
    batch = select(root, index, kind, args.core_sdk, args.node, builds[PORTABLE]["metadata"]["library_sha256"], host)
    if not batch:
        raise ValueError(f"No matching portable {kind} recipes for this library and {host} environment")
    measurements, errors, counts = defaultdict(list), [], Counter()
    with TemporaryDirectory(prefix="sdk-cpu-builds-", dir=args.out.parent) as temp:
        directory = Path(temp)
        plan = directory / "recipes.json"
        recipes = []
        for _, case, record, _, _ in batch:
            recipe = {"id": case["id"], "inputs": record["dataset"], "recipe": record["recipe"]}
            if kind == "classification":
                recipe["fields"] = [row["name"] for row in record["result"]["outputs"] if row["name"] != "prediction_labels"]
            recipes.append(recipe)
        write_json(plan, recipes)
        runs = {}
        for preset, build in builds.items():
            if host == "r":
                runs[preset] = run_r_build(args, build, batch)
            else:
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
        for position, (method, case, record, baseline, needed) in enumerate(batch):
            source = record["run"]["runtime"]
            archived = record["result"]["outputs"]
            route = execution_route(source)
            portable = runs[PORTABLE]["results"][position]
            if portable.get("outputs") != baseline["result"]["outputs"] or portable.get("route") != route:
                errors.append({"method": method, "case": case["id"], "build": PORTABLE,
                               "reason": portable.get("error", "Fresh portable run differs from the archive")})
                continue
            measured = []
            for preset in needed:
                observed = runs[preset]["results"][position]
                runtime = runs[preset]["runtime"]
                differences = [f"{key}={runtime.get(key)!r} (archived {source.get(key)!r})"
                               for key in HOST if runtime.get(key) != source.get(key)]
                if differences:
                    raise ValueError(f"{method}/{case['id']}/{preset}: SDK runtime mismatch: {', '.join(differences)}")
                try:
                    if "error" in observed or observed["route"] != route:
                        raise ValueError(observed.get("error", "Different SDK execution route"))
                    devices = (False, True) if baseline is not record else None
                    comparison = compare_build_outputs(kind, observed["outputs"], archived, devices)
                except ValueError as error:
                    errors.append({"method": method, "case": case["id"], "build": preset, "reason": str(error)})
                    continue
                counts[comparison["status"]] += 1
                measured.append(({"id": f"{host}-{kind}-{preset}", "role": "variant", "mode": "in-n4a",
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
            ]}, TESTED_NODES[kind], sealed, args.core_sdk, args.node, language_nodes={"R": "model"} if host == "r" else None)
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
                case.setdefault(RECEIPT_KEYS[kind], []).extend(receipts)
        # Replacing the index keeps the source tree unchanged when archives are hard-linked.
        write_json(stage / "index.tmp", index)
        (stage / "index.tmp").replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"cases": len(batch), "comparisons": dict(counts), "errors": errors}, indent=2))
    return int(bool(errors or counts["fail"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=RECEIPT_KEYS, default="diagnostics")
    parser.add_argument("--host", choices=("python", "r"), default="python")
    parser.add_argument("--r-sdk-source", type=Path)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--jobs", type=int, default=4, help="Concurrency for R SDK replays")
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
    if args.host == "r" and (args.kind != "selection" or args.r_sdk_source is None):
        parser.error("R CPU replays require --kind selection and --r-sdk-source")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the preview")
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
