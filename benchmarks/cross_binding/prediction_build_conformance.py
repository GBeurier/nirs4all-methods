# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Record the CPU builds' conformance directly on archived Python SDK prediction primaries.

A prediction primary is the sealed ``python-binding`` (or matched ``python-dev-release``) archive
of a scope. Its paired reference may be a third-party callable, a C++ control or an analytical
witness, so the build records do not depend on it: ``replay`` refits only the primary's archived
recipe on the portable build and on every accelerated CPU build, one SDK process per scope and
build, and the accelerated runs are repeated under the SDK backend auditor
(``sdk_backend_audit.c``). The portable refit must return exactly the archived held-out
predictions and metrics (and, when the primary recorded them, the same effective estimator
inputs). Each run is sealed in its own ``.n4a`` archive with the ``archive-replay-v1`` profile of
``build_conformance``, which pins the Methods revision, the SDK commit and the interpreter and
names the primary by SHA-256.

``attach`` verifies the sealed archives against the primaries and projects a copy of a staged
preview with `spectral_build_conformance.project`: no new case ID is created, so a scope keeps
its identity and every earlier receipt. A build gets a ``buildConformance`` record, and a variant
row only when the auditor observed its backend or its comparison failed.

The SDK commit is part of the identity, so a batch whose primaries were sealed by two SDK commits
needs each commit's checkout: ``--sdk-root COMMIT=PATH`` puts it first on ``PYTHONPATH`` for the
scopes sealed by that commit. A scope whose archived identity differs from the SDK that ran it is a
failed scope, never a relabeled one.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from benchmarks.cross_binding.build_conformance import (
    PROFILE,
    REPLAY,
    REPLAY_TOLERANCE,
    compare,
    replay_identity,
    require_same_scope,
)
from benchmarks.cross_binding.pipeline_qualification import (
    IN_N4A_SDK_ENGINES,
    collect,
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_matched_transform_routes import PORTABLE, PRESETS
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    describe_cuda_device,
    observation_profile,
    run_build,
)
from benchmarks.cross_binding.spectral_build_conformance import (
    ACCELERATED,
    RUN_ROLE,
    project,
    same_outputs,
    sha,
)


def selected_scopes(index: dict, selectors: list[str]) -> list[tuple[str, dict]]:
    """The (method, case) scopes named by ``METHOD:SCENARIO`` selectors, each exactly once."""
    scopes = []
    for text in selectors:
        method, scenario = map(path_key, text.split(":", 1))
        (case,) = (row for row in index[method]["cases"] if row["id"] == scenario)
        scopes.append((method, case))
    if not scopes or len({(method, case["id"]) for method, case in scopes}) != len(scopes):
        raise ValueError("Select at least one scope, each once")
    return scopes


def read_selectors(cases: Path | None, listed: list[str]) -> list[str]:
    """Selectors from a manifest file (one per line, ``#`` comments) and from ``--case`` options."""
    lines = cases.read_text(encoding="utf-8").splitlines() if cases else []
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")] + listed


def plan(args, scopes: list[tuple[str, dict]], baseline_sha: str) -> list[dict]:
    """Read the primaries through Core and refuse any that is not a replayable Python SDK prediction run."""
    records = read_archives([args.preview / case["native"] for _, case in scopes], args.core_sdk, args.node)
    members = []
    for (method, case), record in zip(scopes, records, strict=True):
        run, recipe = record["run"], record["recipe"]
        identity = replay_identity(run["runtime"])
        kind = case.get("kind")
        supported = (observation_profile(recipe) == kind if kind in {"spectra", "stack"}
                     else kind in (None, "prediction") and recipe.get("engine") in IN_N4A_SDK_ENGINES)
        if (run["method"] != method or run["mode"] != "in-n4a" or run["role"] != RUN_ROLE
                or str(recipe.get("language")).casefold() != "python" or not supported
                or identity.get("native_library_sha256") != baseline_sha
                or identity.get("library_revision") != args.revision):
            raise ValueError(f"{method}/{case['id']}: not an archived Python SDK prediction run of the portable Methods build")
        # The raw bytes keep the dataset digest: Node's JSON round trip may omit the trailing .0 of integral doubles.
        with ZipFile(args.preview / case["native"]) as archive:
            raw = archive.read("dataset.json")
        if sha256(raw).hexdigest() != record["datasetSha256"]:
            raise ValueError(f"{method}/{case['id']}: dataset bytes differ from the Core manifest")
        members.append({"method": method, "case": case, "source": record, "inputs": json.loads(raw),
                        "effective": identity.get("effective_input_sha256"), "sdk": identity.get("sdk_git_commit")})
    return members


def sealed_run(build: str, member: dict, run: dict) -> dict:
    """The run sealed for one build: the primary's recipe on that build, bound to the primary archive."""
    source = member["source"]
    runtime = {**run["runtime"], PROFILE: REPLAY, "input_archive_sha256": source["sha256"],
               "variant_tolerance": REPLAY_TOLERANCE, "dataset_sha256": source["datasetSha256"]}
    return {"id": f"python-{build}", "role": RUN_ROLE, "mode": "in-n4a", "recipe": source["recipe"],
            "outputs": run["outputs"], "metrics": run["metrics"], "runtime": runtime}


def measure(member: dict, builds: dict, args, logs: Path) -> dict:
    """Refit the archived recipe on every build. The portable refit must reproduce the archived prediction exactly."""
    method, case, source = member["method"], member["case"], member["source"]
    name = f"{method}-{case['id']}"
    runs = {}
    cpu_mask = "" if args.cuda_device else args.device
    for build, identified in builds.items():
        library = identified["library_path"]
        job = logs / f"{name}-{build}.json"
        write_json(job, {"case": source["run"]["scenario"], "inputs": member["inputs"], "recipe": source["recipe"],
                         **({"record_refit_inputs": True} if member["effective"] is not None else {})})
        device = args.cuda_device if build == "cuda-on" else None
        run = run_build(job, build, library, None if build == PORTABLE else args.auditor,
                        device["uuid"] if device else cpu_mask)
        runtime = run["runtime"]
        if device:
            runtime["cuda_device"] = device
        if runtime["library_revision"] != args.revision or runtime["native_library_sha256"] != sha(library):
            raise ValueError(f"{method}/{case['id']}/{build}: unexpected Methods revision or library bytes")
        runs[build] = sealed_run(build, member, run)
        # The exact owner, SDK and interpreter identity of the primary, read as the verifier will read it.
        scope = {"run": {**{key: source["run"][key] for key in ("method", "scenario", "role")},
                         "runtime": runs[build]["runtime"]},
                 "recipe": source["recipe"], "datasetSha256": source["datasetSha256"]}
        require_same_scope(build, scope, source)
        if member["effective"] is not None and runtime.get("effective_input_sha256") != member["effective"]:
            raise ValueError(f"{method}/{case['id']}/{build}: the estimator received other inputs than the archived run")
    portable = runs[PORTABLE]
    if portable["outputs"] != source["result"]["outputs"] or portable["metrics"] != source["result"]["metrics"]:
        raise ValueError(f"{method}/{case['id']}: the portable SDK refit differs from the archived prediction")
    return runs


def run_scope(member: dict, builds: dict, args, logs: Path) -> dict:
    """Measure one scope and compare each build with its primary. A failed comparison is kept as a failed record."""
    source = member["source"]
    runs = measure(member, builds, args, logs)
    checks, observed = [], []
    for build, run in runs.items():
        check = compare({"outputs": run["outputs"]}, source["result"], REPLAY_TOLERANCE, build, PORTABLE)
        checks.append({**check, "right_archive_sha256": source["sha256"]})
        observed.append({"method": member["method"], "scenario": member["case"]["id"], "build": build,
                         "status": check["status"], "max_absolute_difference": check["max_absolute_difference"],
                         "dispatch": [call["kind"] for call in run["runtime"]["backend_dispatch"]]})
    return {"runs": list(runs.values()), "comparisons": checks, "observed": observed}


def replay(args) -> int:
    builds = {preset: {**identify_build(args.build_root, key, preset, args.revision), "preset": preset}
              for key, preset in PRESETS.items() if not args.cuda_only or preset == PORTABLE}
    args.cuda_device = describe_cuda_device(args.device or "0") if args.cuda_library else None
    if args.cuda_library:
        builds["cuda-on"] = {"library_path": args.cuda_library.resolve(strict=True)}
    index = json.loads((args.preview / "index.json").read_bytes())
    scopes = selected_scopes(index, read_selectors(args.cases, args.case))
    members = plan(args, scopes, builds[PORTABLE]["metadata"]["library_sha256"])
    args.out.mkdir(parents=True, exist_ok=False)
    logs = args.out / "logs"
    logs.mkdir()
    cohorts, nodes, failures, observed = defaultdict(list), defaultdict(set), [], []
    groups = defaultdict(list)
    for member in members:
        groups[member["sdk"]].append(member)
    for commit, group in groups.items():
        # Workers inherit this environment: the checkout of the SDK commit that sealed these primaries comes first.
        base = os.environ.get("PYTHONPATH", "")
        if commit in args.sdk_root:
            os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(args.sdk_root[commit]), base]))
        try:
            with ThreadPoolExecutor(max_workers=args.jobs) as executor:
                jobs = [(member, executor.submit(run_scope, member, builds, args, logs)) for member in group]
                for member, future in jobs:
                    method, scenario = member["method"], member["case"]["id"]
                    try:
                        done = future.result()
                    except (ArithmeticError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                        failures.append({"method": method, "scenario": scenario, "error": str(error)})
                        print(f"{method}/{scenario}: {error}", file=sys.stderr, flush=True)
                        continue
                    observed += done["observed"]
                    failures += [{"method": method, "scenario": scenario, "build": row["build"],
                                  "comparison": check} for row, check in zip(done["observed"], done["comparisons"], strict=True)
                                 if row["status"] != "pass"]
                    print(f"{method}/{scenario}: {[row['status'] for row in done['observed']]}", flush=True)
                    node = member["source"]["recipe"]["pipeline"][-1]["id"]
                    nodes[method].add(node)
                    cohorts[method, node].append({"id": member["source"]["run"]["scenario"], "inputs": member["inputs"],
                                                  "runs": done["runs"], "comparisons": done["comparisons"]})
        finally:
            os.environ["PYTHONPATH"] = base
    for (method, node), cases in cohorts.items():
        directory = method if len(nodes[method]) == 1 else f"{method}-{path_key(node)}"
        collect({"method_id": method, "cases": cases}, node, args.out / directory, args.core_sdk, args.node)
    summary = {"selected_cases": len(members), "sealed_cases": sum(len(cases) for cases in cohorts.values()),
               "builds": observed, "failures": failures,
               "auditor_sha256": {build: sha(args.auditor / f"{build}.so") for build in builds if build != PORTABLE}}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key not in {"failures", "builds"}}, indent=2))
    return 1 if failures else 0


def same_prediction(method: str, case: dict, primary: dict, portable: dict) -> None:
    """A portable replay is its primary reproduced: same Methods bytes, predictions, metrics and estimator inputs."""
    same_outputs(method, case, primary, portable)
    expected, replayed = (replay_identity(record["run"]["runtime"]) for record in (primary, portable))
    if (portable["result"]["metrics"] != primary["result"]["metrics"]
            or replayed.get("native_library_sha256") != expected.get("native_library_sha256")
            or replayed.get("effective_input_sha256") != expected.get("effective_input_sha256")):
        raise ValueError(f"{method}/{case['id']}: the portable replay is not the archived run's library, metrics or inputs")


def attach(args) -> dict:
    selectors = read_selectors(args.cases, args.case)
    accelerated = ACCELERATED
    if args.cuda_only:
        accelerated = ("cuda-on",)
    elif args.include_cuda:
        accelerated = (*ACCELERATED, "cuda-on")
    return project(args.preview, args.replay, args.out, args.core_sdk, args.node,
                   scopes=lambda index: selected_scopes(index, selectors), portable_matches=same_prediction,
                   accelerated=accelerated)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay", help="Refit archived prediction recipes on every build and seal the runs")
    attached = commands.add_parser("attach", help="Verify sealed builds against the primaries and project a preview copy")
    for command, keys in ((run, ("preview", "build-root", "core-sdk", "out", "auditor")), (attached, ("preview", "core-sdk", "out"))):
        for key in keys:
            command.add_argument(f"--{key}", type=Path, required=True)
        command.add_argument("--node", default="node")
        command.add_argument("--cases", type=Path, help="Manifest of METHOD:SCENARIO scopes, one per line")
        command.add_argument("--case", action="append", default=[], help="One METHOD:SCENARIO scope (repeatable)")
    run.add_argument("--revision", required=True)
    run.add_argument("--device", default="", help="CUDA device selector with --cuda-library (default 0); otherwise CUDA_VISIBLE_DEVICES")
    run.add_argument("--cuda-library", type=Path, help="Also replay on this CUDA libn4m build using the selected adapter")
    run.add_argument("--cuda-only", action="store_true", help="Replay the portable baseline and the CUDA build")
    run.add_argument("--jobs", type=int, default=3)
    run.add_argument("--sdk-root", action="append", default=[], metavar="COMMIT=PATH",
                     help="SDK checkout of the commit that sealed some primaries, put first on PYTHONPATH for them")
    attached.add_argument("--replay", type=Path, action="append", required=True)
    cuda = attached.add_mutually_exclusive_group()
    cuda.add_argument("--include-cuda", action="store_true", help="Require the device replay in addition to the CPU builds")
    cuda.add_argument("--cuda-only", action="store_true", help="Attach the device replay alongside any existing CPU results")
    args = parser.parse_args()
    if not (args.cases or args.case):
        parser.error("Provide --cases or --case")
    if args.command == "replay":
        if args.cuda_only and not args.cuda_library:
            parser.error("--cuda-only requires --cuda-library")
        args.auditor = args.auditor.resolve(strict=True)
        args.sdk_root = {commit: Path(path).resolve(strict=True)
                         for commit, path in (text.split("=", 1) for text in args.sdk_root)}
        return replay(args)
    print(json.dumps(attach(args), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
