# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Record the CPU builds' conformance on archived Python SDK transform recipes.

``replay`` refits each archived ``python-binding`` recipe of a spectral transform
(``spectra`` cases: spectra, paired or encoded outputs) or a calibration
exclusion (``retention`` cases: the keep mask and its retained identities), one
SDK process per case and build, on the portable build and on every accelerated
CPU build. The accelerated runs are repeated once under the SDK backend auditor
(``sdk_backend_audit.c``), which only observes calls from libn4m. Each build run
is sealed in its own ``.n4a`` archive with the ``archive-replay-v1`` profile of
``build_conformance``.

``attach`` verifies the sealed archives against the archived primaries and
projects a copy of a staged preview: every build gets a ``buildConformance``
record, and only builds whose backend dispatch the auditor observed (or whose
comparison failed) are displayed as variant rows. Nothing is written to the
source preview, and every archive it holds is kept byte for byte.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.cross_binding.build_conformance import (
    FIELD,
    PROFILE,
    REPLAY,
    REPLAY_TOLERANCE,
    build_row,
    compare,
    require_same_scope,
    well_formed,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    path_key,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.replay_transform_builds import SDK_IDENTITY, plan
from benchmarks.cross_binding.replay_transform_builds import transform_scopes as archived_transform_scopes
from benchmarks.cross_binding.run_matched_transform_routes import PORTABLE, PRESETS
from benchmarks.cross_binding.run_sdk_prediction_variants import (
    BUILDS,
    run_build,
    variant_display,
)
from benchmarks.cross_binding.sdk_cpu_build_evidence import execution_route

WORKER = "benchmarks.cross_binding.run_matched_transform_routes"
ACCELERATED = tuple(build for build in BUILDS if build in PRESETS.values() and build != PORTABLE)
RUN_ROLE = "binding"
INDEX = "index.json"
# The case kinds an archive replay covers; each keeps its own output contract (typed spectra, or an exact keep mask).
KINDS = ("spectra", "retention")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def same_spectra(trace: dict, result: dict) -> dict:
    """The observed run must return exactly the spectra and estimator inputs of the unmodified run."""
    (left,), (right,) = trace["results"], result["results"]
    equal = left.get("output") == right.get("output") and left.get("inputs") == right.get("inputs")
    difference = float("inf")
    if equal:
        difference = 0.0
    elif "output" in left and "output" in right:
        a, b = (np.asarray(item["output"]["values"], dtype=np.float64) for item in (left, right))
        if a.shape == b.shape:
            difference = float(np.max(np.abs(a - b), initial=0.0))
    return {"status": "pass" if equal else "fail", "max_absolute_difference": difference}


def measure(case, source, design, builds, args, logs: Path) -> dict:
    """Run one archived recipe on every build; the portable run must reproduce the archive."""
    method, item, _ = case
    name = f"{path_key(method)}-{item['id']}"
    runs = {}
    for build, identified in builds.items():
        library = identified["library_path"]
        job = logs / f"{name}-{build}.json"
        write_json(job, {"library": str(library), "core_sdk": str(args.core_sdk), "node": args.node,
                         "items": [design], "record_case_errors": False})
        auditor = None if build == PORTABLE else args.auditor
        run = run_build(job, build, library, auditor, args.device, WORKER, same_spectra)
        (measured,) = run["results"]
        runtime = run["runtime"]
        if runtime["library_revision"] != args.revision or runtime["native_library_sha256"] != sha(library):
            raise ValueError(f"{method}/{item['id']}/{build}: unexpected Methods revision or library bytes")
        if any(runtime.get(key) != source["run"]["runtime"].get(key) for key in SDK_IDENTITY):
            raise ValueError(f"{method}/{item['id']}/{build}: the SDK identity differs from the archived run")
        runs[build] = {"runtime": runtime, "measured": measured}
    return runs


def sealed_run(build: str, source: dict, design: dict, run: dict) -> dict:
    """The run record sealed for one build: the archived recipe on that build, bound to its source archive."""
    measured, runtime = run["measured"], dict(run["runtime"])
    runtime.update({
        PROFILE: REPLAY,
        "input_archive_sha256": source["sha256"],
        "variant_tolerance": REPLAY_TOLERANCE,
        "dataset_sha256": source["datasetSha256"],
        "input_trace": measured["inputs"],
        "route": measured["route"],
    })
    return {"id": f"python-{build}", "role": RUN_ROLE, "mode": "in-n4a", "recipe": design["recipe"],
            "outputs": [measured["output"]], "runtime": runtime}


def replay(args) -> int:
    builds = {preset: {**identify_build(args.build_root, key, preset, args.revision), "preset": preset}
              for key, preset in PRESETS.items()}
    members, records, designs, tested_nodes = plan(
        args, builds[PORTABLE]["metadata"]["library_sha256"], KINDS, matched_generated=args.matched_generated,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    logs = args.out / "logs"
    logs.mkdir()
    by_method, failures, observed = defaultdict(list), [], []
    for case, source, design in zip(members, records, designs, strict=True):
        method, item, _ = case
        (expected,) = source["result"]["outputs"]
        runs = measure(case, source, design, builds, args, logs)
        portable = runs[PORTABLE]["measured"]
        if portable["output"] != expected or portable["route"] != execution_route(source["run"]["runtime"]):
            failures.append({"method": method, "scenario": item["id"], "build": PORTABLE,
                             "error": "Portable SDK replay differs from the archived result"})
            continue
        sealed = [sealed_run(build, source, design, run) for build, run in runs.items()]
        checks = []
        for run in sealed:
            try:
                check = compare({"outputs": run["outputs"]}, source["result"], REPLAY_TOLERANCE,
                                run["runtime"]["build_profile"], PORTABLE)
            except ValueError as error:
                failures.append({"method": method, "scenario": item["id"],
                                 "build": run["runtime"]["build_profile"], "error": str(error)})
                break
            checks.append(check)
            if check["status"] != "pass":
                failures.append({"method": method, "scenario": item["id"],
                                 "build": run["runtime"]["build_profile"], "comparison": check})
            observed.append({"method": method, "scenario": item["id"], "build": run["runtime"]["build_profile"],
                             "dispatch": [call["kind"] for call in run["runtime"]["backend_dispatch"]],
                             "max_absolute_difference": check["max_absolute_difference"], "status": check["status"]})
        if len(checks) == len(sealed):
            by_method[method].append({"id": item["id"], "inputs": design["inputs"], "runs": sealed,
                                      "comparisons": checks})
    for method, cases in by_method.items():
        collect({"method_id": method, "cases": cases}, tested_nodes[method], args.out / method,
                args.core_sdk, args.node)
    summary = {"selected_cases": len(members), "sealed_cases": sum(len(cases) for cases in by_method.values()),
               "builds": observed, "failures": failures,
               "auditor_sha256": {build: sha(args.auditor / f"{build}.so") for build in ACCELERATED}}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key not in {"failures", "builds"}}, indent=2))
    return 1 if failures else 0


# ---------------------------------------------------------------------------------------------- attach


def read_sealed(root: Path, core: Path, node: str, accelerated=ACCELERATED) -> dict:
    """The sealed build archives of a replay root, read and verified by Core, keyed by method and scenario."""
    sealed = {}
    for receipt in sorted(root.glob("*/comparison-index.json")):
        index = json.loads(receipt.read_bytes())
        cases = {}
        for case in index["cases"]:
            key = index["method_id"], case["id"]
            if key in sealed or key in cases:
                raise ValueError(f"{key[0]}/{key[1]}: duplicate build archive cohort")
            paths = {run["id"]: receipt.parent / run["archive"] for run in case["runs"]}
            if set(paths) != {f"python-{build}" for build in (PORTABLE, *accelerated)}:
                raise ValueError(f"{index['method_id']}/{case['id']}: unexpected sealed builds {sorted(paths)}")
            cases[key] = paths
        decoded = read_archives([path for paths in cases.values() for path in paths.values()], core, node)
        records_by_path = dict(zip((path for paths in cases.values() for path in paths.values()), decoded, strict=True))
        for key, paths in cases.items():
            records = {build: records_by_path[path] for build, path in paths.items()}
            sealed[key] = {"root": root, "paths": paths, "records": records}
    return sealed


def transform_scopes(index: dict, methods=(), *, matched_generated=False) -> list[tuple[str, dict]]:
    """The archived Python transform scopes (spectra and calibration exclusions) of a preview index."""
    return list(archived_transform_scopes(index, KINDS, methods, matched_generated=matched_generated))


def same_outputs(method: str, case: dict, primary: dict, portable: dict) -> None:
    """The portable replay must return exactly the outputs its primary archived."""
    if portable["result"]["outputs"] != primary["result"]["outputs"]:
        raise ValueError(f"{method}/{case['id']}: the portable replay differs from the archived result")


def project(preview: Path, roots: list[Path], out: Path, core: Path, node: str,
            scopes=transform_scopes, portable_matches=same_outputs, accelerated=ACCELERATED) -> dict:
    """Copy ``preview`` and add every verified build conformance record and the observed variant rows.

    ``scopes(index)`` lists the (method, case) scopes the replay roots must cover exactly. An existing receipt for
    a requested build cannot be replaced. ``portable_matches`` raises when a portable replay differs from its primary.
    """
    sealed = {}
    for root in roots:
        for key, value in read_sealed(root, core, node, accelerated).items():
            if key in sealed:
                raise ValueError(f"{key[0]}/{key[1]}: sealed by two replay roots")
            sealed[key] = value
    index = json.loads((preview / INDEX).read_bytes())
    if out.exists():
        raise FileExistsError(out)
    cases = scopes(index)
    if {(method, case["id"]) for method, case in cases} != set(sealed):
        raise ValueError("The sealed builds do not cover exactly the archived Python scopes")
    primaries = dict(zip(((method, case["id"]) for method, case in cases),
                         read_archives([preview / case["native"] for _, case in cases], core, node), strict=True))
    with TemporaryDirectory(prefix="conformance-", dir=out.parent) as temp:
        staged = Path(temp) / "preview"
        copy_file = os.link if preview.stat().st_dev == Path(temp).stat().st_dev else shutil.copy2
        shutil.copytree(preview, staged, copy_function=copy_file)
        shown = 0
        for method, case in cases:
            key = (method, case["id"])
            primary, member = primaries[key], sealed[key]
            scenario = next(row for row in index[method]["scenarios"] if row["id"] == case["id"])
            prior = case.get(FIELD, [])
            if any(not well_formed(row) or row["sourceArchiveSha256"] != primary["sha256"] for row in prior):
                raise ValueError(f"{method}/{case['id']}: existing build conformance does not match the primary")
            if FIELD in case and (not prior or {row["build"] for row in prior}.intersection(accelerated)):
                raise ValueError(f"{method}/{case['id']}: the scope already records build conformance")
            rows, links, claims = [], list(case.get("variantArchives", [])), []
            portable = member["records"][f"python-{PORTABLE}"]
            require_same_scope(PORTABLE, portable, primary)
            portable_matches(method, case, primary, portable)
            for build in accelerated:
                name = f"python-{build}"
                path = f"{Path(case['native']).parent.as_posix()}/{name}.n4a"
                target = staged / path
                if target.exists():
                    raise FileExistsError(target)
                shutil.copyfile(member["paths"][name], target)
                if sha(target) != member["records"][name]["sha256"]:
                    raise ValueError(f"{path}: copied archive differs from the sealed one")
                row = build_row(build, path, member["records"][name], primary)
                claims.append(row)
                display = variant_display(member["records"][name]["run"]["runtime"], row["comparison"])
                if display:
                    rows.append(display)
                    links.append({"label": f"{display['name']} SDK archive", "path": path})
            if not all(well_formed(claim) for claim in claims):
                raise ValueError(f"{method}/{case['id']}: malformed build conformance records")
            case[FIELD] = [*prior, *claims]
            if links or "variantArchives" in case:
                case["variantArchives"] = links
            scenario["variants"] = [*scenario["variants"], *rows]
            shown += len(rows)
        (staged / INDEX).unlink()
        write_json_like(staged / INDEX, index)
        staged.rename(out)
    return {"cases": len(cases), "conformance_records": len(cases) * len(accelerated),
            "displayed_variant_rows": shown}


def write_json_like(path: Path, document: dict) -> None:
    """Serialize as the stager does (two-space indent, UTF-8, trailing newline)."""
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("replay", help="Refit archived recipes on every build and seal the runs")
    for key in ("preview", "build-root", "core-sdk", "out", "auditor"):
        run.add_argument(f"--{key}", type=Path, required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--node", default="node")
    run.add_argument("--device", default="", help="CUDA_VISIBLE_DEVICES of the CPU runs (empty hides every device)")
    attach = commands.add_parser("attach", help="Verify sealed builds against the primaries and project a preview copy")
    for key in ("preview", "core-sdk", "out"):
        attach.add_argument(f"--{key}", type=Path, required=True)
    attach.add_argument("--replay", type=Path, action="append", required=True)
    attach.add_argument("--node", default="node")
    for command in (run, attach):
        command.add_argument("--method", action="append", help="Restrict to these method IDs (repeatable)")
        command.add_argument("--matched-generated", action="store_true", help="Use matched training augmentation archives")
    args = parser.parse_args()
    if args.command == "replay":
        args.auditor = args.auditor.resolve(strict=True)
        return replay(args)
    def scopes(index):
        return transform_scopes(index, args.method, matched_generated=args.matched_generated)

    print(json.dumps(project(args.preview, args.replay, args.out, args.core_sdk, args.node, scopes=scopes), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
