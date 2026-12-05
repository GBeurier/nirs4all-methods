# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Write host receipts for sealed R SDK and GNU Octave DAG-ML classification runs.

The DAG-ML R and Octave hosts each seal one results-only archive per archived classifier case
(``dag_classification_evidence``). This tool pairs every sealed run with the portable Python SDK pipeline of the
matched case in a staged preview, opens both through Core (each under its own wire) and checks what needs the whole
scope: the exact DAG-ML and R SDK commits, Methods library and revision it was told to expect, the C++ pipeline
reference the recipe names, and that the host's fields equal that reference exactly and the live reference within the
scope's own tolerance. It writes one ``comparison-index.json`` per host and scope beside a byte copy of the archive and
the lane's recorded cold replay of exactly that archive. ``stage_spectral_sdk_preview --matched-hosts ROOT
--refresh-hosts`` then verifies and attaches the receipts to the matched case. Nothing is re-sealed or computed again:
the rows are the hosts' and the comparison is the shared per-field one.

A scope that fails any check gets no receipt and is listed as refused. A host archive is read under the DAG-ML host
wire only because this receipt declares it, and only for a host run of an R or Octave classification case.
"""

from __future__ import annotations

import argparse
import json
import shutil
from hashlib import sha256
from pathlib import Path

from benchmarks.cross_binding.dag_classification_evidence import (
    BINDING_TOLERANCE,
    HOSTS,
    REPLAY_KEYS,
)
from benchmarks.cross_binding.matched_classification_evidence import PORTABLE, SCOPE
from benchmarks.cross_binding.pipeline_qualification import (
    DAG_CLASSIFICATION_WIRE,
    METHODS_WIRE,
    classification_check,
    read_archives,
    write_json,
)

MATCHED = "-matched-routes"
RECEIPT = "comparison-index.json"


def lane_archives(root: Path) -> dict[tuple[str, str, str], Path]:
    """Sealed host runs by (method, scenario, host), from ``runs/<family>/<method>/<scenario>/<host>-dag-binding.n4a``."""
    found: dict[tuple[str, str, str], Path] = {}
    for host in HOSTS:
        for archive in sorted((root / "runs").glob(f"*/*/*/{host}-dag-binding.n4a")):
            key = (archive.parent.parent.name, archive.parent.name, host)
            if key in found:
                raise ValueError(f"{'/'.join(key)}: sealed twice ({found[key]} and {archive})")
            found[key] = archive
    return found


def lane_replays(root: Path) -> dict[tuple[str, str], dict]:
    """The lane's recorded cold replays by (host, archive sha256); each archive is replayed once and passes."""
    summary = json.loads((root / "results.json").read_bytes())
    found = {}
    for host, record in summary["replays"].items():
        if record.get("exit") != 0:
            raise ValueError(f"the {host} replay did not exit cleanly")
        for case in record["cases"]:
            key = (host, case["archive_sha256"])
            if key in found:
                raise ValueError(f"{host}: {case['archive_sha256']} is replayed twice")
            found[key] = {name: value for name, value in case.items() if name in REPLAY_KEYS}
    return found


def lane_exits(root: Path) -> dict[str, int]:
    """The exit status of each production run, by archive sha256."""
    summary = json.loads((root / "results.json").read_bytes())
    return {case["archive_sha256"]: case["produce_exit"] for case in summary["cases"]}


def matched_cases(preview: Path) -> dict[tuple[str, str], dict]:
    """The staged matched classifier cases by (method, scenario)."""
    index = json.loads((preview / "index.json").read_bytes())
    return {(method, case["id"].removesuffix(MATCHED)): case for method, entry in index.items()
            for case in entry["cases"] if case.get("kind") == "classification" and case["id"].endswith(MATCHED)}


def collect(preview: Path, root: Path, out: Path, sdk: Path, node: str, *, dag_commit: str, r_sdk_commit: str,
            library_sha256: str, revision: str, only: set[tuple[str, str]] | None = None) -> dict:
    """Write the receipts and return the report: attached scopes, refusals and the audit of each."""
    index = json.loads((preview / "index.json").read_bytes())
    cases = matched_cases(preview)
    sealed = lane_archives(root)
    scopes = {(method, scenario) for method, scenario, _ in sealed}
    if only is None and scopes != set(cases):
        raise ValueError(f"host runs and staged classifier scopes differ: only runs {sorted(scopes - set(cases))[:3]}, "
                         f"only staged {sorted(set(cases) - scopes)[:3]}")
    replays, exits = lane_replays(root), lane_exits(root)
    report = {"attached": [], "refused": []}
    for method, scenario in sorted(only if only is not None else cases):
        for host in HOSTS:
            outcome = _collect_host(preview, index, out, sdk, node, method, scenario, host, cases[method, scenario],
                                    sealed.get((method, scenario, host)), replays, exits,
                                    {"dag": dag_commit, "r": r_sdk_commit, "library": library_sha256, "revision": revision})
            key = {"method": method, "scenario": scenario, "host": host}
            report["refused" if isinstance(outcome, str) else "attached"].append(
                {**key, "reason": outcome} if isinstance(outcome, str) else {**key, **outcome})
    return report


def _collect_host(preview, index, out, sdk, node, method, scenario, host, case, source, replays, exits, expected):
    if source is None:
        return "no sealed host run"
    portable = preview / case["native"]
    reference = preview / case["reference"]
    earlier = next(item for item in index[method]["cases"] if item["id"] == scenario)
    cpp = earlier.get("cppReference")
    if cpp is None:
        return "the earlier scope has no C++ pipeline reference"
    paths = [portable, reference, preview / cpp["archive"], source]
    wires = [METHODS_WIRE, METHODS_WIRE, METHODS_WIRE, DAG_CLASSIFICATION_WIRE]
    base, live, native, archived = read_archives(paths, sdk, node, wires=wires)
    runtime, run_id = archived["run"]["runtime"], f"{host}-dag-binding"
    problems = []
    if (runtime.get("dag_source_commit") != expected["dag"] or runtime.get("dag_source_dirty") is not False):
        problems.append("the DAG-ML commit differs from the expected clean commit")
    if host == "r" and (runtime.get("r_sdk_commit") != expected["r"] or runtime.get("r_sdk_dirty") is not False):
        problems.append("the R SDK commit differs from the expected clean commit")
    if (runtime.get("native_library_sha256") != expected["library"] or runtime.get("methods_revision") != expected["revision"]
            or base["run"]["runtime"].get("native_library_sha256") != expected["library"]):
        problems.append("the Methods build or revision differs from the expected candidate")
    if base["run"]["runtime"].get("build_profile") != PORTABLE:
        problems.append("the matched primary is not the portable build")
    if exits.get(archived["sha256"]) != 0:
        problems.append("the lane did not record a clean production run of this archive")
    replay = replays.get((host, archived["sha256"]))
    if replay is None:
        problems.append("the lane recorded no cold replay of this archive")
    if archived["recipe"].get("source_case", {}).get("cpp_reference_archive_sha256") != native["sha256"]:
        problems.append("the recipe names another C++ pipeline reference than the earlier scope's")
    if problems:
        return "; ".join(problems)
    portable_sha = sha256(portable.read_bytes()).hexdigest()
    if portable_sha != base["sha256"]:
        raise ValueError(f"{method}/{scenario}: the portable archive changed while it was read")
    comparison = classification_check(archived["result"], base["result"], BINDING_TOLERANCE, run_id, f"python-{PORTABLE}")
    row = {**{key: comparison[key] for key in ("left", "right", "fields", "tolerance", "status")},
           "right_archive_sha256": portable_sha, "dataset_sha256": base["datasetSha256"], "scope": SCOPE}
    # The C++ pipeline reference stays its own route; here it only audits the host: exact fields, no tolerance.
    cpp_check = classification_check(archived["result"], native["result"], 0.0, run_id, "native-cpp")
    declared = next((field for field in case["classOutputs"] if "atol" in field), None)
    reference_check = classification_check(archived["result"], live["result"], declared["atol"] if declared else 0.0,
                                           run_id, "python-reference")
    audit = {"archive_sha256": archived["sha256"], "portable_max_abs": comparison["max_absolute_difference"],
             "cpp_max_abs": cpp_check["max_absolute_difference"], "reference_max_abs": reference_check["max_absolute_difference"],
             "reference_tolerance": reference_check["tolerance"]}
    if any(check["status"] != "pass" for check in (comparison, cpp_check, reference_check)):
        return "fields differ: " + ", ".join(f"{check['right']}={check['status']}"
                                              for check in (comparison, cpp_check, reference_check)
                                              if check["status"] != "pass")
    directory = out / method / scenario / host
    if directory.exists():
        raise FileExistsError(directory)
    (directory / scenario).mkdir(parents=True)
    target = directory / scenario / f"{run_id}.n4a"
    shutil.copyfile(source, target)
    if sha256(target.read_bytes()).hexdigest() != archived["sha256"]:
        raise ValueError(f"{method}/{scenario}/{host}: the archive copy differs from the sealed run")
    receipt = {"id": scenario,
               "runs": [{"id": run_id, "mode": "in-n4a", "role": "binding", "wire": DAG_CLASSIFICATION_WIRE,
                         "runtime": runtime, "archive": f"{scenario}/{run_id}.n4a"}],
               "comparisons": [row], "replay": replay}
    write_json(directory / RECEIPT, {"method_id": method, "cases": [receipt]})
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True, help="staged preview that holds the matched classifier cases")
    parser.add_argument("--hosts", type=Path, required=True,
                        help="the lane root: runs/<family>/<method>/<scenario>/<host>-dag-binding.n4a and results.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--dag-commit", required=True, help="the exact clean DAG-ML commit of both hosts")
    parser.add_argument("--r-sdk-commit", required=True, help="the exact clean R SDK commit")
    parser.add_argument("--library-sha256", required=True)
    parser.add_argument("--revision", required=True, help="the Methods revision of the library")
    parser.add_argument("--scope", action="append", default=[], metavar="METHOD/SCENARIO",
                        help="restrict to these scopes (otherwise every staged classifier scope must have both hosts)")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.report.exists():
        raise FileExistsError(args.out if args.out.exists() else args.report)
    only = {tuple(item.split("/", 1)) for item in args.scope} or None
    args.out.mkdir(parents=True)
    report = collect(args.preview, args.hosts, args.out, args.core_sdk, args.node, dag_commit=args.dag_commit,
                     r_sdk_commit=args.r_sdk_commit, library_sha256=args.library_sha256, revision=args.revision,
                     only=only)
    write_json(args.report, report)
    print(json.dumps({"attached": len(report["attached"]), "refused": len(report["refused"])}))
    raise SystemExit(1 if report["refused"] else 0)


if __name__ == "__main__":
    main()
