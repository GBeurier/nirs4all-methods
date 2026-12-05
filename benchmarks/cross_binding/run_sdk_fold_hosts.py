# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Attach the Core Rust (linked, dynamic) and GNU Octave DAG-ML SDK fold archives to a staged splitter cohort.

The staged ``splitters.*`` cases hold the owner Python SDK run, its independent reference, the R SDK routes and the
Core JS/WASM routes. The two owner lanes then ran the Methods splitter inside their own SDK pipelines on the owner's sealed
inputs and sealed one results-only archive per route and case under their own wire (``CORE_FOLD_WIRE`` for both Core Rust
linkage modes, ``DAG_FOLD_WIRE`` for GNU Octave through ``dag-ml-cli``). ``attach`` takes those archives **unchanged**:

* the lane's own digests and recorded cold replays must name each archive, and the staged owner archive and dataset must be
  the ones the lane ran on;
* Core opens every archive under the wire its receipt declares, and ``verify_fold_case`` audits it against the owner run
  (Methods build, library, recipe, fit cohort, ordered outputs, leakage audit, held-out completeness) and recomputes the
  fold comparison, which for these routes requires the owner's within-fold order, not only the membership;
* ``attach_fold_rows`` then adds the receipt rows, the scenario's variants and the case's archive links. Nothing else of
  the staged cases changes, and ``strict_difference`` proves it against the preview they came from.

Nothing is executed or re-sealed here: the folds, observations and replays are the lanes' own. ``negatives`` mutates real
attached archives and requires the official per-case gate to refuse every mutation.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import zipfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile

from benchmarks.cross_binding.fold_host_evidence import HOSTS, FoldHost
from benchmarks.cross_binding.matched_typed_evidence import fold_comparison
from benchmarks.cross_binding.pipeline_qualification import (
    METHODS_WIRE,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_splitter_cohort import attach_fold_rows
from benchmarks.cross_binding.stage_spectral_sdk_preview import verify_staged_matched

CHUNK = 16
LANE_INDEX = "sdk-fold-hosts.cases.v1"
# What attaching one route to a staged case adds; nothing else of the case may change.
ADDED_FILES = tuple(f"{host.route}.n4a" for host in HOSTS.values())
RECEIPT = "matched-receipt.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lane_archive(lane: Path, host: FoldHost, method: str, case: str) -> Path:
    if host.language == "rust":
        return lane / "rust" / "runs" / host.linkage / "archives" / method / case / f"{host.route}.n4a"
    return lane / "octave" / "runs" / "final" / method / case / f"{host.route}.n4a"


def lane_records(lane: Path, revision: str) -> dict:
    """The lane's own record of each archive: its digest, its recorded cold replay and the owner archive it ran on."""
    cases = json.loads((lane / "cases" / "index.json").read_bytes())
    if cases["schema"] != LANE_INDEX or cases["release_sha"] != revision:
        raise ValueError("The lane index is not the candidate revision's")
    sources = {(row["method"], row["case"]): row for row in cases["cases"]}
    digests, replays = {}, {}
    summary = json.loads((lane / "rust" / "results.json").read_bytes())
    for host in (host for host in HOSTS.values() if host.language == "rust"):
        for key, value in summary["linkages"][host.linkage]["archives_sha256"].items():
            method, case = key.split("/")
            digests[host.route, method, case] = value
        for line in (lane / "rust" / "runs" / host.linkage / "replays.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["mode"] == "replay":
                replays[row["archive_sha256"]] = bool(row["result_bytes_identical"] and row["observations_identical"])
    octave = lane / "octave" / "runs" / "final"
    for line in (octave / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        parts = Path(name).parts
        digests["octave-dag-fold-sdk", parts[2], parts[3]] = value
    for row in json.loads((octave / "replay.json").read_bytes()):
        replays[row["archive_sha256"]] = bool(row["pass"] and row["result_json_bytes_identical"]
                                              and row["observations_identical"])
    return {"sources": sources, "digests": digests, "replays": replays}


def attach_case(stage: Path, identifier: str, case: dict, scenario: dict, lane: Path, lane_info: dict, opened: dict,
                sdk: Path, node: str) -> dict:
    """Attach the three lane archives of one staged case; return what was attached."""
    method, case_id = identifier, case["id"]
    owner = opened["owner"]
    source = lane_info["sources"][method, case_id]
    if source["owner_archive_sha256"] != owner["sha256"] or source["dataset_sha256"] != owner["datasetSha256"]:
        raise ValueError(f"{method}/{case_id}: the lane ran on another owner archive or dataset than the staged one")
    additions, report = [], []
    for host in HOSTS.values():
        record, path = opened[host.route], lane_archive(lane, host, method, case_id)
        recorded = lane_info["digests"].get((host.route, method, case_id))
        if not (recorded == record["sha256"] == digest(path)):
            raise ValueError(f"{method}/{case_id}/{host.route}: the archive is not the one the lane recorded")
        if lane_info["replays"].get(record["sha256"]) is not True:
            raise ValueError(f"{method}/{case_id}/{host.route}: the lane recorded no exact cold replay of this archive")
        row = {"id": host.route, "mode": "in-n4a", "role": "binding", "wire": host.wire, "runtime": record["run"]["runtime"],
               "archive": f"{case_id}/{host.route}.n4a", "sourceArchiveSha256": owner["sha256"]}
        check = fold_comparison({"id": host.route, "role": "binding"}, {"outputs": owner["result"]["outputs"]},
                                {"outputs": record["result"]["outputs"]})
        additions.append((row, check, path))
        report.append({"case": f"{method}/{case_id}", "route": host.route, "archive_sha256": record["sha256"],
                       "folds": len(record["result"]["outputs"]), "membership_differences": check["membership_differences"],
                       "order_differences": check["order_differences"], "passed": check["passed"],
                       "leakage_audit": record["run"]["runtime"]["leakage_audit"]["passed"],
                       "lane_replay_exact": True})
    attach_fold_rows(stage, identifier, case, scenario, additions, sdk, node)
    return {"rows": report}


def tree(directory: Path) -> dict[str, str]:
    """Every file below a directory with its digest."""
    return {path.relative_to(directory).as_posix(): digest(path) for path in sorted(directory.rglob("*")) if path.is_file()}


def strict_difference(before: Path, after: Path, methods: list[str], cases: set[tuple[str, str]] | None = None) -> dict:
    """Prove that ``after`` differs from ``before`` only by the three attached routes of each case.

    Files: every file of ``before`` is in ``after`` byte for byte except each case's receipt, and the only new files are
    the three route archives. Index: every case and scenario field is equal except ``variantArchives`` and ``variants``,
    which keep every earlier entry and gain exactly the three routes. Receipt: runs and comparisons keep every earlier
    entry, then gain the three routes in order; every other receipt field is equal. Raises on the first violation.
    """
    index_before = json.loads((before / "index.json").read_bytes())
    index_after = json.loads((after / "index.json").read_bytes())
    counts = Counter()
    for method in methods:
        entry_before, entry_after = index_before[method], index_after[method]
        if {key: value for key, value in entry_before.items() if key not in {"cases", "scenarios"}} != {
                key: value for key, value in entry_after.items() if key not in {"cases", "scenarios"}}:
            raise ValueError(f"{method}: the method entry changed")
        scenarios_before = {row["id"]: row for row in entry_before["scenarios"]}
        scenarios_after = {row["id"]: row for row in entry_after["scenarios"]}
        cases_before = {row["id"]: row for row in entry_before["cases"]}
        cases_after = {row["id"]: row for row in entry_after["cases"]}
        if list(cases_before) != list(cases_after) or list(scenarios_before) != list(scenarios_after):
            raise ValueError(f"{method}: cases or scenarios were added, removed or reordered")
        for case_id, old in cases_before.items():
            if cases is not None and (method, case_id) not in cases:
                if (old != cases_after[case_id] or scenarios_before[case_id] != scenarios_after[case_id]
                        or tree(before / method / case_id) != tree(after / method / case_id)):
                    raise ValueError(f"{method}/{case_id}: an unselected case changed")
                continue
            new, label = cases_after[case_id], f"{method}/{case_id}"
            if {k: v for k, v in old.items() if k != "variantArchives"} != {k: v for k, v in new.items() if k != "variantArchives"}:
                raise ValueError(f"{label}: a case field other than variantArchives changed")
            added_links = [link for link in new["variantArchives"] if link not in old["variantArchives"]]
            if (any(link not in new["variantArchives"] for link in old["variantArchives"])
                    or sorted(link["path"] for link in added_links)
                    != sorted(f"{method}/{case_id}/{name}" for name in ADDED_FILES)):
                raise ValueError(f"{label}: variantArchives did not gain exactly the three SDK fold routes")
            old_scenario, new_scenario = scenarios_before[case_id], scenarios_after[case_id]
            if {k: v for k, v in old_scenario.items() if k != "variants"} != {
                    k: v for k, v in new_scenario.items() if k != "variants"}:
                raise ValueError(f"{label}: a scenario field other than variants changed")
            added_rows = [row for row in new_scenario["variants"] if row not in old_scenario["variants"]]
            if (any(row not in new_scenario["variants"] for row in old_scenario["variants"])
                    or sorted(row["bindingRoute"] for row in added_rows) != ["octave", "rust_dynamic", "rust_linked"]):
                raise ValueError(f"{label}: variants did not gain exactly the three SDK fold routes")
            directory_before, directory_after = before / method / case_id, after / method / case_id
            names_before = {p.relative_to(directory_before).as_posix() for p in directory_before.rglob("*") if p.is_file()}
            names_after = {p.relative_to(directory_after).as_posix() for p in directory_after.rglob("*") if p.is_file()}
            if names_after - names_before != set(ADDED_FILES) or names_before - names_after:
                raise ValueError(f"{label}: the files of the case do not gain exactly the three archives")
            for name in names_before - {RECEIPT}:
                if digest(directory_before / name) != digest(directory_after / name):
                    raise ValueError(f"{label}/{name}: a staged file changed")
            old_receipt = json.loads((directory_before / RECEIPT).read_bytes())
            new_receipt = json.loads((directory_after / RECEIPT).read_bytes())
            if {k: v for k, v in old_receipt.items() if k != "case"} != {k: v for k, v in new_receipt.items() if k != "case"}:
                raise ValueError(f"{label}: a receipt field outside the case changed")
            old_case, new_case = old_receipt["case"], new_receipt["case"]
            if {k: v for k, v in old_case.items() if k not in {"runs", "comparisons"}} != {
                    k: v for k, v in new_case.items() if k not in {"runs", "comparisons"}}:
                raise ValueError(f"{label}: a receipt case field other than runs and comparisons changed")
            for key in ("runs", "comparisons"):
                if new_case[key][:len(old_case[key])] != old_case[key] or len(new_case[key]) != len(old_case[key]) + 3:
                    raise ValueError(f"{label}: receipt {key} do not keep every earlier entry and gain three routes")
            if [row["id"] for row in new_case["runs"][len(old_case["runs"]):]] != [host.route for host in HOSTS.values()]:
                raise ValueError(f"{label}: the new receipt runs are not the three SDK fold routes in order")
            counts["cases"] += 1
            counts["files_unchanged"] += len(names_before) - 1
            counts["files_added"] += 3
    return dict(counts)


def attach(args: argparse.Namespace) -> int:
    preview, lane = args.preview.resolve(), args.lane.resolve()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    index = json.loads((preview / "index.json").read_bytes())
    methods = sorted(identifier for identifier in index if identifier.startswith("splitters."))
    if args.method:
        methods = [identifier for identifier in methods if identifier.removeprefix("splitters.") in args.method]
    wanted = set(args.case) if args.case else None
    scope = [(identifier, case) for identifier in methods for case in index[identifier]["cases"]
             if not wanted or f"{identifier}/{case['id']}" in wanted]
    if not scope:
        raise SystemExit("The preview holds no selected splitters.* case")
    lane_info = lane_records(lane, args.revision)
    if not args.method and not wanted and {(m, c["id"]) for m, c in scope} != set(lane_info["sources"]):
        raise SystemExit("The staged splitter cases and the lane's cases differ")
    args.out.mkdir(parents=True)
    stage = args.out / "preview"
    stage.mkdir()
    for identifier in methods:
        shutil.copytree(preview / identifier, stage / identifier)
    sliced = json.loads(json.dumps({identifier: index[identifier] for identifier in methods}))
    scenarios = {identifier: {row["id"]: row for row in entry["scenarios"]} for identifier, entry in sliced.items()}
    staged = {identifier: {row["id"]: row for row in entry["cases"]} for identifier, entry in sliced.items()}
    rows, refusals = [], []
    for start in range(0, len(scope), CHUNK):
        part = scope[start:start + CHUNK]
        paths, wires = [], []
        for identifier, case in part:
            paths += [preview / case["native"]] + [lane_archive(lane, host, identifier, case["id"]) for host in HOSTS.values()]
            wires += [METHODS_WIRE] + [host.wire for host in HOSTS.values()]
        records = read_archives(paths, args.core_sdk, args.node, wires=wires)
        for position, (identifier, case) in enumerate(part):
            chunk = records[position * 4:(position + 1) * 4]
            opened = {"owner": chunk[0], **{host.route: record for host, record in zip(HOSTS.values(), chunk[1:], strict=True)}}
            try:
                outcome = attach_case(stage, identifier, staged[identifier][case["id"]], scenarios[identifier][case["id"]],
                                      lane, lane_info, opened, args.core_sdk, args.node)
                rows += outcome["rows"]
            except (ValueError, KeyError) as error:
                refusals.append({"case": f"{identifier}/{case['id']}", "kind": type(error).__name__,
                                 "reason": " ".join(str(error).split())})
    write_json(stage / "index.json", sliced)
    # The official per-case gate of the stager: every staged case is projected again from its receipt and archives.
    gate = Counter()
    for identifier, case in scope:
        if any(item["case"] == f"{identifier}/{case['id']}" for item in refusals):
            continue
        verify_staged_matched(stage, identifier, staged[identifier][case["id"]], scenarios[identifier][case["id"]],
                              args.core_sdk, args.node)
        gate["verified"] += 1
    attached = {(row["case"]) for row in rows}
    difference = strict_difference(preview, stage, methods, {(i, c["id"]) for i, c in scope if f"{i}/{c['id']}" in attached})
    summary = {"preview": str(preview), "lane": str(lane), "revision": args.revision, "selected_cases": len(scope),
               "cases_attached": len(attached), "routes_attached": len(rows), "refused": len(refusals),
               "gate_verify_staged_matched": dict(gate), "strict_difference": difference,
               "totals": dict(sorted(Counter(f"{row['route']}:{'pass' if row['passed'] else 'fail'}" for row in rows).items())),
               "membership_differences": sum(row["membership_differences"] for row in rows),
               "order_differences": sum(row["order_differences"] for row in rows),
               "leakage_audit_failed": sum(not row["leakage_audit"] for row in rows)}
    write_json(args.out / "summary.json", summary)
    write_json(args.out / "routes.json", rows)
    write_json(args.out / "refusals.json", refusals)
    print(json.dumps(summary, indent=2))
    return int(bool(refusals) or any(not row["passed"] or not row["leakage_audit"] for row in rows))


# Negative evidence: mutate real attached archives and require the stager's per-case gate to refuse each mutation.


@dataclass(frozen=True)
class Negative:
    """One fault applied to an attached route of a staged case.

    ``replace`` rewrites members of the route's own archive, ``archive`` puts another sealed archive under the route's file
    name. The receipt run row then carries the runtime of the archive that is now there, so the receipt and the archive agree
    and only the named fault is left for the audit to find. ``receipt`` overrides run-row fields; ``route_id`` renames
    the route. ``comparison`` is ``stale`` (the recorded comparison of the honest archive is kept) or ``recomputed``
    (the honest comparison of the mutated outputs is recorded).
    """

    name: str
    expected: str
    replace: dict = field(default_factory=dict)
    archive: Path | None = None
    receipt: dict = field(default_factory=dict)
    route_id: str | None = None
    comparison: str = "stale"


def reseal(source: Path, target: Path, replace: dict[str, bytes]) -> None:
    """Write a copy of a ``zip-stored.v1`` archive whose given members changed, with its manifest digests recomputed.

    The result is a container Core reads as intact: only the claim of the mutated record is wrong.
    """
    with zipfile.ZipFile(source) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    members.update(replace)
    manifest = json.loads(members["manifest.json"])
    for item in manifest["members"]:
        if item["path"] in replace:
            item["byte_length"], item["sha256"] = len(members[item["path"]]), hashlib.sha256(members[item["path"]]).hexdigest()
    for artifact in manifest["artifacts"]:
        path = artifact["storage"]["root_member"]
        if path in replace:
            artifact["identity"]["fingerprint"] = hashlib.sha256(members[path]).hexdigest()
    members["manifest.json"] = json.dumps(manifest, separators=(",", ":")).encode()
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            archive.writestr(info, data)


def jsonbytes(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def members_of(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        return {name: json.loads(archive.read(name)) for name in ("dataset.json", "recipe.json", "run.json", "result.json")}


def leaking(outputs: list[dict]) -> list[dict]:
    """Move the last validation sample of fold 0 into its training rows.

    A grouped design then trains on a group that it also validates; every design stops validating each sample once.
    """
    outputs = copy.deepcopy(outputs)
    values = outputs[0]["values"]
    held = min(range(len(values)), key=lambda index: values[index])
    values[held] = max(values) + 1
    return outputs


def reordered(outputs: list[dict]) -> list[dict]:
    """Swap two training ranks of fold 0: the membership is the owner's, the within-fold order is not."""
    outputs = copy.deepcopy(outputs)
    values = outputs[0]["values"]
    first, second = [index for index, rank in enumerate(values) if rank > 0][:2]
    values[first], values[second] = values[second], values[first]
    return outputs


def mutations(host: FoldHost, parts: dict, twin: Path | None, other_case: Path) -> list[Negative]:
    """The faults of one attached route: identity, build, linkage, folds, order, leakage and completeness."""
    dataset, recipe, run, result = parts["dataset.json"], parts["recipe.json"], parts["run.json"], parts["result.json"]
    outputs, audit = result["outputs"], run["runtime"]["leakage_audit"]

    def edit(value: dict, path: tuple, to) -> dict:
        value = copy.deepcopy(value)
        node = value
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = to
        return value

    def as_bytes(**members) -> dict:
        return {f"{name}.json": jsonbytes(value) for name, value in members.items()}

    forged = copy.deepcopy(run)
    passed = {**audit, "sample_leaks": 0, "group_leaks": 0, "validation_coverage": True, "passed": True}
    forged["runtime"]["leakage_audit"] = passed
    if isinstance(forged["runtime"].get("observations"), dict) and "leakage_audit" in forged["runtime"]["observations"]:
        forged["runtime"]["observations"]["leakage_audit"] = passed
    work = [
        Negative("a fold dropped from the outputs", "incomplete or renamed",
                 as_bytes(result=edit(result, ("outputs",), outputs[:-1] if len(outputs) > 1 else []))),
        Negative("the held-out evidence removed", "no held-out evidence", as_bytes(result=edit(result, ("metrics",), {}))),
        Negative("one sample of a fold left unranked", "rank every fit sample",
                 as_bytes(result=edit(result, ("outputs", 0, "values"), outputs[0]["values"][:-1]))),
        Negative("the samples of a fold reordered", "rank every fit sample",
                 as_bytes(result=edit(result, ("outputs", 0, "sample_ids"), outputs[0]["sample_ids"][::-1]))),
        Negative("the training order changed within a fold (recorded comparison kept)", "recorded fold comparison differs",
                 as_bytes(result=edit(result, ("outputs",), reordered(outputs)))),
        Negative("the training order changed within a fold (honest comparison recorded)",
                 "staged matched rows differ from their archives",
                 as_bytes(result=edit(result, ("outputs",), reordered(outputs))), comparison="recomputed"),
        # A grouped or fold design leaks; a holdout only loses a validation row, which the held-out scores no longer cover.
        Negative("a validation sample trained on, leakage audit forged to pass", "leakage audit|cover each fold's validation rows",
                 as_bytes(result=edit(result, ("outputs",), leaking(outputs)), run=forged)),
        Negative("a validation sample trained on, recorded audit unchanged", "leakage audit|cover each fold's validation rows",
                 as_bytes(result=edit(result, ("outputs",), leaking(outputs)))),
        Negative("another dataset sealed in the archive", "sealed runs hold different datasets|another dataset",
                 as_bytes(dataset=edit(dataset, ("fit", "sample_ids"), dataset["fit"]["sample_ids"][::-1]))),
        Negative("another Methods library digest", "differs from the owner's",
                 as_bytes(run=edit(run, ("runtime", "native_library_sha256"), "0" * 64))),
        Negative("the receipt names another source archive", "another source archive", receipt={"sourceArchiveSha256": "0" * 64}),
        Negative("the receipt declares the Methods wire", "Unsupported archived record", receipt={"wire": METHODS_WIRE}),
        Negative(f"another case's {host.route} archive under this case's receipt (receipt follows the archive)",
                 "archive differs from the receipt run", archive=other_case),
    ]
    if host.language == "rust":
        other = "dynamic" if host.linkage == "linked" else "linked"
        work += [
            Negative(f"the recipe names the {other} linkage", "does not record the",
                     as_bytes(recipe=edit(recipe, ("pipeline", 0, "methods_runtime_linkage"), other))),
            Negative(f"the runtime names the {other} linkage", "does not record the",
                     as_bytes(run=edit(run, ("runtime", "methods_runtime_linkage"), other))),
        ]
        if twin is not None:
            work.append(Negative(f"the {other} archive claimed as the {host.linkage} route (receipt follows the archive)",
                                 "does not record the", archive=twin))
    else:
        source = {**recipe["pipeline"][0]["source_case"], "owner_archive_sha256": "0" * 64}
        work += [
            Negative("the recipe names another source archive", "another source archive",
                     as_bytes(recipe=edit(recipe, ("pipeline", 0, "source_case"), source))),
            Negative("claimed as the R SDK membership-only DAG route", "membership-only DAG route|duplicate run IDs",
                     route_id="r-sdk-dag-cv"),
        ]
    return work


def negatives(args: argparse.Namespace) -> int:
    """Mutate real attached archives and require the stager's per-case gate to refuse each one."""
    stage = args.stage.resolve()
    index = json.loads((stage / "index.json").read_bytes())
    chosen = ([tuple(name.split("/", 1)) for name in args.case] if args.case else
              [("splitters.spxy_g_fold", None), ("splitters.binned_strat_group_kfold", None),
               ("splitters.kennard_stone", None), ("splitters.spxy", "52x8-ratio0.2")])
    if len(chosen) < 2:
        raise SystemExit("negatives need at least two cases: one to mutate and one whose archives are swapped in")
    cases = []
    for identifier, case_id in chosen:
        entry = index[identifier]
        cases.append((identifier, next(c for c in entry["cases"] if case_id is None or c["id"] == case_id),
                      {row["id"]: row for row in entry["scenarios"]}))
    report = []
    for position, (identifier, case, scenarios) in enumerate(cases):
        other_identifier, other_case, _ = cases[(position + 1) % len(cases)]
        for host in HOSTS.values():
            twin = next((other for other in HOSTS.values() if other.language == host.language and other is not host), None)
            folder = stage / identifier / case["id"]
            original = folder / f"{host.route}.n4a"
            # A route that was sealed by the other host, offered under this route's name.
            foreign = next(other for other in HOSTS.values() if other.language != host.language)
            for item in [*mutations(host, members_of(original), folder / f"{twin.route}.n4a" if twin else None,
                                    stage / other_identifier / other_case["id"] / f"{host.route}.n4a"),
                         Negative(f"the {foreign.route} archive (another host and wire) claimed as this route",
                                  "Unsupported archived record", archive=folder / f"{foreign.route}.n4a")]:
                outcome = run_negative(stage, identifier, case, scenarios[case["id"]], host, original, item, args)
                report.append({"case": f"{identifier}/{case['id']}", "route": host.route, **outcome})
                print(f"{outcome['refused']!s:5} {outcome['as_expected']!s:5} {identifier}/{case['id']} {host.route}: {item.name}",
                      flush=True)
    write_json(args.out, {"negatives": report, "total": len(report), "refused": sum(item["refused"] for item in report),
                          "as_expected": sum(item["as_expected"] for item in report),
                          "not_refused": [item for item in report if not item["refused"]],
                          "wrong_reason": [item for item in report if item["refused"] and not item["as_expected"]]})
    print(json.dumps({"total": len(report), "refused": sum(item["refused"] for item in report),
                      "as_expected": sum(item["as_expected"] for item in report)}, indent=2))
    return int(any(not item["refused"] or not item["as_expected"] for item in report))


@contextmanager
def captured_stderr():
    """Capture what child processes write to stderr (Core's reader reports its refusal there, not in the exception)."""
    sys.stderr.flush()
    box: list[str] = []
    with TemporaryFile("w+b") as sink:
        saved = os.dup(2)
        os.dup2(sink.fileno(), 2)
        try:
            yield box
        finally:
            os.dup2(saved, 2)
            os.close(saved)
            sink.seek(0)
            box.append(sink.read().decode("utf-8", "replace"))


def refusal_text(error: Exception, stderr: str) -> str:
    """What refused the mutation: Core's own error lines when its reader process failed, else the harness's message."""
    lines = [line.strip() for line in stderr.splitlines() if "Error:" in line]
    return " ".join(lines) if lines else str(error)


def run_negative(stage: Path, identifier: str, case: dict, scenario: dict, host: FoldHost, original: Path, item: Negative,
                 args: argparse.Namespace) -> dict:
    """Apply one fault to a one-case copy of the stage and run the official per-case gate on it."""
    with TemporaryDirectory(prefix="fold-negative-", dir=args.out.parent) as temp:
        copy_root = Path(temp) / "preview"
        shutil.copytree(stage / identifier / case["id"], copy_root / identifier / case["id"])
        directory = copy_root / identifier / case["id"]
        route = item.route_id or host.route
        target = directory / f"{host.route}.n4a"
        if item.archive is not None:
            shutil.copyfile(item.archive, target)
        elif item.replace:
            reseal(original, target, item.replace)
        receipt = json.loads((directory / RECEIPT).read_bytes())
        owner_outputs = json.loads(zipfile.ZipFile(stage / case["native"]).read("result.json"))["outputs"]
        for row in receipt["case"]["runs"]:
            if row["id"] != host.route:
                continue
            if item.archive is not None or item.replace:
                parts = members_of(target)
                row["runtime"] = parts["run.json"]["runtime"]
                if item.comparison == "recomputed":
                    for check in receipt["case"]["comparisons"]:
                        if check["route"] == host.route:
                            check.update(fold_comparison({"id": route, "role": "binding"}, {"outputs": owner_outputs},
                                                         {"outputs": parts["result.json"]["outputs"],
                                                          "runtime": row["runtime"]}))
            row.update(item.receipt)
            if route != host.route:
                row["id"], row["archive"] = route, f"{case['id']}/{route}.n4a"
                target.rename(directory / f"{route}.n4a")
                for check in receipt["case"]["comparisons"]:
                    if check["route"] == host.route:
                        check["route"] = route
        write_json(directory / RECEIPT, receipt)
        refusal = None
        with captured_stderr() as stderr:
            try:
                verify_staged_matched(copy_root, identifier, case, scenario, args.core_sdk, args.node)
            except Exception as error:  # noqa: BLE001 - any refusal counts; the message must name the fault
                refusal = error
    if refusal is None:
        return {"name": item.name, "refused": False, "as_expected": False, "expected": item.expected, "message": ""}
    message = " ".join(refusal_text(refusal, stderr[0]).split())
    return {"name": item.name, "refused": True, "as_expected": any(part in message for part in item.expected.split("|")),
            "expected": item.expected, "message": message[:400]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("attach", "negatives"))
    parser.add_argument("--core-sdk", required=True, type=Path, help="Core JS entry that reads the .n4a archives")
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--preview", type=Path, help="staged preview that holds the splitters.* cases (attach)")
    parser.add_argument("--lane", type=Path, help="the owner lane that sealed the archives (attach)")
    parser.add_argument("--revision", help="Methods revision the lane ran on (attach)")
    parser.add_argument("--stage", type=Path, help="the preview slice written by attach (negatives)")
    parser.add_argument("--method", action="append", help="only splitters.<method>")
    parser.add_argument("--case", action="append", help="only splitters.<method>/<scenario>")
    args = parser.parse_args()
    if args.mode == "attach" and not (args.preview and args.lane and args.revision):
        parser.error("attach needs --preview, --lane and --revision")
    if args.mode == "negatives" and not args.stage:
        parser.error("negatives needs --stage")
    return {"attach": attach, "negatives": negatives}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
