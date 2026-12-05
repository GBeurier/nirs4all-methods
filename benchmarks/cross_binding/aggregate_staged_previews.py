"""Aggregate already staged SDK previews into one local preview, and audit the result.

``stage_spectral_sdk_preview`` verifies every archive it projects, so a preview it wrote is already checked. Running the stager
again over a larger base re-opens every archive of that base through Core. This tool instead *combines* previews that were each
checked by their own stager run, byte for byte, and refuses to guess:

* A (method, case) pair found in two sources is accepted only as an **extension** (the later preview holds every file of the
  earlier one unchanged, adds rows or archives, and keeps every scientific field) or as an explicitly **adjudicated** replacement
  (``--supersede METHOD/CASE=SOURCE``). Both require the same dataset, recipe and result digests, read from the archive manifests,
  for the primary and the reference archive. Anything else raises: nothing is overwritten by name.
* Cases with different ids stay separate scopes, even when they describe the same scenario.
* The packaged ``runtime/`` comes from one named source; ``verify`` accepts the measured runtimes of every WASM replay archive
  that matches *one of* several packaged runtimes (the stager checks a single one).

``verify`` needs only the standard library: archive manifests are re-hashed, every referenced file must exist, every ``run.json``
that records a revision or library digest must match the candidate, and forbidden strings (an older candidate) must not occur.
``stager-verify`` additionally runs the stager's own Core-based verifiers once over the aggregate.

    merge  --source NAME=DIR ... --runtime-from NAME --out DIR --report FILE [--supersede METHOD/CASE=SOURCE ...]
    verify --preview DIR --revision SHA [--library-sha NAME=SHA ...] [--measured-runtime NAME=DIR ...] [--forbid TEXT ...]
    stager-verify --preview DIR --core-sdk index.js --node NODE
"""

import argparse
import json
import shutil
import sys
import zipfile
from collections import Counter
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

RECEIPT = "comparison-index.json"
IDENTITY_MEMBERS = ("dataset.json", "recipe.json", "result.json")
# Case fields that a richer later staging of the same case may add to (a list may only grow, a scalar may only appear).
ADDITIVE_CASE_KEYS = frozenset({"variantArchives", "cppNative", "cppReference", "wasmReplay", "spectralHostReceipt",
                                "buildConformance", "hostChecks", "libraryArchives"})
# Case fields that must never differ between two stagings of one case, adjudicated or not.
SCIENTIFIC_CASE_KEYS = frozenset({"id", "label", "kind", "language", "comparison", "tolerance", "exploratory", "outputKind",
                                  "native", "reference", "archiveScenario", "orderDifferences", "matchedReceipt",
                                  "reviewedLimit", "directControls"})
# Files a later staging may legitimately rewrite when it adds host rows (they list archives, they are not evidence themselves).
REWRITABLE_FILES = frozenset({"spectral-hosts.json", "prediction-hosts.json"})
# The identity an archive records depends on its host: Python SDK prediction runs record methods_revision /
# methods_library_sha256 (see pipeline_qualification.prediction_runtime_identity), native C++ pipeline runs also library_sha256.
REVISION_FIELDS = ("library_revision", "methods_revision")
LIBRARY_FIELDS = ("native_library_sha256", "methods_library_sha256", "library_sha256")
WASM_RUNTIME_ASSETS = {
    "coreSdkModuleSha256": "core/src/index.js",
    "coreWasmModuleSha256": "core/native/nirs4all_core_wasm_native.js",
    "coreWasmSha256": "core/native/nirs4all_core_wasm_native_bg.wasm",
    "methodsModuleSha256": "methods/index.js",
    "methodsWasmSha256": "methods/n4m.wasm",
}


class ConflictError(ValueError):
    """Two sources disagree about a case and no rule or adjudication admits the later one."""


def dump(value) -> str:
    """The stager's own JSON convention (``pipeline_qualification.write_json``): the sources round-trip byte for byte."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def tree(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): digest(path) for path in sorted(root.rglob("*")) if path.is_file()}


def archive_members(path: Path) -> dict[str, str]:
    """Member digests of an ``.n4a`` container; every member is re-hashed against its manifest."""
    with zipfile.ZipFile(path) as container:
        manifest = json.loads(container.read("manifest.json"))
        members = {}
        for member in manifest["members"]:
            data = container.read(member["path"])
            if len(data) != member["byte_length"] or sha256(data).hexdigest() != member["sha256"]:
                raise ConflictError(f"{path}: member {member['path']} does not match its manifest")
            members[member["path"]] = member["sha256"]
        return members


def identity(root: Path, relative: str) -> dict[str, str | None]:
    members = archive_members(root / relative)
    return {name: members.get(name) for name in IDENTITY_MEMBERS}


class Source:
    def __init__(self, name: str, root: Path):
        self.name, self.root = name, root
        self.index = json.loads((root / "index.json").read_bytes())
        self.receipts: dict[str, dict] = {}
        for method in self.index:
            path = root / method / RECEIPT
            if path.is_file():
                self.receipts[method] = json.loads(path.read_bytes())

    def cases(self):
        for method, entry in self.index.items():
            scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
            identifiers = [case["id"] for case in entry["cases"]]
            if len(scenarios) != len(entry["scenarios"]) or set(scenarios) != set(identifiers) or len(set(identifiers)) != len(identifiers):
                raise ConflictError(f"{self.name}: {method} has inconsistent scenarios and cases")
            for case in entry["cases"]:
                yield method, case, scenarios[case["id"]]

    def receipt_case(self, method: str, identifier: str):
        return next((case for case in self.receipts.get(method, {}).get("cases", []) if case["id"] == identifier), None)


class Choice:
    def __init__(self, source: Source, method: str, case: dict, scenario: dict):
        self.source, self.method, self.case, self.scenario = source, method, case, scenario
        self.receipt = source.receipt_case(method, case["id"])

    @property
    def directory(self) -> Path:
        return self.source.root / self.method / self.case["id"]


def _grows(earlier, later) -> bool:
    if isinstance(earlier, list) and isinstance(later, list):
        return all(item in later for item in earlier)
    return earlier == later


def adjudicate(earlier: Choice, later: Choice, winner: str | None) -> dict:
    """Decide between two stagings of one (method, case). Returns the decision record, or raises ConflictError."""
    label = f"{earlier.method}/{earlier.case['id']}"
    problems: list[str] = []
    ids = {}
    for role in ("native", "reference"):
        ids[role] = (identity(earlier.source.root, earlier.case[role]), identity(later.source.root, later.case[role]))
        if ids[role][0] != ids[role][1]:
            raise ConflictError(f"{label}: the {role} archives of {earlier.source.name} and {later.source.name} disagree on "
                                f"dataset, recipe or result digests: {ids[role]}")
    for key in sorted(SCIENTIFIC_CASE_KEYS):
        if earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    for key in sorted(set(earlier.case) | set(later.case)):
        if key not in SCIENTIFIC_CASE_KEYS | ADDITIVE_CASE_KEYS and earlier.case.get(key) != later.case.get(key):
            problems.append(f"case field {key} differs")
    for key in sorted(ADDITIVE_CASE_KEYS & set(earlier.case)):
        if not _grows(earlier.case[key], later.case.get(key)):
            problems.append(f"case field {key} is not preserved")
    if earlier.scenario.get("comparisonProtocol") != later.scenario.get("comparisonProtocol"):
        problems.append("comparison protocol differs")
    if problems:  # scientific claims are never adjudicated away
        raise ConflictError(f"{label}: {', '.join(problems)}")
    before, after = tree(earlier.directory), tree(later.directory)
    changed = sorted(name for name in before if name in after and before[name] != after[name])
    missing = sorted(name for name in before if name not in after)
    binding_changed = sorted(name for name in changed if Path(name).name not in REWRITABLE_FILES)
    scenario_changed = sorted(key for key in set(earlier.scenario) | set(later.scenario)
                              if key != "variants" and earlier.scenario.get(key) != later.scenario.get(key))
    variants_grow = _grows(earlier.scenario.get("variants", []), later.scenario.get("variants", []))
    extension = not missing and not binding_changed and not scenario_changed and variants_grow
    record = {"method": earlier.method, "case": earlier.case["id"], "earlier": earlier.source.name, "later": later.source.name,
              "identity_sha256": {role: ids[role][0] for role in ids}, "files_changed": changed, "files_missing_in_later": missing,
              "files_added": sorted(name for name in after if name not in before), "scenario_fields_changed": scenario_changed,
              "identical": before == after and earlier.case == later.case and earlier.scenario == later.scenario}
    if record["identical"]:
        return {**record, "decision": "identical", "kept": later.source.name}
    if extension:
        return {**record, "decision": "extension", "kept": later.source.name}
    if winner is None:
        raise ConflictError(f"{label}: competing provenance between {earlier.source.name} and {later.source.name} "
                            f"(changed {binding_changed or 'rows'}, scenario fields {scenario_changed}, missing {missing}); "
                            f"decide explicitly with --supersede {earlier.method}/{earlier.case['id']}=SOURCE")
    if winner not in (earlier.source.name, later.source.name):
        raise ConflictError(f"{label}: --supersede names {winner}, which is neither {earlier.source.name} nor {later.source.name}")
    return {**record, "decision": "adjudicated", "kept": winner, "differences": {"binding_files": binding_changed}}


def merge(sources: list[Source], runtime_from: str, out: Path, supersede: dict[str, str],
          sums: dict[str, dict[str, str]]) -> tuple[dict, dict]:
    if out.exists():
        raise FileExistsError(out)
    chosen: dict[tuple[str, str], Choice] = {}
    names: dict[str, str] = {}
    decisions = []
    for source in sources:
        for method, case, scenario in source.cases():
            if names.setdefault(method, source.index[method]["name"]) != source.index[method]["name"]:
                raise ConflictError(f"{method}: sources disagree on the method name")
            new = Choice(source, method, case, scenario)
            key = (method, case["id"])
            if key not in chosen:
                chosen[key] = new
                continue
            decision = adjudicate(chosen[key], new, supersede.get(f"{method}/{case['id']}"))
            decisions.append(decision)
            if decision["kept"] == new.source.name:
                chosen[key] = new
    unused = set(supersede) - {f"{d['method']}/{d['case']}" for d in decisions if d["decision"] == "adjudicated"}
    if unused:
        raise ConflictError(f"--supersede names pairs that were not adjudicated: {sorted(unused)}")
    by_name = {source.name: source for source in sources}
    mismatched = {}
    for source_name, listing in sums.items():
        root = by_name[source_name].root
        for relative, expected in listing.items():
            if not (root / relative).is_file() or digest(root / relative) != expected:
                mismatched.setdefault(source_name, []).append(relative)
    if mismatched:
        raise ConflictError(f"source files disagree with their recorded checksums: { {k: v[:5] for k, v in mismatched.items()} }")
    runtime = by_name[runtime_from].root / "runtime"
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        raise FileExistsError(partial)
    partial.mkdir(parents=True)
    index: dict[str, dict] = {}
    lineage: dict[str, dict] = {}
    for (method, identifier), choice in chosen.items():
        entry = index.setdefault(method, {"name": names[method], "scenarios": [], "cases": []})
        entry["scenarios"].append(choice.scenario)
        entry["cases"].append(choice.case)
        target = partial / method / identifier
        shutil.copytree(choice.directory, target, copy_function=shutil.copyfile)
        for relative, value in tree(target).items():
            lineage[f"{method}/{identifier}/{relative}"] = {"sha256": value, "source": choice.source.name}
    for method, entry in index.items():
        receipts = [chosen[(method, case["id"])].receipt for case in entry["cases"]]
        if any(receipts):
            if not all(receipts):
                raise ConflictError(f"{method}: some cases have a comparison receipt and some do not")
            head = next(chosen[(method, case["id"])].source.receipts[method] for case in entry["cases"])
            (partial / method / RECEIPT).write_text(dump({**head, "cases": receipts}), encoding="utf-8")
    shutil.copytree(runtime, partial / "runtime", copy_function=shutil.copyfile)
    (partial / "index.json").write_text(dump(index), encoding="utf-8")
    lineage_files = {name: lineage[name] for name in sorted(lineage)}
    for name, value in tree(partial).items():
        if name not in lineage_files and not name.startswith("runtime/") and not name.endswith(RECEIPT) and name != "index.json":
            raise ConflictError(f"{name}: not a file of any chosen case")
    partial.rename(out)
    totals = Counter(source.name for source in (choice.source for choice in chosen.values()))
    return {
        "sources": [{"name": s.name, "root": str(s.root), "index_sha256": digest(s.root / "index.json"),
                     "methods": len(s.index), "cases": sum(len(e["cases"]) for e in s.index.values()),
                     "checksummed_files_verified": len(sums.get(s.name, {}))} for s in sources],
        "runtime_from": runtime_from,
        "aggregate": {"methods": len(index), "cases": sum(len(e["cases"]) for e in index.values()),
                      "cases_by_source": dict(sorted(totals.items())), "index_sha256": digest(out / "index.json")},
        "decisions": {kind: sum(1 for d in decisions if d["decision"] == kind) for kind in ("identical", "extension", "adjudicated")},
        "overlaps": decisions,
        "lineage_files": len(lineage_files),
    }, lineage_files


def referenced_paths(value, method: str):
    if isinstance(value, str):
        if value.startswith(method + "/"):
            yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from referenced_paths(item, method)
    elif isinstance(value, list):
        for item in value:
            yield from referenced_paths(item, method)


def runtime_sets(measured: dict[str, Path]) -> dict[str, dict[str, str]]:
    return {name: {key: digest(root / asset) for key, asset in WASM_RUNTIME_ASSETS.items()} for name, root in measured.items()}


def verify(preview: Path, revision: str, library_shas: dict[str, str], measured: dict[str, Path], forbid: list[str],
           lineage: dict | None) -> dict:
    index = json.loads((preview / "index.json").read_bytes())
    problems: list[str] = []
    archives: Counter = Counter()
    revisions: Counter = Counter()
    libraries: Counter = Counter()
    forbidden: Counter = Counter()
    wasm: Counter = Counter()
    unidentified: Counter = Counter()
    runtimes = runtime_sets(measured)
    known_libraries = {value: name for name, value in library_shas.items()}
    scopes = Counter()
    wasm_paths: set[str] = set()
    seen: set[str] = set()
    for method, entry in index.items():
        scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
        if set(scenarios) != {case["id"] for case in entry["cases"]} or len(scenarios) != len(entry["cases"]):
            problems.append(f"{method}: scenarios and cases disagree")
        for case in entry["cases"]:
            scopes[(case.get("kind") or "prediction", scenarios[case["id"]].get("comparisonProtocol"))] += 1
            for relative in referenced_paths(case, method):
                if not (preview / relative).is_file():
                    problems.append(f"{method}/{case['id']}: missing {relative}")
            if case.get("language") == "JavaScript":
                wasm_paths.add(case["native"])
            if "wasmReplay" in case:
                wasm_paths.add(case["wasmReplay"])
        listed = {case["id"] for case in entry["cases"]}
        for child in sorted((preview / method).iterdir()):
            if child.is_dir() and child.name not in listed:
                problems.append(f"{method}/{child.name}: directory of no indexed case")
    for path in sorted(preview.rglob("*.n4a")):
        relative = path.relative_to(preview).as_posix()
        if relative.startswith("runtime/"):
            continue
        seen.add(relative)
        try:
            members = archive_members(path)
            with zipfile.ZipFile(path) as container:
                run = json.loads(container.read("run.json")) if "run.json" in members else {}
        except (ConflictError, zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
            problems.append(f"{relative}: {error}")
            continue
        runtime = run.get("runtime", {})
        archives[(run.get("mode"), run.get("role"))] += 1
        recorded_revisions = {key: runtime[key] for key in REVISION_FIELDS if runtime.get(key)}
        recorded_libraries = {key: runtime[key] for key in LIBRARY_FIELDS if runtime.get(key)}
        if not recorded_revisions and not recorded_libraries:
            unidentified[f"{run.get('mode')}/{run.get('role')}/{runtime.get('sdk')}"] += 1
        for key, recorded in recorded_revisions.items():
            revisions[recorded] += 1
            if recorded != revision:
                problems.append(f"{relative}: {key} {recorded} is not the candidate")
        for key, library in recorded_libraries.items():
            libraries[known_libraries.get(library, "UNKNOWN")] += 1
            if library_shas and library not in known_libraries:
                problems.append(f"{relative}: {key} {library} is not a declared build of the candidate")
        text = json.dumps(run)
        for needle in forbid:
            if needle in text:
                forbidden[needle] += 1
                problems.append(f"{relative}: records forbidden text {needle[:12]}")
        if relative in wasm_paths:
            matches = [name for name, assets in runtimes.items() if all(runtime.get(key) == value for key, value in assets.items())]
            if not matches:
                problems.append(f"{relative}: matches none of the packaged measured runtimes")
            wasm[matches[0] if matches else "none"] += 1
    missing_wasm = sorted(path for path in wasm_paths if not (preview / path).is_file())
    problems += [f"{path}: WASM archive missing" for path in missing_wasm]
    lineage_checked = 0
    if lineage is not None:
        actual = tree(preview)
        for relative, record in lineage.items():
            lineage_checked += 1
            if actual.get(relative) != record["sha256"]:
                problems.append(f"{relative}: differs from the merge lineage")
    return {"preview": str(preview), "methods": len(index), "cases": sum(len(e["cases"]) for e in index.values()),
            "scopes_by_kind_protocol": {f"{kind}|{protocol}": count for (kind, protocol), count in sorted(scopes.items(), key=str)},
            "archives_by_mode_role": {f"{mode}/{role}": count for (mode, role), count in sorted(archives.items(), key=str)},
            "archives": sum(archives.values()), "archives_recording_revision": dict(revisions),
            "archives_recording_library": dict(libraries), "archives_recording_no_n4m_identity": dict(unidentified),
            "wasm_archives_by_measured_runtime": dict(wasm),
            "forbidden_hits": dict(forbidden), "lineage_files_checked": lineage_checked, "problems": problems,
            "ok": not problems}


def stager_verify(preview: Path, core_sdk: Path, node: str) -> dict:
    """Run the stager's own Core-based verifiers once over the aggregate (single measured runtime check excluded)."""
    from concurrent.futures import ThreadPoolExecutor

    from benchmarks.cross_binding import stage_spectral_sdk_preview as stager

    catalog = json.loads((preview / "index.json").read_bytes())
    before = deepcopy(catalog)
    with ThreadPoolExecutor(max_workers=4) as executor:
        stager.verify_preview_results(preview, catalog, core_sdk, node, executor)
    stager.verify_sdk_numerical_limits(preview, catalog, core_sdk, node)
    return {"cases": sum(len(e["cases"]) for e in catalog.values()), "index_unchanged_by_verifiers": catalog == before}


def _pairs(values: list[str], what: str) -> dict[str, str]:
    result = {}
    for value in values or []:
        name, _, rest = value.partition("=")
        if not name or not rest:
            raise SystemExit(f"{what} wants NAME=VALUE, got {value!r}")
        if name in result:
            raise SystemExit(f"{what} {name} given twice")
        result[name] = rest
    return result


def read_sums(spec: str) -> dict[str, str]:
    """``FILE:PREFIX``: sha256sum lines whose path starts with PREFIX; returned relative to the preview (PREFIX stripped)."""
    file, _, prefix = spec.rpartition(":")
    listing = {}
    for line in Path(file).read_text(encoding="utf-8").splitlines():
        value, _, name = line.partition("  ")
        name = name.removeprefix("./")
        if name.startswith(prefix):
            listing[name.removeprefix(prefix)] = value
    return listing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    merging = commands.add_parser("merge")
    merging.add_argument("--source", action="append", default=[], help="NAME=DIR, in increasing priority")
    merging.add_argument("--runtime-from", required=True)
    merging.add_argument("--supersede", action="append", default=[], help="METHOD/CASE=SOURCE")
    merging.add_argument("--sums", action="append", default=[], help="NAME=FILE:PREFIX recorded sha256sum lines of a source preview")
    merging.add_argument("--out", type=Path, required=True)
    merging.add_argument("--report", type=Path, required=True)
    merging.add_argument("--lineage", type=Path, required=True)
    checking = commands.add_parser("verify")
    checking.add_argument("--preview", type=Path, required=True)
    checking.add_argument("--revision", required=True)
    checking.add_argument("--library-sha", action="append", default=[], help="NAME=SHA256 of a declared libn4m build")
    checking.add_argument("--measured-runtime", action="append", default=[], help="NAME=DIR holding core/ and methods/")
    checking.add_argument("--forbid", action="append", default=[])
    checking.add_argument("--lineage", type=Path)
    checking.add_argument("--report", type=Path, required=True)
    staging = commands.add_parser("stager-verify")
    staging.add_argument("--preview", type=Path, required=True)
    staging.add_argument("--core-sdk", type=Path, required=True)
    staging.add_argument("--node", default="node")
    staging.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "merge":
        paths = _pairs(args.source, "--source")
        sources = [Source(name, Path(path)) for name, path in paths.items()]
        if args.runtime_from not in paths:
            raise SystemExit("--runtime-from must name a --source")
        sums = {name: read_sums(spec) for name, spec in _pairs(args.sums, "--sums").items()}
        report, lineage = merge(sources, args.runtime_from, args.out, _pairs(args.supersede, "--supersede"), sums)
        args.report.write_text(dump(report), encoding="utf-8")
        args.lineage.write_text(dump(lineage), encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("aggregate", "decisions")}, indent=1))
        return 0
    if args.command == "verify":
        lineage = json.loads(args.lineage.read_bytes()) if args.lineage else None
        report = verify(args.preview, args.revision, _pairs(args.library_sha, "--library-sha"),
                        {name: Path(path) for name, path in _pairs(args.measured_runtime, "--measured-runtime").items()},
                        args.forbid, lineage)
    else:
        report = stager_verify(args.preview, args.core_sdk, args.node)
    args.report.write_text(dump(report), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "problems"}, indent=1))
    for problem in report.get("problems", [])[:30]:
        print("PROBLEM", problem, file=sys.stderr)
    return 0 if report.get("ok", report.get("index_unchanged_by_verifiers", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
