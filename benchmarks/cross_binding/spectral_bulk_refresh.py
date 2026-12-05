# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Batch helpers for refreshing the broad spectral SDK cohorts on a new numerical candidate.

The numerical work stays in the existing official runners (``run_transform_qualification``,
``replay_transform_builds``, the per-host archived-transform runners and
``stage_spectral_sdk_preview``). This module only does the bookkeeping around them and never
computes or edits a result:

``sources``  link the cohort method directories into numbered stager roots. The stager takes
             one comparison index per method and root, so a method that several cohort profiles
             share lands in successive roots. Optionally refuse a refresh whose synthetic design
             (case identifiers per method) differs from a previous candidate's cohorts, and keep
             out methods owned by another lane.
``report``   count what a staged preview holds (cases, methods, variant rows per route and status).
``audit``    read the run record of every sealed archive of a staged preview and require the exact
             candidate: library revision, library digest (portable build or one of the declared CPU
             builds) and, where recorded, the SDK identity. Anything older or different is listed and
             the command fails, so a result of the previous candidate cannot be staged unnoticed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

# Profile directory names of the previous candidate's cohort root that differ from the profile
# option of ``run_transform_qualification`` (it kept the reviewed re-run next to a failed one).
PREVIOUS_PROFILE_NAMES = {
    "live-spectral-witnesses": "live-spectral-witnesses-verified",
    "splice-slope": "splice-slope-verified",
}
# Comparison index of a cohort profile sits at most this deep below the profile directory
# (icoshift-short-tail keeps two sub-cohorts, the resampler profile has the index at its root).
MAX_INDEX_DEPTH = 3


def path_key(method_id: str) -> str:
    """Directory name of a method in a staged preview (same rule as pipeline_qualification)."""
    from benchmarks.cross_binding.pipeline_qualification import path_key as key

    return key(method_id)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cohort_indexes(root: Path) -> list[tuple[str, Path]]:
    """(cohort label, directory holding comparison-index.json) for every method of every profile.

    The label is the directory path below ``root`` without the method's own folder, so the two
    sub-cohorts of ``icoshift-short-tail`` (``exploratory``, ``matched``) stay distinct.
    """
    found = []
    for profile in sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")):
        for dirpath, dirnames, filenames in os.walk(profile, followlinks=False):
            directory = Path(dirpath)
            depth = len(directory.relative_to(profile).parts)
            if "comparison-index.json" in filenames:
                parts = directory.relative_to(root).parts
                if parts[-1] == path_key(read_index(directory)["method_id"]):
                    parts = parts[:-1]
                found.append(("/".join(parts), directory))
                dirnames[:] = []  # a method directory holds its case folders, never another index
            elif depth >= MAX_INDEX_DEPTH:
                dirnames[:] = []
    return found


def read_index(directory: Path) -> dict:
    return json.loads((directory / "comparison-index.json").read_bytes())


def case_ids(index: dict) -> list[str]:
    return [case["id"] for case in index["cases"]]


def previous_design(previous: Path | None) -> dict[tuple[str, str], list[str]]:
    """(profile option name, method) -> case ids of the previous candidate's cohort root."""
    if previous is None:
        return {}
    wanted = {}
    reverse = {value: key for key, value in PREVIOUS_PROFILE_NAMES.items()}
    for label, directory in cohort_indexes(previous):
        head, _, tail = label.partition("/")
        label = reverse.get(head, head) + ("/" + tail if tail else "")
        wanted[(label, read_index(directory)["method_id"])] = case_ids(read_index(directory))
    return wanted


def build_sources(cohorts: Path, out: Path, exclude: set[str], previous: Path | None) -> dict:
    if out.exists():
        raise FileExistsError(out)
    design = previous_design(previous)
    roots: list[set[str]] = []
    entries, design_differences, excluded = [], [], []
    seen: set[tuple[str, str]] = set()
    for profile, directory in cohort_indexes(cohorts):
        index = read_index(directory)
        method = index["method_id"]
        ids = case_ids(index)
        if method in exclude:
            excluded.append({"profile": profile, "method": method, "cases": ids})
            continue
        if (profile, method) in seen:
            raise ValueError(f"{profile}/{method}: two indexes for one profile and method")
        seen.add((profile, method))
        if design:
            before = design.get((profile, method))
            if before is None:
                design_differences.append({"profile": profile, "method": method, "difference": "not in previous cohorts"})
            elif sorted(before) != sorted(ids):
                design_differences.append({
                    "profile": profile, "method": method, "difference": "case identifiers differ",
                    "only_previous": sorted(set(before) - set(ids)), "only_current": sorted(set(ids) - set(before)),
                })
        for number, used in enumerate(roots):
            if method not in used:
                used.add(method)
                break
        else:
            number = len(roots)
            roots.append({method})
        link = out / f"{number:03d}" / path_key(method)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(directory.resolve())
        entries.append({
            "root": f"{number:03d}", "profile": profile, "method": method, "cases": ids,
            "source": str(directory.resolve()), "comparison_index_sha256": sha256_file(directory / "comparison-index.json"),
        })
    missing = sorted(key for key in design if key not in seen and key[1] not in exclude)
    manifest = {
        "schema": "spectral-bulk-sources-v1", "cohorts": str(cohorts.resolve()),
        "previous": None if previous is None else str(previous.resolve()),
        "roots": len(roots), "methods": len({entry["method"] for entry in entries}),
        "cases": sum(len(entry["cases"]) for entry in entries),
        "excluded_methods": sorted(exclude), "excluded": excluded,
        "design_differences": design_differences,
        "previous_design_not_rerun": [{"profile": profile, "method": method} for profile, method in missing],
        "entries": entries,
    }
    (out / "sources-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def staged_counts(preview: Path) -> dict:
    """Cases, methods, host rows (by route or build name, with their native check) and C++ pipeline rows."""
    index = json.loads((preview / "index.json").read_bytes())
    cases, statuses = Counter(), Counter()
    methods, cpp = set(), Counter()
    rows = defaultdict(Counter)
    archives = Counter()
    for method, entry in index.items():
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        for case in entry["cases"]:
            if case.get("kind") != "spectra":
                continue
            cases[method] += 1
            methods.add(method)
            statuses[scenarios[case["id"]]["status"]] += 1
            for key in ("cppNative", "cppReference"):
                if case.get(key):
                    cpp[key] += 1
            for row in scenarios[case["id"]].get("variants", ()):
                rows[row.get("bindingRoute") or row.get("name", "?")][f"{row.get('status')}/{row.get('nativeCheck')}"] += 1
            archives["variant_archives"] += len(case.get("variantArchives", ()))
    return {
        "spectra_cases": sum(cases.values()), "spectra_methods": len(methods),
        "primary_status": dict(sorted(statuses.items())), "cpp_pipeline_rows": dict(cpp),
        "host_rows_by_route_or_build": {key: dict(value) for key, value in sorted(rows.items())},
        **archives,
    }


def audit_archives(preview: Path, revision: str, library_shas: dict[str, str], sdk_commit: str | None) -> dict:
    """Count sealed archives by (mode, role, route) and list every one that is not the exact candidate."""
    allowed = set(library_shas.values())
    by_kind, wrong, unrecorded = Counter(), [], Counter()
    total = 0
    for path in sorted(preview.rglob("*.n4a")):
        total += 1
        with zipfile.ZipFile(path) as archive:
            run = json.loads(archive.read("run.json"))
        runtime = run.get("runtime", {})
        kind = f"{run.get('mode')}/{run.get('role')}/{runtime.get('build_profile') or run.get('route') or '-'}"
        by_kind[kind] += 1
        problems = []
        if "library_revision" in runtime and runtime["library_revision"] != revision:
            problems.append(f"library_revision {runtime['library_revision']}")
        elif "library_revision" not in runtime:
            unrecorded["library_revision"] += 1
        if "native_library_sha256" in runtime and runtime["native_library_sha256"] not in allowed:
            problems.append(f"native_library_sha256 {runtime['native_library_sha256']}")
        if sdk_commit and runtime.get("sdk_git_commit") not in (None, sdk_commit):
            problems.append(f"sdk_git_commit {runtime['sdk_git_commit']}")
        if runtime.get("qualification_source_dirty") or runtime.get("sdk_source_dirty"):
            problems.append("dirty source")
        if problems:
            wrong.append({"archive": str(path.relative_to(preview)), "problems": problems})
    return {"archives": total, "by_mode_role_build": dict(sorted(by_kind.items())),
            "archives_without_library_revision": dict(unrecorded), "not_the_exact_candidate": wrong}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sources = commands.add_parser("sources", help="link cohort methods into numbered stager roots")
    sources.add_argument("--cohorts", type=Path, required=True)
    sources.add_argument("--out", type=Path, required=True)
    sources.add_argument("--exclude-method", action="append", default=[], help="method owned by another lane")
    sources.add_argument("--previous-cohorts", type=Path, help="previous candidate's cohort root (design check)")
    sources.add_argument("--allow-design-difference", action="store_true")
    report = commands.add_parser("report", help="count a staged preview")
    report.add_argument("--preview", type=Path, required=True)
    audit = commands.add_parser("audit", help="require the exact candidate in every sealed archive")
    audit.add_argument("--preview", type=Path, required=True)
    audit.add_argument("--revision", required=True)
    audit.add_argument("--library-sha", action="append", required=True, metavar="BUILD=SHA256")
    audit.add_argument("--sdk-commit")
    args = parser.parse_args(argv)
    if args.command == "audit":
        shas = dict(item.split("=", 1) for item in args.library_sha)
        result = audit_archives(args.preview, args.revision, shas, args.sdk_commit)
        print(json.dumps(result, indent=2))
        return 1 if result["not_the_exact_candidate"] else 0
    if args.command == "sources":
        manifest = build_sources(args.cohorts, args.out, set(args.exclude_method), args.previous_cohorts)
        print(json.dumps({key: value for key, value in manifest.items() if key not in {"entries", "excluded"}}, indent=2))
        if manifest["design_differences"] and not args.allow_design_difference:
            print("the synthetic design differs from the previous candidate's cohorts", file=sys.stderr)
            return 1
        return 0
    print(json.dumps(staged_counts(args.preview), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
