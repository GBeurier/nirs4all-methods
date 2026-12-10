#!/usr/bin/env python3
"""Verify the completed CI runs for an exact release candidate before tagging."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Callable
from typing import Any

REQUIRED_CHECKS = {
    "catalog-validate.yml": ("validate",),
    "cross-binding-parity.yml": (
        "harness-and-python-smoke",
        "js-wasm",
        "octave-mex",
        "r-binding",
    ),
    "abi-check.yml": ("linux", "macos", "windows"),
    "version-sync.yml": ("manifest version consistency",),
    "parity-gate.yml": ("contracts", "fixture-determinism"),
    "docs.yml": ("build",),
    "nightly-parity.yml": ("full-registry-sweep", "release-evidence-check"),
    "rust-binding.yml": (
        "rust-windows-ci-contract",
        "rust-msrv",
        *(
            f"rust-sanitized-libn4m ({kind})"
            for kind in ("asan", "ubsan", "asan_ubsan")
        ),
        *(
            f"rust-c-abi ({platform})"
            for platform in ("ubuntu-latest", "macos-latest", "windows-2022")
        ),
    ),
    "ci.yml": (
        "python package smoke / nirs4all-methods",
        *(
            f"cpp / {profile}"
            for profile in (
                "linux-gcc12-release",
                "linux-gcc12-debug",
                "linux-gcc13-release",
                "linux-clang16-release",
                "linux-clang16-debug",
                "macos-clang-release",
                "macos-clang-debug",
                "macos-universal2",
                "windows-msvc-release",
                "windows-msvc-debug",
                "windows-mingw-release",
            )
        ),
    ),
    "sanitizers.yml": tuple(
        f"asan-ubsan-tsan ({kind})" for kind in ("asan", "ubsan", "tsan", "asan_ubsan")
    ),
}


def failures_for(
    repo: str, sha: str, api: Callable[[str], dict[str, Any]]
) -> list[str]:
    """Collect missing, unsuccessful or incomplete exact-SHA check runs."""
    failures: list[str] = []
    for workflow, required_jobs in REQUIRED_CHECKS.items():
        path = f"repos/{repo}/actions/workflows/{workflow}/runs"
        runs = api(f"{path}?head_sha={sha}&event=push&per_page=100")["workflow_runs"]
        candidates = [
            run
            for run in runs
            if run["head_sha"] == sha
            and (run["head_branch"] == "main" or run["head_branch"].startswith("rc/"))
        ]
        if not candidates:
            failures.append(f"{workflow}: missing push run on main or rc/* at {sha}")
            continue

        runs_by_recency = sorted(candidates, key=lambda row: row["id"], reverse=True)
        run = runs_by_recency[0]
        # Main can repeat a gate already completed for this exact RC revision.
        if run["head_branch"] == "main" and len(runs_by_recency) > 1:
            previous = runs_by_recency[1]
            if previous["head_branch"].startswith("rc/") and previous["status"] == "completed":
                if run["status"] != "completed":
                    run = previous
                elif run["conclusion"] == "cancelled" and previous["conclusion"] == "success":
                    jobs = api(f"repos/{repo}/actions/runs/{run['id']}/jobs?filter=latest&per_page=100")["jobs"]
                    incomplete = {None, "success", "skipped", "cancelled", "neutral"}
                    if all(job["conclusion"] in incomplete for job in jobs):
                        run = previous
        if run["status"] != "completed" or run["conclusion"] != "success":
            state = run["conclusion"] or run["status"]
            failures.append(f"{workflow}: {state} ({run['html_url']})")
            continue

        jobs_path = f"repos/{repo}/actions/runs/{run['id']}/jobs"
        jobs_url = f"{jobs_path}?filter=latest&per_page=100"
        job_rows = api(jobs_url)["jobs"]
        jobs = {job["name"]: job["conclusion"] for job in job_rows}
        if not jobs:
            failures.append(f"{workflow}: successful run contains no jobs")
            continue
        optional = {"docs.yml": {"deploy"}, "sanitizers.yml": {"n4mm-fuzz"}}
        required = set(required_jobs) | (jobs.keys() - optional.get(workflow, set()))
        for job in sorted(required):
            if jobs.get(job) != "success":
                failures.append(f"{workflow} / {job}: {jobs.get(job) or 'missing'}")
        print(f"{workflow}: {run['html_url']}")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="GitHub OWNER/REPO")
    parser.add_argument("--sha", required=True, help="full reviewed commit SHA")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+", args.repo):
        parser.error("--repo requires OWNER/REPO")
    if not re.fullmatch(r"[0-9a-f]{40}", args.sha):
        parser.error("--sha requires a 40-character lowercase commit SHA")

    def github_api(path: str) -> dict[str, Any]:
        return json.loads(subprocess.check_output(["gh", "api", path], text=True))

    try:
        failures = failures_for(args.repo, args.sha, github_api)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Release preflight could not read checks: {error}")
        return 1
    for failure in failures:
        print(f"FAIL: {failure}")
    if failures:
        return 1
    print(f"PASS: required checks succeeded for {args.repo}@{args.sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
