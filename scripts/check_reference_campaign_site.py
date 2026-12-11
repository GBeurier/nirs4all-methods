#!/usr/bin/env python3
"""Verify the reviewed measurements and their projection in the Sphinx publication."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

SCHEMA = "nirs4all-methods.anchored-campaign.v1"


def check(site: Path, expected_digest: str) -> None:
    static = site / "_static"
    report = static / "anchored-campaign" / "measurements.json.gz"
    payload = report.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError("The published measurements differ from the approved digest")
    data = json.loads(gzip.decompress(payload))
    if data["schema"] != SCHEMA:
        raise ValueError("The published measurement schema differs from the campaign")
    matrix = (site / "validation.html").read_text(encoding="utf-8")
    methods = re.findall(r'<tr data-status="([^"]+)" data-method="([^"]+)"', matrix)
    if not methods or len({method for _, method in methods}) != len(methods):
        raise ValueError("The published matrix must list each catalog method once")
    scoped_methods = {scope["method"] for scope in data["scopes"]}
    if scoped_methods != {method for _, method in methods}:
        raise ValueError(
            "The published matrix and measured report cover different methods"
        )
    pending = [
        method for status, method in methods if status not in {"pass", "warning"}
    ]
    if pending:
        raise ValueError(f"Incomplete campaign methods: {', '.join(pending)}")
    warnings = {method for status, method in methods if status == "warning"}
    if warnings != {"preprocessing.baselines.airpls", "preprocessing.baselines.beads"}:
        raise ValueError("The matrix differs from the two reviewed numerical warnings")
    expected = Counter()
    for scope in data["scopes"]:
        key = scope["method"], scope["scenario"], scope["fixture_sha256"]
        for row in scope["comparisons"]:
            expected[(*key, row["mode"], row["status"], row["metric"])] += 1
    actual = Counter()
    for method in scoped_methods:
        details = json.loads(
            (static / "anchored-campaign" / f"{method}.json").read_bytes()
        )
        if details["method"]["id"] != method:
            raise ValueError(
                f"The details page uses another method's measurements: {method}"
            )
        for row in details["rows"]:
            key = (
                method,
                row["fixture"],
                row["fixture_sha256"],
                row["mode"],
                row["status"],
                row["metric"],
            )
            actual[key] += 1
    if actual != expected:
        raise ValueError("The published details differ from the approved comparisons")
    for pattern in (
        "*.n4a",
        "*.n4a.gz",
        "sdk-release-matrix-v1.json",
        "sdk-pipeline-site-v1.json",
    ):
        if next(static.rglob(pattern), None) is not None:
            raise ValueError(
                f"Historical run artifacts found in the publication: {pattern}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    check(args.site, args.sha256)


if __name__ == "__main__":
    main()
