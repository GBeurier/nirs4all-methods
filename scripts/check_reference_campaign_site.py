#!/usr/bin/env python3
"""Verify the reviewed campaign report in a clean Sphinx publication build."""

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def check(site: Path, expected_digest: str) -> None:
    page = site / "benchmarks/local-qualification-1-6-1.html"
    markup = page.read_text(encoding="utf-8")
    downloads = {}
    for filename in (
        "reference-campaign-measurements.csv",
        "reference-campaign-summary.json",
    ):
        [artifact] = (site / "_downloads").glob(f"*/{filename}")
        href = "../" + artifact.relative_to(site).as_posix()
        if f'href="{href}"' not in markup:
            raise ValueError(f"{page.name} does not link to {filename}")
        downloads[filename] = artifact
    measurements = downloads["reference-campaign-measurements.csv"]
    if hashlib.sha256(measurements.read_bytes()).hexdigest() != expected_digest:
        raise ValueError("The published measurements differ from the approved digest")
    summary = json.loads(downloads["reference-campaign-summary.json"].read_bytes())
    method_rows = defaultdict(list)
    with measurements.open(newline="", encoding="utf-8") as stream:
        count = 0
        for count, row in enumerate(csv.DictReader(stream), start=1):
            if (
                not re.fullmatch(r"[a-f0-9]{64}", row["fixture_sha256"])
                or not row["left"]
                or not row["right"]
                or not row["delta"]
                or not math.isfinite(float(row["delta"]))
                or not all(
                    math.isfinite(float(row[k])) and float(row[k]) >= 0
                    for k in ("left_ms", "right_ms")
                )
            ):
                raise ValueError(
                    f"Measurement {count} is missing fixture, operand, delta or timing data"
                )
            method_rows[row.pop("method")].append(row)
    if not count or count != summary["measurement_rows"]:
        raise ValueError(
            "The published CSV row count does not match the coverage summary"
        )
    static = site / "_static"
    matrix = (site / "validation.html").read_text(encoding="utf-8")
    details = re.findall(
        r'data-measurements="_static/reference-campaign/([^"/]+)\.json"', matrix
    )
    if len(details) != len(method_rows) or set(details) != method_rows.keys():
        raise ValueError(
            "The published validation matrix does not cover every measured method exactly once"
        )
    for method, rows in method_rows.items():
        if (
            json.loads((static / "reference-campaign" / f"{method}.json").read_bytes())
            != rows
        ):
            raise ValueError(
                f"The published matrix measurements differ from the approved CSV for {method}"
            )
    for pattern in (
        "*.n4a",
        "*.n4a.gz",
        "sdk-release-matrix-v1.json",
        "sdk-pipeline-site-v1.json",
    ):
        if next(static.rglob(pattern), None) is not None:
            raise ValueError(
                f"Run archives or release qualification metadata found in the report build: {pattern}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    check(args.site, args.sha256)


if __name__ == "__main__":
    main()
