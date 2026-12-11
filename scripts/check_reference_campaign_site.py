#!/usr/bin/env python3
"""Verify the reviewed measurements and their projection in the Sphinx publication."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from statistics import geometric_mean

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
    if data.get("validation_policy") != "nirs4all-methods.output-budgets.v1":
        raise ValueError(
            "The published campaign must attest the active numerical policy"
        )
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
        method
        for status, method in methods
        if status not in {"pass", "warning", "fail"}
    ]
    if pending:
        raise ValueError(f"Incomplete campaign methods: {', '.join(pending)}")
    expected = Counter()
    statuses = {method: set() for method in scoped_methods}
    for scope in data["scopes"]:
        key = scope["method"], scope["scenario"], scope["fixture_sha256"]
        for row in scope["comparisons"]:
            check = row["validation"]
            status = row["status"]
            if status in {"pass", "fail"} and check["within_budget"] != (
                status == "pass"
            ):
                raise ValueError(f"Incorrect numerical verdict for {key}")
            if check["rule"] == "absolute-relative":
                score = check["score"]
                if check["within_budget"] != (score is not None and 0 <= score <= 1):
                    raise ValueError(f"Incorrect error-to-budget score for {key}")
            statuses[scope["method"]].add(status)
            expected[
                (
                    *key,
                    row["mode"],
                    row["left"],
                    row["right"],
                    row["status"],
                    row["metric"],
                    json.dumps(check, sort_keys=True),
                )
            ] += 1
    for status, method in methods:
        expected_status = next(
            (state for state in ("fail", "warning") if state in statuses[method]),
            "pass",
        )
        if status != expected_status:
            raise ValueError(f"The matrix hides a numerical verdict for {method}")
    actual = Counter()
    for method in scoped_methods:
        details = json.loads(
            (static / "anchored-campaign" / f"{method}.json").read_bytes()
        )
        if details["method"]["id"] != method:
            raise ValueError(
                f"The details page uses another method's measurements: {method}"
            )
        sdk_references = {
            row["fixture"]
            for row in details["rows"]
            if row["mode"] == "sdk" and row["relation"] == "reference"
        }
        pairs = details["sdk_timing_pairs"]
        if Counter(pair["fixture"] for pair in pairs) != Counter(sdk_references):
            raise ValueError(f"Incomplete paired SDK timing coverage for {method}")
        ratios = [pair["reference_ms"] / pair["binding_ms"] for pair in pairs]
        if any(
            pair["ratio"] != ratio for pair, ratio in zip(pairs, ratios, strict=True)
        ):
            raise ValueError(f"Incorrect reference/binding ratio for {method}")
        score = details["method"]["scores"]["sdk"]
        if score["timed"] != len(ratios) or score["speed"] != (
            f"{geometric_mean(ratios):.2f}×" if ratios else None
        ):
            raise ValueError(f"Incorrect paired SDK timing summary for {method}")
        for row in details["rows"]:
            endpoints = row["left"]["id"], row["right"]["id"]
            if row["relation"] == "third_party" and row["left"]["role"] == "reference":
                endpoints = endpoints[::-1]
            key = (
                method,
                row["fixture"],
                row["fixture_sha256"],
                row["mode"],
                *endpoints,
                row["status"],
                row["metric"],
                json.dumps(row["validation"], sort_keys=True),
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
