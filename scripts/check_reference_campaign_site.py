#!/usr/bin/env python3
"""Verify the reviewed measurements and their projection in the Sphinx publication."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import geometric_mean, mean

SCHEMA = "nirs4all-methods.anchored-campaign.v1"
CLI_TIMINGS = "reference-cli-timings.json.gz"
SDK_TIMINGS = "reference-sdk-timings.json.gz"
OPERATOR_TIMING_FILES = (
    "reference-sdk-operator-timings.json.gz",
    "reference-sdk-operator-timings-drivers.json.gz",
    "reference-sdk-operator-timings-r.json.gz",
)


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
    timing_path = report.with_name(CLI_TIMINGS)
    if timing_path.is_file():
        timings = json.loads(gzip.decompress(timing_path.read_bytes()))
        if (
            timings.get("schema") != "nirs4all-methods.reference-cli-timings.v1"
            or timings.get("campaign_sha256") != expected_digest
        ):
            raise ValueError("The published CLI timing receipt names another campaign")
        cli_timings = timings["methods"]
    else:
        cli_timings = {}
    operators = {}
    for name in OPERATOR_TIMING_FILES:
        timing_path = report.with_name(name)
        if not timing_path.is_file():
            continue
        timings = json.loads(gzip.decompress(timing_path.read_bytes()))
        sdk_payload = report.with_name(SDK_TIMINGS).read_bytes()
        if (
            timings.get("schema") != "nirs4all-methods.sdk-timing-decomposition.v1"
            or timings.get("campaign_sha256") != expected_digest
            or timings.get("sdk_timings_sha256") != hashlib.sha256(sdk_payload).hexdigest()
        ):
            raise ValueError("The published operator receipt names other campaign or SDK timings")
        for case in timings["cases"]:
            key = tuple(case[field] for field in ("method", "fixture", "fixture_sha256", "binding", "reference"))
            if key in operators:
                raise ValueError(f"Duplicate operator timing receipt for {key}")
            operators[key] = case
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
        runs = {run["id"]: run for run in scope["runs"]}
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
            clocks = tuple(
                (runs[row[side]]["elapsed_ms"], runs[row[side]]["timing_scope"])
                for side in ("left", "right")
            )
            if row["timing_paired"] and any(
                marker in boundary
                for _, boundary in clocks
                for marker in ("including C++ subprocess startup", "matched timing boundary not attested")
            ):
                raise ValueError(f"An asymmetric probe clock was paired for {key}")
            expected[
                (
                    *key,
                    row["mode"],
                    row["left"],
                    row["right"],
                    row["status"],
                    row["metric"],
                    row["delta"],
                    row["atol"],
                    row["reason"],
                    row["timing_paired"],
                    clocks,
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
        operator_ratios = []
        for pair in pairs:
            key = (method, *(pair[field] for field in ("fixture", "fixture_sha256", "binding", "reference")))
            record = operators.get(key)
            operator = pair.get("operator")
            if bool(record) != bool(operator):
                raise ValueError(f"The details differ from the operator timing coverage for {key}")
            if not record:
                continue
            reference = record["arms"]["reference"]["operator_ms"]
            binding = record["arms"]["binding"]["operator_ms"]
            ratio = reference / binding
            if (operator["reference_ms"], operator["binding_ms"], operator["ratio"], operator["samples"]) != (
                reference, binding, ratio, record["samples"]
            ):
                raise ValueError(f"Incorrect paired operator timing for {key}")
            operator_ratios.append(ratio)
        operator_ratio = geometric_mean(operator_ratios) if pairs and len(operator_ratios) == len(pairs) else None
        operator_display = f"{Decimal(f'{operator_ratio:.3g}').normalize():f}×" if operator_ratio is not None else None
        sdk_score = details["method"]["scores"]["sdk"]
        if (
            sdk_score.get("operator_speed_display") != operator_display
            or sdk_score.get("operator_speed_ratio") != operator_ratio
        ):
            raise ValueError(f"Incorrect operator timing summary for {method}")
        cli_pairs = {}
        cli_operands = {}
        binding_proofs = {}
        for row in details["rows"]:
            operands = row["left"], row["right"]
            if row["relation"] == "third_party" and row["left"]["role"] == "reference":
                operands = operands[::-1]
            endpoints = tuple(run["id"] for run in operands)
            clocks = tuple((run["elapsed_ms"], run["timing_scope"]) for run in operands)
            key = (
                method,
                row["fixture"],
                row["fixture_sha256"],
                row["mode"],
                *endpoints,
                row["status"],
                row["metric"],
                row["delta"],
                row["atol"],
                row["reason"],
                row["timing_paired"],
                clocks,
                json.dumps(row["validation"], sort_keys=True),
            )
            actual[key] += 1
            if row["mode"] == "cli" and row["relation"] == "reference":
                key = row["fixture"], row["fixture_sha256"], *endpoints
                cli_operands[key] = operands
                native, reference = (elapsed for elapsed, _ in clocks)
                if row["timing_paired"] and native > 0 and reference > 0:
                    cli_pairs[key] = reference / native
            elif row["mode"] == "cli" and row["relation"] == "binding":
                key = row["fixture"], row["fixture_sha256"], *endpoints
                binding_proofs.setdefault(key, []).append(row)
        warmed = [
            {**pair, "ratio": pair["reference_ms"] / pair["native_ms"]}
            for pair in cli_timings.get(method, ())
        ]
        if details["cli_timing_pairs"] != warmed:
            raise ValueError(f"The details differ from the paired CLI receipts for {method}")
        if warmed:
            cli_pairs.clear()
        for pair in warmed:
            key = pair["fixture"], pair["fixture_sha256"], pair["native"], pair["reference"]
            native, reference = cli_operands[key]
            if native["output_sha256"] != pair["native_output"] or reference["output_sha256"] != pair["reference_output"]:
                raise ValueError(f"The CLI clocks are not bound to the compared outputs for {method}/{key}")
            if binding := pair.get("native_binding"):
                proof = binding_proofs.get((pair["fixture"], pair["fixture_sha256"], binding, pair["native"]), ())
                if not proof or any(
                    row["status"] != "pass" or row["left"]["output_sha256"] != pair.get("native_observed_output")
                    for row in proof
                ):
                    raise ValueError(f"The timed CLI binding has no passing comparison for {method}/{key}")
            cli_pairs[key] = pair["ratio"]
        for mode, paired in (("cli", cli_pairs.values()), ("sdk", ratios)):
            score = details["method"]["scores"][mode]
            ratio = geometric_mean(paired) if paired else None
            display = f"{Decimal(f'{ratio:.3g}').normalize():f}×" if ratio is not None else None
            if (
                score["timed"] != len(paired)
                or score["speed_ratio"] != ratio
                or score["speed_display"] != display
            ):
                raise ValueError(f"Incorrect paired {mode} timing summary for {method}")
            references = [
                row for row in details["rows"]
                if row["mode"] == mode and row["relation"] == "reference"
            ]
            deltas = [
                row["delta"] for row in references
                if row["metric"] == score["metric"] and row["delta"] is not None
            ]
            if score["delta_samples"] != len(deltas) or score["delta"] != (
                f"{mean(deltas):.3g}" if deltas else None
            ):
                raise ValueError(f"Incorrect {mode} reference delta for {method}")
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
