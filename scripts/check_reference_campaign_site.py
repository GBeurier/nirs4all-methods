#!/usr/bin/env python3
"""Verify the reviewed measurements and their projection in the Sphinx publication."""

import argparse
import gzip
import hashlib
import json
import re
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from statistics import geometric_mean, mean

if __package__:
    from .campaign_reference_warning import reviewed_recheck
else:
    from campaign_reference_warning import reviewed_recheck
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.cross_binding.category_timing_receipts import (
    DIRECTORY as CATEGORY_TIMINGS,
)
from benchmarks.cross_binding.category_timing_receipts import (
    cli_spread as reviewed_cli_spread,
)
from benchmarks.cross_binding.category_timing_receipts import load_reviews
from benchmarks.cross_binding.paired_operator_timing import (
    AUGMENTATION_SDK_SCHEMA,
    augmentation_cli_spread,
    sample_spread,
)

SCHEMA = "nirs4all-methods.anchored-campaign.v1"
CLI_TIMINGS = "reference-cli-timings.json.gz"
SDK_TIMINGS = "reference-sdk-timings.json.gz"
AUGMENTATION_SDK_TIMINGS = "augmentation-sdk-timings.json.gz"
RECHECKS = "campaign-failure-replay.json"
OPERATOR_TIMING_FILES = (
    "reference-sdk-operator-timings.json.gz",
    "reference-sdk-operator-timings-drivers.json.gz",
    "reference-sdk-operator-timings-r.json.gz",
)


def _check_verdicts(site, expected):
    for page, tag, key in (
        ("index.html", "article", "algo"),
        ("matrix.html", "article", "algo"),
        ("validation.html", "tr", "method"),
    ):
        rows = re.findall(
            rf'<{tag} [^>]*data-{key}="([^"]+)"[^>]*data-verdict="([^"]+)"',
            (site / page).read_text(encoding="utf-8"),
        )
        if not rows or len(rows) != len(expected) or dict(rows) != expected:
            raise ValueError(f"{page} differs from the sealed method verdicts")


def _check_sdk_campaign(site, report, data):
    """Rebuild the five-host projection from the checked-in, digest-bound receipts."""
    docs = Path(__file__).resolve().parents[1] / "docs"
    sys.path[:0] = [str(docs / "_extras"), str(docs.parent / "catalog/scripts")]
    from anchored_campaign import build_catalog
    from comparison_data import build_catalog_comparison
    from comparison_pipeline import configure_pipeline_preview
    from method_status import apply_statuses, drop_timings, mode_breakdown
    from sdk_campaign import SDK_NAMES, load_companions

    source = docs / "benchmarks/mf1/anchored-campaign.json.gz"
    if report.read_bytes() != source.read_bytes():
        raise ValueError("The published campaign differs from the release checkout")
    for path in source.parent.glob("reference-*.json.gz"):
        if report.with_name(path.name).read_bytes() != path.read_bytes():
            raise ValueError(f"The published receipt differs from {path.name}")
    cohort, problems = load_companions(source)
    verdicts = {key: value["status"] for key, value in problems["methods"].items()}
    if not data["complete"] or not problems["complete"] or set(verdicts.values()) - {
        "pass", "original", "deviates", "faulty"
    }:
        raise ValueError("Incomplete or unresolved reference campaign")
    if cohort.keys() != verdicts.keys() or {s["method"] for s in data["scopes"]} != verdicts.keys():
        raise ValueError("Campaign methods and verdicts differ")
    for method, evidence in cohort.items():
        hosts = evidence["hosts"]
        fixtures = {h["fixture"] for h in hosts}
        expected = Counter((fixture, sdk) for fixture in fixtures for sdk in SDK_NAMES.values())
        observed = Counter((h["fixture"], h["sdk"]) for h in hosts)
        if not fixtures or observed != expected or any(h["parity"] != "pass" for h in hosts):
            raise ValueError(f"Incomplete host coverage for {method}")
    _check_verdicts(site, verdicts)
    catalog = build_catalog_comparison(docs)
    configure_pipeline_preview({"catalog": catalog})
    cards, details = build_catalog(
        docs, catalog["methods"], {}, sdk_pending=True,
        cohort=cohort, campaign=source, register=problems["register"]["entries"],
    )
    apply_statuses(cards, problems)
    mode_breakdown(cards, details, problems)
    drop_timings(details)
    if details.keys() != verdicts.keys():
        raise ValueError("The catalogue and verdicts cover different methods")
    for method, expected in details.items():
        published = report.with_name(f"{method}.json").read_bytes()
        if json.loads(published) != json.loads(json.dumps(expected, allow_nan=False)):
            raise ValueError(f"Incorrect published comparison details for {method}")


def check(site: Path, expected_digest: str) -> None:
    static = site / "_static"
    report = static / "anchored-campaign" / "measurements.json.gz"
    payload = report.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError("The published measurements differ from the approved digest")
    data = json.loads(gzip.decompress(payload))
    if data.get("validation_policy") != "nirs4all-methods.output-budgets.v1":
        raise ValueError(
            "The published campaign must attest the active numerical policy"
        )
    if data["schema"] == "nirs4all-methods.anchored-campaign.v2":
        _check_sdk_campaign(site, report, data)
    elif data["schema"] == SCHEMA:
        _check_legacy_campaign(site, report, data, expected_digest)
    else:
        raise ValueError("The published measurement schema differs from the campaign")
    _check_archives(static)


def _check_legacy_campaign(site, report, data, expected_digest):
    static = site / "_static"
    payload = report.read_bytes()
    rechecks = {}
    recheck_path = report.with_name(RECHECKS)
    has_rechecks = recheck_path.is_file()
    if has_rechecks:
        receipt = json.loads(recheck_path.read_bytes())
        if (
            receipt["schema"] != "nirs4all-methods.campaign-failure-replay.v1"
            or receipt["campaign_sha256"] != expected_digest
            or receipt["validation_policy"] != data["validation_policy"]
        ):
            raise ValueError("The published rechecks name another campaign or numerical policy")
        for scope in receipt["scopes"]:
            key = scope["method"], scope["scenario"], scope["fixture_sha256"]
            for row in scope["comparisons"]:
                identity = (*key, *(row[field] for field in ("mode", "left", "right", "metric")))
                result = row["candidate"]
                if identity in rechecks or result["status"] not in {"pass", "fail"}:
                    raise ValueError(f"Duplicate or unfinished numerical recheck for {identity}")
                rechecks[identity] = {**row, "published": reviewed_recheck(scope, row)}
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
    review_path = report.parent / CATEGORY_TIMINGS
    reviewed, reviewed_cli, reviewed_sdk, review_gaps = set(), {}, {}, {}
    if review_path.is_dir():
        reviewed, reviewed_cli, reviewed_sdk, review_gaps = load_reviews(
            review_path, payload, report.with_name(SDK_TIMINGS).read_bytes(),
        )
    augmentation_sdk_path = report.with_name(AUGMENTATION_SDK_TIMINGS)
    augmentation_sdk, augmentation_skips = {}, {}
    if augmentation_sdk_path.is_file():
        timings = json.loads(gzip.decompress(augmentation_sdk_path.read_bytes()))
        if (
            timings.get("schema") != AUGMENTATION_SDK_SCHEMA
            or timings.get("campaign_sha256") != expected_digest
            or timings.get("sdk_timings_sha256") != hashlib.sha256(report.with_name(SDK_TIMINGS).read_bytes()).hexdigest()
        ):
            raise ValueError("The published augmentation timing receipt names other archived runs")
        for records, destination in ((timings["cases"], augmentation_sdk), (timings["excluded"], augmentation_skips)):
            for record in records:
                key = tuple(record[field] for field in ("method", "fixture", "fixture_sha256", "binding", "reference"))
                if key in augmentation_sdk or key in augmentation_skips:
                    raise ValueError(f"Duplicate augmentation SDK timing fixture {key}")
                destination[key] = record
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
    applied_rechecks = set()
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
            identity = (*key, *(row[field] for field in ("mode", "left", "right", "metric")))
            current = status
            if identity in rechecks:
                replay = rechecks[identity]
                result = replay["candidate"]
                validation = result["validation"]
                current = replay["published"]["status"]
                if (
                    replay["archived"] != {"status": status, "score": check["score"]}
                    or status not in {"pass", "fail"}
                    or validation["within_budget"] != (result["status"] == "pass")
                    or any(validation.get(field) != check.get(field)
                           for field in ("rule", "atol", "rtol"))
                    or (check["rule"] == "absolute-relative"
                        and validation["within_budget"] != (
                            validation["score"] is not None and 0 <= validation["score"] <= 1
                        ))
                ):
                    raise ValueError(f"Incorrect numerical recheck for {identity}")
                applied_rechecks.add(identity)
            elif has_rechecks and status == "fail":
                raise ValueError(f"No recheck of the failed comparison for {identity}")
            statuses[scope["method"]].add(current)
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
    if rechecks.keys() != applied_rechecks:
        raise ValueError("The published rechecks include unrecognized comparisons")
    verdicts = {method: status for status, method in methods}
    for method, status in verdicts.items():
        expected_status = next(
            (state for state in ("fail", "warning") if state in statuses[method]),
            "pass",
        )
        if status != expected_status:
            raise ValueError(f"The matrix hides a numerical verdict for {method}")
    actual = Counter()
    checked_recipes = set()
    for method in scoped_methods:
        details = json.loads(
            (static / "anchored-campaign" / f"{method}.json").read_bytes()
        )
        if (details["method"]["id"], details["method"]["status"]) != (method, verdicts[method]):
            raise ValueError(
                f"The details page uses another method's measurements: {method}"
            )
        runs = [run for row in details["rows"] for run in (row["left"], row["right"])]
        for run in runs + details["unpaired"]:
            recipe = run.get("recipe_download")
            if not recipe:
                continue
            match = re.fullmatch(r"_static/anchored-campaign/recipes/([a-f0-9]{64})\.(json|ya?ml)", recipe)
            if not match or run["mode"] != "sdk" or run["recipe_sha256"] != match[1]:
                raise ValueError(f"The recipe link names a different run input for {method}/{run['id']}")
            if recipe not in checked_recipes:
                if hashlib.sha256((site / recipe).read_bytes()).hexdigest() != match[1]:
                    raise ValueError(f"The published recipe bytes differ from their digest: {recipe}")
                checked_recipes.add(recipe)
        sdk_references = {
            row["fixture"]
            for row in details["rows"]
            if row["mode"] == "sdk" and row["relation"] == "reference"
        }
        pairs = details["sdk_timing_pairs"]
        matched_review = method.partition(".")[0] in reviewed
        is_augmentation = method.startswith("augmentation.")
        if not (matched_review or is_augmentation) and pairs:
            raise ValueError(f"The details expose unreviewed SDK ratios for {method}")
        if matched_review:
            expected_sdk = [
                {"fixture": record["fixture"], "fixture_sha256": record["fixture_sha256"],
                 "binding": record["binding"], "reference": record["reference"], **record["projection"]}
                for record in reviewed_sdk.get(method, ())
            ]
            expected_gaps = [
                {"fixture": record["fixture"], "profile": "CLI timing" if record["mode"] == "cli" else "n4a timing",
                 "reason": record["reason"]}
                for record in review_gaps.get(method, ())
            ]
            if pairs != expected_sdk or details["timing_gaps"] != expected_gaps:
                raise ValueError(f"The details differ from the category timing review for {method}")
        excluded_fixtures = {key[1] for key in augmentation_skips if key[0] == method}
        wanted_references = [fixture for fixture in sdk_references if fixture not in excluded_fixtures]
        if is_augmentation and Counter(pair["fixture"] for pair in pairs) != Counter(wanted_references):
            raise ValueError(f"Incomplete paired SDK timing coverage for {method}")
        fixed_references = {
            (row["fixture"], row["right"]["id"])
            for row in details["rows"]
            if row["mode"] == "sdk" and row["relation"] == "reference"
            and "reads precomputed " in row["right"]["timing_scope"]
        }
        ratios = [
            None if pair.get("reference_limit") or (
                not matched_review and (pair["fixture"], pair["reference"]) in fixed_references
            )
            else pair["reference_ms"] / pair["binding_ms"]
            for pair in pairs
        ]
        if any(
            pair["ratio"] != ratio for pair, ratio in zip(pairs, ratios, strict=True)
        ):
            raise ValueError(f"Incorrect reference/binding ratio for {method}")
        operator_ratios = []
        for pair in pairs:
            key = (method, *(pair[field] for field in ("fixture", "fixture_sha256", "binding", "reference")))
            if matched_review:
                if "operator" in pair:
                    operator_ratios.append(pair["operator"]["ratio"])
                continue
            proof = augmentation_sdk[key]
            for measured, clock in ((pair, proof["pipeline"]), (pair["operator"], proof["operator"])):
                if measured["spread_ms"] != sample_spread(clock, ("binding", "reference")) or any(
                    measured[field] != clock[field] for field in ("reference_ms", "binding_ms", "clock_samples")
                ):
                    raise ValueError(f"The displayed augmentation clocks disagree with the samples for {key}")
            operator_ratios.append(pair["operator"]["ratio"])
        operator_ratio = geometric_mean(operator_ratios) if operator_ratios else None
        operator_display = f"{Decimal(f'{operator_ratio:.3g}').normalize():f}×" if operator_ratio is not None else None
        sdk_score = details["method"]["scores"]["sdk"]
        if sdk_score.get("reference_calls_only", 0) != sum(bool(pair.get("reference_limit")) for pair in pairs):
            raise ValueError(f"Reference-only calls differ from the SDK summary for {method}")
        if (
            sdk_score.get("operator_speed_display") != operator_display
            or sdk_score.get("operator_speed_ratio") != operator_ratio
            or sdk_score.get("operator_timed", 0) != len(operator_ratios)
        ):
            raise ValueError(f"Incorrect operator timing summary for {method}")
        cli_pairs = {}
        cli_operands = {}
        for row in details["rows"]:
            operands = row["left"], row["right"]
            if row["relation"] == "third_party" and row["left"]["role"] == "reference":
                operands = operands[::-1]
            endpoints = tuple(run["id"] for run in operands)
            clocks = tuple((run["elapsed_ms"], run["timing_scope"]) for run in operands)
            identity = (method, row["fixture"], row["fixture_sha256"], row["mode"], *endpoints, row["metric"])
            initial = row.get("initial")
            replay = rechecks.get(identity)
            if bool(initial) != bool(replay):
                raise ValueError(f"The details disagree with the rechecked comparison for {identity}")
            if replay:
                result = replay["published"]
                if (
                    any(row[field] != result[field] for field in ("status", "delta", "validation"))
                    or row["reason"] != result.get("reason")
                ):
                    raise ValueError(f"The details disagree with the current numerical result for {identity}")
            measured = initial or row
            key = (
                method,
                row["fixture"],
                row["fixture_sha256"],
                row["mode"],
                *endpoints,
                measured["status"],
                row["metric"],
                measured["delta"],
                row["atol"],
                measured["reason"],
                row["timing_paired"],
                clocks,
                json.dumps(measured["validation"], sort_keys=True),
            )
            actual[key] += 1
            if row["mode"] == "cli" and row["relation"] == "reference":
                key = row["fixture"], row["fixture_sha256"], *endpoints
                cli_operands[key] = operands
        cli_source = reviewed_cli if matched_review else cli_timings if is_augmentation else {}
        warmed = []
        for pair in cli_source.get(method, ()):
            spread = {}
            if matched_review:
                spread["spread_ms"] = reviewed_cli_spread(pair)
            elif is_augmentation:
                spread["spread_ms"] = augmentation_cli_spread(pair)
            ratio = None if pair.get("reference_limit") else pair["reference_ms"] / pair["native_ms"]
            warmed.append({**pair, **spread, "ratio": ratio})
        if is_augmentation and len(warmed) != len(cli_operands):
            raise ValueError(f"Incomplete paired augmentation CLI timing coverage for {method}")
        if details["cli_timing_pairs"] != warmed:
            raise ValueError(f"The details differ from the paired CLI receipts for {method}")
        for pair in warmed:
            key = pair["fixture"], pair["fixture_sha256"], pair["native"], pair["reference"]
            native, reference = cli_operands[key]
            if native["output_sha256"] != pair["native_output"] or reference["output_sha256"] != pair["reference_output"]:
                raise ValueError(f"The CLI clocks are not bound to the compared outputs for {method}/{key}")
            if pair.get("native_binding") or "binding" in pair.get("native_route", "").lower():
                raise ValueError(f"The CLI clock timed a binding for {method}/{key}")
            if not pair.get("reference_limit"):
                cli_pairs[key] = pair["ratio"]
        if details["method"]["scores"]["cli"].get("reference_calls_only", 0) != len(warmed) - len(cli_pairs):
            raise ValueError(f"Reference-only calls differ from the CLI summary for {method}")
        for mode, paired in (("cli", cli_pairs.values()), ("sdk", [ratio for ratio in ratios if ratio is not None])):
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
                if row["mode"] == mode and row["relation"] == "reference" and row["status"] != "measured"
            ]
            deltas = [
                row["delta"] for row in references
                if row["metric"] == score["metric"] and row["delta"] is not None
            ]
            if score["delta_samples"] != len(deltas) or score["delta"] != (
                f"{mean(deltas):.3g}" if deltas else None
            ):
                raise ValueError(f"Incorrect {mode} reference delta for {method}")
            exclusions = sum(
                "relative_unavailable" in row["validation"]
                for row in references if row["metric"] == score["metric"] and row["delta"] is not None
            )
            if score.get("relative_excluded") != exclusions:
                raise ValueError(f"Incorrect {mode} relative scale exclusions for {method}")
            percentage = score.get("relative_display")
            if percentage not in (None, "0%") and not re.fullmatch(r"\d(?:\.\d+)?e-?\d+%", percentage):
                raise ValueError(f"Incorrect {mode} relative notation for {method}")
            worst = max(
                (value for row in references if (value := row["validation"].get("score")) is not None),
                default=None,
            )
            displayed = score["worst_budget"]
            if (float(displayed) if displayed is not None else None) != (
                float(f"{worst:.3g}") if worst is not None else None
            ):
                raise ValueError(f"Incorrect {mode} error budget summary for {method}")
    if actual != expected:
        raise ValueError("The published details differ from the approved comparisons")


def _check_archives(static):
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
