# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify category timing receipts against the archived inputs and implementations."""

import gzip
import json
import math
import re
from collections import defaultdict
from hashlib import sha256
from statistics import median

from benchmarks.cross_binding.paired_operator_timing import ORDER, sample_spread
from benchmarks.cross_binding.reference_model import scope_method

DIRECTORY = "timing-reviews"
SCHEMA = "nirs4all-methods.category-timings.v1"
ABSOLUTE_QUALIFICATION_REFERENCES = {
    "diagnostics.pca_monitor": (
        "NumPy SVD and Fraction exact centering",
        "The qualification reference uses exact rational centering and traces. The native method uses floating-point arithmetic.",
    ),
    "models.heads.pls_glm": (
        "plsRglm::plsRglm",
        "The R reference fits general-purpose formula and GLM objects in every calibration fold.",
    ),
    "models.pls.kernel": (
        "kernlab kernelMatrix and pls::plsr on the centered Gram design",
        "The R qualification reference centers Gram matrices using dense matrix products. The native method centers with row and column means.",
    ),
    "models.pls.opls": (
        "R ropls::opls with one predictive and one orthogonal component",
        "The ropls reference computes model diagnostics and builds summary tables in every fit. The native call fits and predicts.",
    ),
}


def fixture_key(record):
    return record["method"], record["fixture"], record["fixture_sha256"]


def check_reference_work(record, reference, clock):
    """Keep the identified qualification paths out of comparative ratios."""
    known = ABSOLUTE_QUALIFICATION_REFERENCES.get(record["method"])
    if known and reference.get("implementation") == known[0]:
        if not clock.get("reference_limit") or record.get("operator"):
            raise ValueError(f"Different reference work for {fixture_key(record)}. {known[1]}")


def cli_spread(pair):
    """Validate a measured native/reference operation pair and derive its spread."""
    if (
        pair["order"] != ORDER or pair["samples"] < 3 or not pair["scope"]
        or type(pair["calls_per_sample"]) is not int or pair["calls_per_sample"] < 1
        or len(pair["cpu_affinity"]) != 1 or pair["native_threads"] != 1
        or not pair["native_call"].startswith("n4m_")
        or not all(pair[field] for field in ("native_version", "reference_call", "reference_runtime"))
        or not re.fullmatch(r"[a-f0-9]{40}", pair["native_revision"])
        or not all(re.fullmatch(r"[a-f0-9]{64}", pair[field])
                   for field in ("native_library_sha256", "native_executable_sha256"))
    ):
        raise ValueError(f"Incomplete matched timing protocol for {fixture_key(pair)}")
    spread = sample_spread(pair, ("native", "reference"))
    if stock := pair.get("reference_stock_call"):
        adjusted = pair["clock_samples"]["reference"]
        for field, gc_field in (("warmup_ms", "reference_forced_gc_warmup_ms"),
                                ("samples_ms", "reference_forced_gc_ms")):
            if len(stock[field]) != len(adjusted[field]) or len(pair[gc_field]) != len(adjusted[field]):
                raise ValueError(f"Incomplete stock reference samples for {fixture_key(pair)}")
            for full, method, forced_gc in zip(stock[field], adjusted[field], pair[gc_field], strict=True):
                if not math.isfinite(forced_gc) or forced_gc < 0 or not math.isclose(
                    full - forced_gc, method, rel_tol=1e-10, abs_tol=1e-12
                ):
                    raise ValueError(f"The stock call and method clocks disagree for {fixture_key(pair)}")
        if stock["median_ms"] != median(stock["samples_ms"]):
            raise ValueError(f"The stock reference median disagrees with the samples for {fixture_key(pair)}")
    return spread


def entry_point_family(entry_point):
    """The public SDK entry of a recipe run, such as ``nirs4all.run`` or the R recipe loader."""
    first = re.split(r"[ /;(]", entry_point.strip(), maxsplit=1)[0]
    return first.removeprefix("nirs4all::")


def checked_sdk_pair(record, runs):
    """Project clocks backed by two named recipes that ran in the same SDK."""
    matches = {arm: runs[record[arm]] for arm in ("binding", "reference")}
    check_reference_work(record, matches["reference"], record["pipeline"])
    if (
        matches["binding"]["role"] != "binding" or matches["reference"]["role"] != "reference"
        or matches["binding"]["language"].casefold() != matches["reference"]["language"].casefold()
        or entry_point_family(matches["binding"].get("entry_point", ""))
        != entry_point_family(matches["reference"].get("entry_point", ""))
        or not record["runtime"]
        or any(
            not run.get("recipe_sha256")
            or any(record["executed"][arm][field] != run[field] for field in ("recipe_sha256", "output_sha256"))
            for arm, run in matches.items()
        )
    ):
        raise ValueError(f"Different SDK, recipes or outputs for {fixture_key(record)}")

    def clock(metrics):
        if metrics["samples"] < 3 or not metrics["scope"]:
            raise ValueError(f"Incomplete SDK timing protocol for {fixture_key(record)}")
        spread = sample_spread(metrics, ("binding", "reference"))
        ratio = None if metrics.get("reference_limit") else metrics["reference_ms"] / metrics["binding_ms"]
        return {**metrics, "spread_ms": spread, "ratio": ratio}

    result = {
        **clock(record["pipeline"]),
        "language": matches["binding"]["language"],
        "entry_point": matches["binding"]["entry_point"],
        "executed": record["executed"],
        "runtime": record["runtime"],
    }
    if "calls" in record:
        result["calls"] = record["calls"]
    if method := record.get("operator"):
        if record.get("operator_exclusion") or record.get("absolute_operator") or method.get("reference_limit"):
            raise ValueError(f"An SDK pair both measures and excludes the method for {fixture_key(record)}")
        result["operator"] = {**clock(method), "shared_ms": record["shared_ms"]}
    elif method := record.get("absolute_operator"):
        if not method.get("reference_limit"):
            raise ValueError(f"An absolute SDK method clock requires a reason for {fixture_key(record)}")
        result["absolute_operator"] = {**clock(method), "shared_ms": record["shared_ms"]}
    elif reason := record.get("operator_exclusion"):
        result["operator_exclusion"] = reason
    return result


def load_reviews(directory, campaign_payload, sdk_payload):
    """Read independently replaceable family receipts with strict archive bindings."""
    return verify_reviews(read_reviews(directory), campaign_payload, sdk_payload)


def read_reviews(directory):
    """Capture the receipt bytes that must accompany the resulting measurements."""
    return {path.name: path.read_bytes() for path in sorted(directory.glob("*.json.gz"))}


def verify_reviews(receipts, campaign_payload, sdk_payload):
    """Check a captured set of receipts and project its published timing rows."""
    cli, sdk, excluded = defaultdict(list), defaultdict(list), defaultdict(list)
    categories = set()
    if not receipts:
        return categories, cli, sdk, excluded
    # The archived SDK pair table only names pair identities. Each SDK record is
    # checked against the campaign below, so receipts do not pin that table.
    del sdk_payload
    campaign_hash = sha256(campaign_payload).hexdigest()
    scopes = {
        (case["method"], case["scenario"], case["fixture_sha256"]): case
        for case in json.loads(gzip.decompress(campaign_payload))["scopes"]
    }
    known_categories = {method.partition(".")[0] for method, _, _ in scopes}
    dispositions = set()
    for name, payload in receipts.items():
        data = json.loads(gzip.decompress(payload))
        category = data["category"]
        if (
            data["schema"] != SCHEMA or data["campaign_sha256"] != campaign_hash
            or name != f"{category}.json.gz" or category not in known_categories or category in categories
        ):
            raise ValueError(f"Timing review {name} names another campaign or category")
        categories.add(category)
        for collection, mode in (("cli", "cli"), ("sdk", "sdk"), ("excluded", None)):
            for record in data[collection]:
                key = fixture_key(record)
                scope = scopes.get(key)
                active_mode = mode or record["mode"]
                if (
                    active_mode not in {"cli", "sdk"} or key[0].partition(".")[0] != category
                    or not scope or (active_mode, *key) in dispositions
                ):
                    raise ValueError(f"Unknown or duplicate timing disposition for {active_mode}/{key}")
                dispositions.add((active_mode, *key))
                # Validate against the historical key, then group clocks and
                # exclusions under the same method as the qualified comparison.
                method = scope_method(scope)
                if collection == "excluded":
                    if not record["reason"]:
                        raise ValueError(f"Missing timing exclusion reason for {active_mode}/{key}")
                    excluded[method].append(record)
                    continue
                runs = {run["id"]: run for run in scope["runs"] if run["mode"] == active_mode}
                if active_mode == "cli":
                    left, right = runs[record["native"]], runs[record["reference"]]
                    if (
                        left["role"] != "native" or right["role"] != "reference"
                        or left["output_sha256"] != record["native_output"]
                        or right["output_sha256"] != record["reference_output"]
                    ):
                        raise ValueError(f"The CLI clocks name another operation observation for {key}")
                    check_reference_work(record, right, record)
                    cli_spread(record)
                    cli[method].append(record)
                else:
                    case = {"runtime": data.get("runtime", {}), **record}
                    sdk[method].append({**case, "projection": checked_sdk_pair(case, runs)})
    return categories, cli, sdk, excluded
