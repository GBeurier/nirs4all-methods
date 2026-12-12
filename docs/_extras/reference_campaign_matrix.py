"""Project the current campaign's measured comparisons into the validation matrix."""

import csv
import json
from collections import Counter, defaultdict

from comparison_inventory import BINDING_VALIDATION_ROUTES

MEASUREMENTS = "reference-campaign-measurements.csv"
HOST_KEYS = {key.replace("_", "-"): key for key, _, _ in BINDING_VALIDATION_ROUTES}
LANE_HOSTS = {
    "Methods R binding (n4m)": "r",
    "Methods R diagnostics binding and SDK": "r",
    **{
        f"{host} {build}": key
        for host, key in HOST_KEYS.items()
        for build in ("dev-release", "blas-on", "omp-on", "blas-omp", "cuda-on")
    },
}
ROUTES = (
    ("reference", "Ref", "Primary reference comparison"),
    ("third_party", "Sec", "Secondary reference comparison"),
    *BINDING_VALIDATION_ROUTES,
    ("variants", "Build", "BLAS, OpenMP and CUDA variants"),
)
STATE = {
    "pass": "validated",
    "warning": "warning",
    "measured": "measured",
    "fail": "failed",
    "pending": "pending",
}


def _verdict(row):
    # A raw out-of-tolerance result in a documented warning remains visible in
    # the detail table. Use the reviewed scenario status for its summary cell.
    if row["scenario_status"] == "warning" and row["verdict"] in {"fail", "warning"}:
        return "warning"
    return row["verdict"]


def _cell(comparisons):
    counts = Counter(comparisons.values())
    verdict = next(
        (
            status
            for status in ("fail", "warning", "pass", "measured")
            if counts[status]
        ),
        "pending",
    )
    return {"status": STATE[verdict], "counts": counts, "count": sum(counts.values())}


def _comparison_cells(rows):
    cells = defaultdict(dict)
    priority = {"pass": 0, "measured": 1, "warning": 2, "fail": 3}
    for row in rows:
        edges = row["left"], row["right"]
        modes = {endpoint.split("-", 1)[0] for endpoint in edges}
        lane = row["lane"]
        identity = row["scenario"], row["fixture_sha256"], lane
        verdict = _verdict(row)
        for mode in modes:
            endpoints = [
                endpoint.removeprefix(mode + "-")
                for endpoint in edges
                if endpoint.startswith(mode + "-")
            ]
            keys = {"overall"}
            keys.update(
                HOST_KEYS[endpoint] for endpoint in endpoints if endpoint in HOST_KEYS
            )
            if lane in LANE_HOSTS and "methods" in endpoints:
                keys.add(LANE_HOSTS[lane])
            external = any(
                "stock" in endpoint
                or "library" in endpoint
                or endpoint in {"libpls", "pyswarms"}
                for endpoint in endpoints
            )
            if external:
                keys.add("third_party")
            if len(modes) == 1 and (
                external
                or any(
                    "reference" in endpoint or "canonical" in endpoint
                    for endpoint in endpoints
                )
            ):
                keys.add("reference")
            if any(name in lane.lower() for name in ("blas", "openmp", "omp-", "cuda")):
                keys.add("variants")
            for key in keys:
                comparisons = cells[mode, key]
                previous = comparisons.get(identity, "pass")
                comparisons[identity] = max(
                    (previous, verdict), key=priority.__getitem__
                )
    return {
        mode: {
            key: _cell(cells[mode, key])
            for key in ("overall", *(key for key, _, _ in ROUTES))
        }
        for mode in ("cli", "sdk")
    }


def reference_campaign_matrix(benchmarks, methods):
    """Use published rows directly, with no imported results from older runs."""
    measurements = defaultdict(list)
    with (benchmarks / MEASUREMENTS).open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            measurements[row.pop("method")].append(row)
    catalog = {method["id"]: method for method in methods}
    if measurements.keys() != catalog.keys():
        raise ValueError(
            "The reference campaign and published catalog contain different methods"
        )
    groups = defaultdict(list)
    for method in sorted(
        methods, key=lambda item: (item["family"], item["name"].casefold(), item["id"])
    ):
        identifier = method["id"]
        rows = measurements[identifier]
        groups[method["family"]].append(
            {
                **method,
                "cells": _comparison_cells(rows),
                "measurements": len(rows),
            }
        )
    return {
        "groups": groups,
        "routes": ROUTES,
        "method_count": len(catalog),
        "measurements": measurements,
    }


def publish_reference_campaign(out, campaign):
    directory = out / "reference-campaign"
    directory.mkdir(exist_ok=True)
    for identifier, rows in campaign["measurements"].items():
        (directory / f"{identifier}.json").write_text(
            json.dumps(rows, separators=(",", ":")), encoding="utf-8"
        )
