# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify calibration retention evidence and attach SDK binding comparisons."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import (
    compare_retention,
    read_archives,
)
from benchmarks.cross_binding.retention.run_retention_hosts import (
    MATCHED_CANDIDATE,
    PROFILE,
    RESULT,
    ROUTES,
    SOURCE_PROFILE,
    comparison_basis,
    role_params,
    sha,
)

FIELD = "retentionHostReceipt"
FILENAME = "retention-hosts.json"
BINDINGS = {
    "wasm": ("js_wasm", "Core WASM SDK"),
    "rust-dynamic": ("rust_dynamic", "Core Rust SDK · dynamic"),
    "rust-linked": ("rust_linked", "Core Rust SDK · linked"),
    "r": ("r", "R SDK"),
    "octave": ("octave", "Octave via DAG-ML"),
}


def project(primary, hosts, claims):
    """Recompute every zero-tolerance mask comparison from verified Core members."""
    run, recipe = primary["run"], primary["recipe"]
    method, scenario = run["method"], run["scenario"]
    if run["role"] != "binding" or recipe["profile"] != SOURCE_PROFILE:
        raise ValueError(f"{method}/{scenario}: invalid primary calibration retention archive")
    (step,) = [step for step in recipe["pipeline"] if step.get("kind") == "exclude"]
    (expected,) = primary["result"]["outputs"]
    sample_ids = primary["dataset"]["fit"]["sample_ids"]
    keys = [ROUTES[route]["run_id"] for route in ROUTES]
    if set(claims) != set(keys) or len(hosts) != len(keys):
        raise ValueError(f"{method}/{scenario}: incomplete calibration retention cohort")
    rows = []
    for (route, spec), record in zip(ROUTES.items(), hosts, strict=True):
        run_id = spec["run_id"]
        received, host_recipe = record["run"], record["recipe"]
        runtime = received["runtime"]
        (host_step,) = host_recipe["pipeline"]
        (actual,) = record["result"]["outputs"]
        if (record["sha256"] != claims[run_id] or record["datasetSha256"] != primary["datasetSha256"]
                or runtime["source_archive_sha256"] != primary["sha256"]
                or runtime["source_dataset_sha256"] != primary["datasetSha256"]
                or (received["method"], received["scenario"], received["role"], received["mode"])
                != (method, scenario, "binding", "in-n4a")
                or (host_recipe["profile"], host_recipe["language"], host_step["method"])
                != (PROFILE, spec["language"], method)
                or host_step["params"] != role_params(method, step["params"])
                or (actual["name"], actual["input_partition"]) != (RESULT, "fit")):
            raise ValueError(f"{method}/{scenario}: {run_id} archive or recipe identity disagrees")
        flags = actual["values"]
        if (actual["sample_ids"] != sample_ids or len(flags) != len(sample_ids)
                or not all(type(flag) is bool for flag in flags)
                or actual["retained_ids"] != [key for key, keep in zip(sample_ids, flags, strict=True) if keep]):
            raise ValueError(f"{method}/{scenario}: {run_id} reported an invalid calibration mask")
        if route == "wasm":
            host = runtime["host"]
            if (runtime["library_revision"] != run["runtime"]["library_revision"]
                    or host["methods_revision"] != runtime["library_revision"]
                    or host["methods_wasm_sha256"] != runtime["methodsWasmSha256"]):
                raise ValueError(f"{method}/{scenario}: wrong WASM runtime")
        elif comparison_basis(run["runtime"], runtime) != MATCHED_CANDIDATE:
            raise ValueError(f"{method}/{scenario}: {run_id} loaded a different native candidate")
        if route.startswith("rust-") and runtime["methods_binding_linkage"] != route.removeprefix("rust-"):
            raise ValueError(f"{method}/{scenario}: {run_id} recorded the wrong Rust linkage")
        outcome = compare_retention(expected, actual)
        binding, name = BINDINGS[route]
        rows.append({
            "name": name, "symbol": host_step["operator"], "version": run["runtime"]["methods_version"],
            "language": spec["language"], "implementationType": "binding", "bindingRoute": binding,
            "status": "measured", "nativeCheck": "pass" if outcome["passed"] else "fail",
            "nativeDelta": {"metric": "Different retained sample assignments",
                            "value": outcome["membership_differences"], "tolerance": 0},
            "note": runtime["execution_api"],
        })
    return rows


def retention_host_rows(stage, case, sdk, node):
    """Read an indexed binding receipt and regenerate its archive links and rows."""
    base = Path(case["native"]).parent
    receipt = base / FILENAME
    if case[FIELD] != receipt.as_posix():
        raise ValueError(f"{case['id']}: invalid calibration retention receipt path")
    claims = json.loads((stage / receipt).read_bytes())
    paths = [base / f"{spec['run_id']}.n4a" for spec in ROUTES.values()]
    primary, *hosts = read_archives([stage / case["native"], *(stage / path for path in paths)], sdk, node)
    rows = project(primary, hosts, claims)
    links = [{"label": f"{row['name']} archive", "path": path.as_posix()}
             for row, path in zip(rows, paths, strict=True)]
    return rows, links


def stage_retention_hosts(source, stage, catalog, sdk, node):
    """Stage only measured runs with a successful fresh-process cold refit receipt."""
    raw = (source / "results.json").read_bytes()
    cold = json.loads((source / "cold.json").read_bytes())
    if sha(raw) != cold["results_sha256"] or cold["failures"]:
        raise ValueError("Calibration retention cold receipt does not verify its measurement set")
    results = json.loads(raw)
    replayed = {row["archive"]: row for row in cold["refits"]}
    grouped = defaultdict(dict)
    for row in results["sealed"]:
        method, scenario, run_id = row["method"], row["case"], row["run_id"]
        expected = Path("evidence") / method / scenario / f"{run_id}.n4a"
        if (any(Path(part).name != part or part in {"", ".."} for part in (method, scenario, run_id))
                or row["archive"] != expected.as_posix() or run_id in grouped[method, scenario]):
            raise ValueError(f"{row['archive']}: invalid or duplicate retention host archive")
        replay = replayed.pop(row["archive"])
        if (any(replay[key] != value for key, value in row.items()) or replay["refit_exit"] != 0
                or replay["equals_sealed"] is not True):
            raise ValueError(f"{row['archive']}: no exact cold refit")
        grouped[method, scenario][run_id] = row["archive_sha256"]
    if replayed:
        raise ValueError("Extra cold refit rows in the calibration retention receipt")
    for (method, scenario), claims in grouped.items():
        entry = catalog[method]
        (case,) = [case for case in entry["cases"] if case["id"] == scenario and case["kind"] == "retention"]
        (view,) = [view for view in entry["scenarios"] if view["id"] == scenario]
        base = Path(case["native"]).parent
        receipt = base / FILENAME
        target = stage / receipt
        with target.open("x", encoding="utf-8") as file:
            json.dump(claims, file, sort_keys=True)
        for run_id in claims:
            name = f"{run_id}.n4a"
            with (stage / base / name).open("xb") as output, (source / "evidence" / method / scenario / name).open("rb") as archive:
                shutil.copyfileobj(archive, output)
        case[FIELD] = receipt.as_posix()
        rows, links = retention_host_rows(stage, case, sdk, node)
        view["variants"].extend(rows)
        case.setdefault("variantArchives", []).extend(links)
    return sum(len(claims) for claims in grouped.values())
