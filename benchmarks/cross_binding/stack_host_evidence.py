# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project archived nested stack executions."""

import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import read_archives
from benchmarks.cross_binding.sdk_recipes import METHOD as MOMENT
from benchmarks.cross_binding.stack_sdk_evidence import TOLERANCE

LINEAR = "aom_pop.linear_ridge_stack"
METHODS = (LINEAR, MOMENT)
FIELD = "stackHostArchives"
HOSTS = {
    "r": ("r", "R", "Methods R binding (n4m)"),
    "octave": ("octave", "Octave", "Methods Octave binding (n4m)"),
    "rust_linked": ("rust_linked", "Rust", "Methods Rust binding (linked)"),
    "rust_dynamic": ("rust_dynamic", "Rust", "Methods Rust binding (dynamic)"),
    "wasm": ("js_wasm", "JavaScript", "Methods WASM binding (@nirs4all/methods)"),
}
FILES = {f"dag-stack-{host.replace('_', '-')}.n4a": host for host in HOSTS}


def default_ridge_options(method, params):
    return method == LINEAR and all(
        params.get(key) is None for key in ("operators", "alphas", "meta_alphas")
    )


def stack_deltas(left, right):
    """Compare every archived output in the same row, target and axis order."""
    outputs = left["result"]["outputs"]
    expected = right["result"]["outputs"]
    deltas = {}
    for one, two in zip(outputs, expected, strict=True):
        if any(
            one.get(field) != two.get(field)
            for field in (
                "name",
                "sample_ids",
                "response_ids",
                "input_partition",
                "axis",
                "axis_unit",
            )
        ):
            raise ValueError(f"{one['name']}: stack output coordinates differ")
        x, y = (
            np.asarray(one["values"], dtype=np.float64),
            np.asarray(two["values"], dtype=np.float64),
        )
        if (
            x.shape != y.shape
            or not x.size
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError(
                f"{one['name']}: stack output has differing or invalid numeric dimensions"
            )
        if one["name"] in deltas:
            raise ValueError(f"{one['name']}: duplicate stack output")
        deltas[one["name"]] = float(np.max(np.abs(x - y)))
    if not deltas:
        raise ValueError("Stack archives contain no predictions")
    return deltas


def stack_delta(left, right):
    return max(stack_deltas(left, right).values())


def check_campaigns(record):
    """Check that the stack scheduler and its optional outer CV used only their declared cohorts."""
    fit, query = (record["dataset"][part]["sample_ids"] for part in ("fit", "evaluate"))
    plans = record["recipe"]["dag_campaigns"]
    if not plans or plans[-1]["prediction_sample_ids"] != query:
        raise ValueError("Stack refit has a different evaluation cohort")
    outputs = {output["name"] for output in record["result"]["outputs"]}
    pipeline = record["recipe"].get("pipeline")
    default_ridge = pipeline and default_ridge_options(
        record["run"]["method"], pipeline[-1]["params"]
    )
    if ("oof_prediction" in outputs) != (len(plans) > 1):
        raise ValueError(
            "Stack schedule does not match the recorded validation outputs"
        )
    seen = []
    for plan in plans[:-1]:
        predicted = plan["prediction_sample_ids"]
        if (
            not predicted
            or len(predicted) != len(set(predicted))
            or not set(predicted) <= set(fit)
        ):
            raise ValueError("Stack validation has invalid sample identities")
        seen.extend(predicted)
    if len(plans) > 1 and (len(seen) != len(fit) or set(seen) != set(fit)):
        raise ValueError(
            "Stack validation does not cover the calibration cohort exactly once"
        )
    for index, plan in enumerate(plans):
        meta_search = plan.get("meta_search")
        if default_ridge:
            nodes = meta_search["graph"]["nodes"] if meta_search else []
            if (
                len(nodes) != 1
                or nodes[0]["operator"]["type"] != "n4m:models.regularized.ridge"
                or meta_search["target_node"] != nodes[0]["id"]
                or meta_search["candidates"]
                or type(alpha := plan.get("meta_alpha")) not in (int, float)
                or not math.isfinite(alpha)
                or alpha < 0
            ):
                raise ValueError(
                    "The default Ridge stack needs a live meta-Ridge selection on its calibration folds"
                )
        elif meta_search or "meta_alpha" in plan:
            raise ValueError("Unexpected meta-Ridge search in a fixed stack schedule")
        outer = plan["request"]["outer_folds"]
        excludes = (
            set(plan["prediction_sample_ids"]) if index < len(plans) - 1 else set()
        )
        train = [sid for sid in fit if sid not in excludes]
        if outer["sample_ids"] != train:
            raise ValueError(
                "Stack schedule has different or overlapping calibration identities"
            )
        calibration = set(train)
        coverage = []
        for fold in outer["folds"]:
            valid = fold["validation_sample_ids"]
            used = set(fold["train_sample_ids"])
            if (
                not used
                or not valid
                or used & set(valid)
                or used | set(valid) != calibration
            ):
                raise ValueError(
                    "Stack inner fit and validation identities do not partition calibration"
                )
            coverage.extend(valid)
        if len(coverage) != len(train) or set(coverage) != calibration:
            raise ValueError(
                "Stack inner validation does not cover calibration exactly once"
            )
        response_names = record["dataset"].get("response_names", ["y"])
        if plan["response_names"] != response_names:
            raise ValueError("Stack schedule changed the response order")


def stack_host_rows(stage, method, case, sdk, node):
    """Recompute every claimed binding row from its sealed output and the original operands."""
    base = Path(case["native"])
    paths = [Path(path) for path in case[FIELD]]
    if (
        method not in METHODS
        or not paths
        or len({path.name for path in paths}) != len(paths)
        or any(path.parent != base.parent or path.name not in FILES for path in paths)
    ):
        raise ValueError(f"{method}/{case['id']}: invalid stack host archive inventory")
    comparator = case.get("cppReference", {}).get("archive", case["reference"])
    primary, reference, *records = read_archives(
        [stage / p for p in (base, comparator, *paths)], sdk, node
    )
    tolerance = case.get("tolerance", TOLERANCE)
    if primary["datasetSha256"] != reference["datasetSha256"]:
        raise ValueError(f"{method}/{case['id']}: stack control used another dataset")
    plans = None
    runtime = primary["run"]["runtime"]
    rows = []
    links = []
    for path, record in zip(paths, records, strict=True):
        host = FILES[path.name]
        route, language, label = HOSTS[host]
        run = record["run"]
        measured = run["runtime"]
        recipe = record["recipe"]
        replay_schedule = [
            {key: value for key, value in item.items() if key != "meta_alpha"}
            for item in recipe["dag_campaigns"]
        ]
        if plans is None:
            plans = replay_schedule
        if (
            (run["method"], run["scenario"], run["mode"], run["role"])
            != (method, case["id"], "in-n4a", "binding")
            or measured["host"] != host
            or measured["sdk"] != "dag-ml"
            or not measured["sdk_version"]
            or measured["cold_replay"] is not True
            or recipe["engine"] != "dag-ml"
            or recipe["language"] != language
            or record["datasetSha256"] != primary["datasetSha256"]
            or measured["input_archive_sha256"] != primary["sha256"]
            or measured["library_revision"] != runtime["library_revision"]
            or recipe["pipeline"] != primary["recipe"]["pipeline"]
            or replay_schedule != plans
        ):
            raise ValueError(
                f"{path}: stack host archive does not match the recorded pipeline"
            )
        if host == "wasm":
            sources = {
                other["sha256"]
                for other in records
                if other["run"]["runtime"].get("host") != "wasm"
            }
            if (
                measured["plan_archive_sha256"] not in sources
                or not measured.get("dagWasmSha256")
                or any("meta_search" in plan for plan in replay_schedule)
                and not measured.get("dagControllerSha256")
                or not measured.get("methodsWasmSha256")
                or measured["methods_version"] != runtime["methods_version"]
            ):
                raise ValueError(f"{path}: missing WASM stack runtime or matching plan")
        elif (
            measured["native_library_sha256"] != runtime["native_library_sha256"]
            or not measured.get("role_worker_sha256")
            or not measured.get("dag_cli_sha256")
            or host.startswith("rust_")
            and measured.get("methods_binding_linkage") != host.removeprefix("rust_")
        ):
            raise ValueError(f"{path}: the stack host loaded a different runtime")
        check_campaigns(record)
        native_error = stack_delta(record, primary)
        reference_error = stack_delta(record, reference)
        if max(native_error, reference_error) > tolerance:
            raise ValueError(
                f"{path}: the measured stack difference exceeds {tolerance:g}"
            )
        metric = "Maximum absolute prediction difference"
        rows.append(
            {
                "name": label,
                "version": runtime["methods_version"],
                "language": language,
                "status": "measured",
                "symbol": method,
                "implementationType": "binding",
                "bindingRoute": route,
                "nativeCheck": "pass",
                "nativeDelta": {
                    "metric": metric,
                    "value": native_error,
                    "tolerance": tolerance,
                },
                "referenceCheck": "pass",
                "referenceArchiveSha256": reference["sha256"],
                "referenceDelta": {
                    "metric": metric,
                    "value": reference_error,
                    "tolerance": tolerance,
                },
                "note": "The DAG-ML SDK executes the archived stack schedule and refits the owner roles.",
            }
        )
        links.append({"label": f"{label} SDK archive", "path": path.as_posix()})
    return rows, links


def stack_recordings(roots):
    """Index the host archives by the method and case in their run records."""
    recordings = defaultdict(list)
    for path in sorted(
        {path for root in roots for path in root.rglob("dag-stack-*.n4a")}
    ):
        with ZipFile(path) as archive:
            run = json.loads(archive.read("run.json"))
        recordings[run["method"], run["scenario"]].append(path)
    return recordings


def stage_stack_hosts(stage, catalog, roots, sdk, node):
    """Attach the verified routes to their existing stack cases."""
    used = set()
    discovered = stack_recordings(roots)
    count = 0
    for method in set(catalog) & set(METHODS):
        entry = catalog[method]
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        for case in entry["cases"]:
            key = method, case["id"]
            sources = discovered.get(key)
            if not sources:
                continue
            if case.get(FIELD) or len({path.name for path in sources}) != len(sources):
                raise ValueError(
                    f"{method}/{case['id']}: a stack host was already recorded"
                )
            used.add(key)
            folder = Path(case["native"]).parent
            case[FIELD] = [
                (folder / path.name).as_posix()
                for path in sorted(sources, key=lambda source: source.name)
            ]
            for source in sources:
                shutil.copyfile(source, stage / folder / source.name)
            variants, links = stack_host_rows(stage, method, case, sdk, node)
            scenarios[case["id"]]["variants"].extend(variants)
            case.setdefault("variantArchives", []).extend(links)
            count += len(links)
    if used != set(discovered) or not discovered:
        raise ValueError("Some stack host recordings have no indexed SDK case")
    return count
