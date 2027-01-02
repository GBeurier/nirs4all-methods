# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Pair filter fit and mask clocks on the frozen campaign fixtures."""

import argparse
import gzip
import json
import math
import os
import platform
import subprocess
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from n4m._ffi import library_path
from n4m.roles import _base as native
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import run_filter_qualification as retention
from benchmarks.cross_binding import run_selector_qualification as selection
from benchmarks.cross_binding import spectral_estimator_probe as probe
from benchmarks.cross_binding.augmentation_timing import pinned_cpu
from benchmarks.cross_binding.category_timing_receipts import SCHEMA
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
    repeated_call,
)
from benchmarks.cross_binding.remeasure_cli_pairs import digest, timing_pair

ROW_SCOPE = "Fit the calibration filter and compute its keep mask"
COLUMN_SCOPE = "Fit the calibration selector and compute its column support"
PIPELINE_SCOPE = "Run the public SDK recipe and capture the ordered output"
COMPOSITE = "filters.composite"
VARIANCE = "filters.variance"


def load_json(path):
    if path.suffix == ".gz":
        with gzip.open(path) as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def filter_fixtures(source, scopes):
    """Resolve the original recipe pair and verify the archived input bytes."""
    for method in dict.fromkeys(scope["method"] for scope in scopes):
        directory = source / method
        index = load_json(directory / "comparison-index.json")
        if index["method_id"] != method:
            raise ValueError(f"{directory} does not contain {method}")
        cases = {case["id"]: case for case in index["cases"]}
        for scope in (item for item in scopes if item["method"] == method):
            recipes = {}
            for record in cases[scope["scenario"]]["runs"]:
                role = record["role"]
                if role not in ("binding", "reference"):
                    continue
                with ZipFile(directory / record["archive"]) as archive:
                    data = archive.read("dataset.json")
                    if sha256(data).hexdigest() != scope["fixture_sha256"]:
                        raise ValueError(
                            f"{method}/{scope['scenario']}/{role}: different dataset"
                        )
                    recipes[role] = json.loads(archive.read("recipe.json"))
            if set(recipes) != {"binding", "reference"}:
                raise ValueError(
                    f"{method}/{scope['scenario']}: incomplete recipe pair"
                )
            for role, recipe in recipes.items():
                step = recipe["pipeline"][0]
                if (step["method"], step["operand"]) != (method, role):
                    raise ValueError(
                        f"{method}/{scope['scenario']}/{role}: wrong fitted operator"
                    )
            if (
                recipes["binding"]["pipeline"][0]["params"]
                != recipes["reference"]["pipeline"][0]["params"]
            ):
                raise ValueError(
                    f"{method}/{scope['scenario']}: different filter parameters"
                )
            yield scope, json.loads(data), recipes


def column_output(inputs, support):
    query = inputs["evaluate"]
    columns = np.flatnonzero(support)
    return {
        "name": "selected-spectra",
        "sample_ids": query["sample_ids"],
        "values": np.asarray(query["x"], dtype=np.float32)[:, columns].tolist(),
        "selected_columns": columns.tolist(),
    }


def row_output(inputs, mask):
    ids = inputs["fit"]["sample_ids"]
    return {
        "name": "calibration-keep-mask",
        "input_partition": "fit",
        "sample_ids": ids,
        "values": mask.tolist(),
        "retained_ids": [name for name, keep in zip(ids, mask, strict=True) if keep],
    }


def native_calls(method):
    if method in selection.COLUMN_REFERENCES:
        return ("n4m_estimator_fit",)
    if method == COMPOSITE:
        return (
            "n4m_outlier_detection_high_leverage_fit",
            "n4m_outlier_detection_composite_apply",
        )
    return ("n4m_estimator_fit", "n4m_estimator_apply_mask")


def scope_for(method):
    return COLUMN_SCOPE if method in selection.COLUMN_REFERENCES else ROW_SCOPE


def sample_receipt(trials, scope):
    clocks = {
        arm: {
            "warmup_ms": [ms for _, ms in rows[:WARMUPS]],
            "samples_ms": [ms for _, ms in rows[WARMUPS:]],
        }
        for arm, rows in trials.items()
    }
    return {
        "scope": scope,
        "samples": len(next(iter(clocks.values()))["samples_ms"]),
        "clock_samples": clocks,
        **{f"{arm}_ms": median(values["samples_ms"]) for arm, values in clocks.items()},
    }


def measure_cli(args, scope, inputs, recipes):
    method = scope["method"]
    fit = inputs["fit"]
    x, y = (
        np.asarray(fit[key], dtype=np.float32).astype(np.float64) for key in ("x", "y")
    )
    params = recipes["reference"]["pipeline"][0]["params"]
    columns = method in selection.COLUMN_REFERENCES
    target = y if method in {"filters.y_outlier", "filters.correlation"} else None
    if columns:
        capture = column_output

        def reference():
            return selection.column_filter_support(method, x, y, params["threshold"])
    else:
        capture = row_output

        def reference():
            return retention.reference_mask(method, x, y, params)

    def native_trial():
        timings = []
        mask, _ = probe.probe_transform(
            args.probe,
            args.library,
            args.revision,
            args.version,
            method,
            params
            if columns
            else retention.CppSampleFilter.probe_params(method, params),
            x,
            None if columns else x,
            target,
            None,
            False,
            evaluation_target=target if method == "filters.y_outlier" else None,
            threads=1,
            role="selected_indices" if columns else "transform",
            operator_trials=repeats,
            operator_measurements=timings,
            session=session,
        )
        shape = (1, x.shape[1]) if columns else (len(x), 1)
        if (
            mask.shape != shape
            or not np.isin(mask, [0, 1]).all()
            or len(timings) != repeats
        ):
            raise ValueError(f"{method}: bad native filter observation")
        return capture(inputs, mask.ravel().astype(bool)), mean(timings)

    def reference_trial():
        if method == VARIANCE:
            estimators = [
                selection.VarianceThreshold(threshold=params["threshold"])
                for _ in range(repeats)
            ]
            duration = 0
            for estimator in estimators:
                started = perf_counter_ns()
                observed = selection.variance_filter_support(x, estimator)
                duration += perf_counter_ns() - started
                mask = observed
            elapsed = duration / 1e6 / repeats
        else:
            mask, elapsed = repeated_call(reference, repeats)
        return capture(inputs, mask), elapsed

    with probe.OperatorProbeSession(env=os.environ.copy()) as session:
        repeats = 1
        operations = {"native": native_trial, "reference": reference_trial}
        pilot = paired_trials(operations, 3)
        fastest, slowest = sorted(
            median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
        )
        repeats = max(1, min(256, math.ceil(2 / fastest), math.floor(25 / slowest)))
        trials = paired_trials(operations, args.cli_samples)

    boundary = (
        scope_for(method)
        + " on prepared inputs. Excludes transport, projection and output capture."
    )
    pair = timing_pair(scope, trials, operation=boundary, warmups=WARMUPS)
    return {
        "method": method,
        **pair,
        **sample_receipt(trials, boundary),
        "protocol": "paired-filter-operation-v1",
        "order": ORDER,
        "calls_per_sample": repeats,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "native_threads": 1,
        "native_call": " + ".join(native_calls(method)),
        "native_revision": args.revision,
        "native_version": args.version,
        "native_library_sha256": args.library_sha256,
        "native_executable_sha256": args.probe_sha256,
        "reference_call": recipes["reference"]["pipeline"][0]["operator"],
        "reference_runtime": {
            name: version(name) for name in ("numpy", "scipy", "scikit-learn")
        },
    }


@contextmanager
def operator_clock(method, arm, fit):
    """Check that the public SDK supplies the recorded operators with their inputs."""
    x, y = (
        np.asarray(fit[key], dtype=np.float32).astype(np.float64) for key in ("x", "y")
    )
    use_y = method in {"filters.y_outlier", "filters.correlation"}
    columns = method in selection.COLUMN_REFERENCES
    measurements = []
    checked = []

    def verify(actual_x, actual_y=None):
        if not np.array_equal(x, actual_x, equal_nan=True) or (
            use_y
            and (
                actual_y is None
                or not np.array_equal(y.ravel(), np.ravel(actual_y), equal_nan=True)
            )
        ):
            raise ValueError(f"{method}/{arm}: different effective SDK inputs")
        checked.append(True)

    def timed(function, *args, **kwargs):
        started = perf_counter_ns()
        result = function(*args, **kwargs)
        measurements.append((perf_counter_ns() - started) / 1e6)
        return result

    with ExitStack() as stack:
        if arm == "reference" and method == VARIANCE:
            operation = selection.variance_filter_support

            def reference_variance(actual_x, estimator):
                verify(actual_x)
                return timed(operation, actual_x, estimator)

            stack.enter_context(
                patch.object(selection, "variance_filter_support", reference_variance)
            )
            expected_inputs, expected_calls = 1, 1
        elif arm == "reference":
            owner, symbol = (
                (selection, "column_filter_support")
                if columns
                else (retention, "reference_mask")
            )
            operation = getattr(owner, symbol)

            def reference(method_id, actual_x, actual_y, params):
                if method_id != method:
                    raise ValueError(f"{method}: observed a different reference filter")
                verify(actual_x, actual_y)
                return timed(operation, method_id, actual_x, actual_y, params)

            stack.enter_context(patch.object(owner, symbol, reference))
            expected_inputs, expected_calls = 1, 1
        else:
            calls = native_calls(method)
            for symbol in calls:
                operation = getattr(native.lib, symbol)
                stack.enter_context(
                    patch.object(
                        native.lib,
                        symbol,
                        lambda *args, run=operation: timed(run, *args),
                    )
                )
            if method == COMPOSITE:
                fit_wrapper = retention.CompositeSampleFilter.fit

                def composite_fit(instance, actual_x, actual_y=None):
                    verify(actual_x, actual_y)
                    return fit_wrapper(instance, actual_x, actual_y)

                stack.enter_context(
                    patch.object(retention.CompositeSampleFilter, "fit", composite_fit)
                )
                mask_type = retention.CompositeSampleFilter
            else:
                fit_wrapper = native._fit_inputs

                def fit_inputs(keep, actual_x, actual_y=None, **options):
                    verify(actual_x, actual_y)
                    return fit_wrapper(keep, actual_x, actual_y, **options)

                stack.enter_context(patch.object(native, "_fit_inputs", fit_inputs))
                mask_type = native.NativeSampleFilter
            if not columns:
                original_mask = mask_type.get_mask

                def get_mask(instance, actual_x, actual_y=None):
                    verify(actual_x, actual_y)
                    return original_mask(instance, actual_x, actual_y)

                stack.enter_context(patch.object(mask_type, "get_mask", get_mask))
            expected_inputs, expected_calls = 1 if columns else 2, len(calls)
        yield measurements
    if len(checked) != expected_inputs or len(measurements) != expected_calls:
        raise ValueError(
            f"{method}/{arm}: expected {expected_inputs} inputs and {expected_calls} calls, observed {len(checked)} and {len(measurements)}"
        )


def measure_sdk(args, scope, inputs, recipes, pair):
    method, scenario = scope["method"], scope["scenario"]
    operation = (
        selection.sdk_select
        if method in selection.COLUMN_REFERENCES
        else retention.sdk_filter
    )
    runs = {run["id"]: run for run in scope["runs"] if run["mode"] == "sdk"}
    executed = {}

    def pipeline(arm):
        output, result, elapsed = operation(scenario, inputs, recipes[arm])
        run = runs[pair[arm]]
        observed = digest(output)
        execution = result["sdk_execution"]
        recipe = execution["recipe_sha256"]
        if observed != run["output_sha256"]:
            raise ValueError(f"{method}/{scenario}/{arm}: different ordered SDK output")
        if (
            recipe != run["recipe_sha256"]
            or recipe != sha256(execution["recipe"].encode()).hexdigest()
        ):
            raise ValueError(
                f"{method}/{scenario}/{arm}: different executed SDK recipe"
            )
        executed[arm] = {"output_sha256": observed, "recipe_sha256": recipe}
        return output, elapsed

    def fitted_filter(arm):
        with operator_clock(method, arm, inputs["fit"]) as durations:
            _, wall = pipeline(arm)
        return wall, sum(durations)

    arms = ("binding", "reference")
    method_trials = paired_trials(
        {arm: lambda arm=arm: fitted_filter(arm) for arm in arms}, args.sdk_samples
    )
    pipeline_trials = paired_trials(
        {arm: lambda arm=arm: pipeline(arm) for arm in arms}, args.sdk_samples
    )
    return {
        "method": method,
        "fixture": scenario,
        "fixture_sha256": scope["fixture_sha256"],
        **{arm: pair[arm] for arm in arms},
        "executed": executed,
        "calls": {
            "binding": " + ".join(native_calls(method)),
            "reference": recipes["reference"]["pipeline"][0]["operator"],
        },
        "operator": sample_receipt(
            method_trials, scope_for(method) + " inside the public SDK"
        ),
        "pipeline": sample_receipt(pipeline_trials, PIPELINE_SCOPE),
        "shared_ms": mean(
            wall - elapsed
            for rows in method_trials.values()
            for wall, elapsed in rows[WARMUPS:]
        ),
    }


def main():
    import nirs4all

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "sdk-timings", "source", "probe", "library", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--cli-samples", type=int, default=30)
    parser.add_argument("--sdk-samples", type=int, default=5)
    parser.add_argument("--mode", choices=("both", "cli", "sdk"), default="both")
    parser.add_argument("--method", action="append", default=[])
    args = parser.parse_args()
    args.library, args.probe = args.library.resolve(), args.probe.resolve()
    args.library_sha256 = sha256(args.library.read_bytes()).hexdigest()
    args.probe_sha256 = sha256(args.probe.read_bytes()).hexdigest()
    if args.mode != "cli" and Path(library_path()).resolve() != args.library:
        raise ValueError("The SDK loaded a different native library")
    campaign = load_json(args.campaign)
    scopes = [
        scope
        for scope in campaign["scopes"]
        if scope["method"].startswith("filters.")
        and (not args.method or scope["method"] in args.method)
    ]
    if not scopes:
        raise ValueError("No matching filter timing fixtures")
    archived = load_json(args.sdk_timings)
    campaign_digest = sha256(args.campaign.read_bytes()).hexdigest()
    if archived["campaign_sha256"] != campaign_digest:
        raise ValueError("The campaign cannot be paired with the archived SDK timings")
    pairs = {
        (case["method"], case["fixture"], case["fixture_sha256"]): case["pairs"]
        for case in archived["cases"]
    }
    runtime = {
        "python": platform.python_version(),
        "nirs4all": nirs4all.__version__,
        **{name: version(name) for name in ("numpy", "scipy", "scikit-learn")},
        "library_sha256": args.library_sha256,
        "library_revision": args.revision,
        "library_version": args.version,
    }
    sdk_root = Path(nirs4all.__file__).resolve().parents[1]
    if (sdk_root / ".git").exists():
        git = ["git", "-C", str(sdk_root)]
        if subprocess.check_output(
            [*git, "status", "--porcelain", "--", "nirs4all"], text=True
        ).strip():
            raise ValueError("The timed SDK source contains uncommitted changes")
        runtime["sdk_source_revision"] = subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip()
    cli, sdk, excluded = [], [], []
    fixtures = list(filter_fixtures(args.source, scopes))
    with pinned_cpu(), threadpool_limits(limits=1):
        for scope, inputs, recipes in fixtures:
            key = scope["method"], scope["scenario"], scope["fixture_sha256"]
            identity = dict(
                zip(("method", "fixture", "fixture_sha256"), key, strict=True)
            )
            if args.mode != "sdk":
                try:
                    cli.append(measure_cli(args, scope, inputs, recipes))
                except (ValueError, RuntimeError) as error:
                    excluded.append({**identity, "mode": "cli", "reason": str(error)})
                    print("CLI refused", *key[:2], str(error), flush=True)
                else:
                    print("CLI", *key[:2], flush=True)
            if args.mode != "cli":
                [pair] = pairs[key]
                try:
                    sdk.append(
                        {
                            **measure_sdk(args, scope, inputs, recipes, pair),
                            "runtime": runtime,
                        }
                    )
                except (ValueError, RuntimeError) as error:
                    excluded.append({**identity, "mode": "sdk", "reason": str(error)})
                    print("SDK refused", *key[:2], str(error), flush=True)
                else:
                    print("SDK", *key[:2], flush=True)
    receipt = {
        "schema": SCHEMA,
        "category": "filters",
        "campaign_sha256": campaign_digest,
        "sdk_timings_sha256": sha256(args.sdk_timings.read_bytes()).hexdigest(),
        "cli": cli,
        "sdk": sdk,
        "excluded": excluded,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        gzip.compress((json.dumps(receipt, sort_keys=True) + "\n").encode(), mtime=0)
    )
    print(f"{len(cli)} CLI, {len(sdk)} SDK, {len(excluded)} exclusions")


if __name__ == "__main__":
    main()
