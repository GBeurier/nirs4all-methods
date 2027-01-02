# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Remeasure archived splitter pairs against their exact fit cohorts and fold outputs."""

import argparse
import gzip
import json
import math
import platform
import subprocess
from contextlib import ExitStack, contextmanager
from functools import partial
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import scipy
from n4m import library_path
from n4m.roles import _base as native_roles
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import run_splitter_qualification as splitters
from benchmarks.cross_binding.augmentation_timing import pinned_cpu, worker
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
    repeated_call,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualify_registry_splitters import R_PINS, RSCRIPT
from benchmarks.cross_binding.remeasure_cli_pairs import digest, timing_pair
from benchmarks.cross_binding.run_standalone_originals import mat

R_METHODS = {"kennard_stone", "split_splitter"}
CLI_SCOPE = (
    "Allocate every ordered train and validation fold from prepared calibration inputs"
)
SDK_SCOPE = "Public Python nirs4all.run of the split and fold capture recipe"
SDK_METHOD_SCOPE = "Allocate every ordered train and validation fold from prepared calibration inputs within nirs4all.run"
R_DRIVER = (
    Path(__file__).with_name("qualification_drivers") / "splitter_timing_reference.R"
)


def files_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fixture(scope, root):
    folder = root / scope["method"] / scope["scenario"]
    inputs, recipes = {}, {}
    for arm, route in (("binding", "methods"), ("reference", "reference")):
        with ZipFile(folder / f"python-sdk-{route}.n4a") as saved:
            data = saved.read("dataset.json")
            if sha256(data).hexdigest() != scope["fixture_sha256"]:
                raise ValueError(
                    f"{arm}: the archive names another calibration fixture"
                )
            inputs[arm] = json.loads(data)
            recipes[arm] = json.loads(saved.read("recipe.json"))
    return inputs["binding"], recipes


def manifest_fixture(scope, root, entry):
    routes = {route["route"]: route for route in entry["routes"]}
    inputs, recipes = {}, {}
    for arm, route in (("binding", "methods"), ("reference", "reference")):
        record = routes[route]
        if record["dataset"]["sha256"] != scope["fixture_sha256"]:
            raise ValueError(f"{arm}: the manifest names another calibration fixture")
        inputs[arm] = read_record(root, record["dataset"])
        recipes[arm] = read_record(root, record["recipe"])
    return inputs["binding"], recipes


def canonical_folds(folds, ids):
    result = []
    for index, (train, validation) in enumerate(folds):
        rows = [*train, *validation]
        if len(rows) != len(ids) or set(rows) != set(range(len(ids))):
            raise ValueError("Fold does not partition the calibration fixture")
        ranks = [0] * len(ids)
        for rank, row in enumerate(train, 1):
            ranks[row] = rank
        for rank, row in enumerate(validation, 1):
            ranks[row] = -rank
        result.append(
            {
                "name": f"fold-{index}",
                "input_partition": "fit",
                "sample_ids": ids,
                "values": ranks,
            }
        )
    return result


def clocks(trials):
    return {
        arm: {
            "warmup_ms": [ms for _, ms in items[:WARMUPS]],
            "samples_ms": [ms for _, ms in items[WARMUPS:]],
        }
        for arm, items in trials.items()
    }


def kennard_stone_compute_clock(pair):
    """Retain the complete stock call and isolate its explicitly forced collection."""
    stock = pair["clock_samples"]["reference"]
    collection = {
        "warmup_ms": pair["reference_forced_gc_warmup_ms"],
        "samples_ms": pair["reference_forced_gc_ms"],
    }
    compute = {
        key: [elapsed - gc for elapsed, gc in zip(values, collection[key], strict=True)]
        for key, values in stock.items()
    }
    if not all(
        ms > 0
        for value in (compute, collection)
        for row in value.values()
        for ms in row
    ):
        raise ValueError(
            "Invalid prospectr compute and forced garbage collection clocks"
        )
    return {
        **pair,
        "scope": CLI_SCOPE
        + ", with prospectr's explicitly forced garbage collection recorded separately",
        "reference_ms": median(compute["samples_ms"]),
        "clock_samples": {**pair["clock_samples"], "reference": compute},
        "reference_stock_call": {**stock, "median_ms": pair["reference_ms"]},
    }


def prepared_inputs(inputs, node):
    fit = inputs["fit"]
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    y = (
        None
        if node["adapter"] == "x-only"
        else np.asarray(fit["y"], dtype=np.float32)
        .astype(np.float64)
        .reshape(len(x), -1)
    )
    groups = np.asarray(fit["groups"], dtype=np.int64) if node.get("group_by") else None
    return x, y, groups


def cli_pair(scope, inputs, recipes, native, r_worker, provenance, runtime, samples):
    method = scope["method"].removeprefix("splitters.")
    scenario = scope["scenario"]
    binding, reference = (
        recipes[arm]["pipeline"][0] for arm in ("binding", "reference")
    )
    for field in ("method", "params", "group_by"):
        if binding.get(field) != reference.get(field):
            raise ValueError(f"The prepared splitter arms disagree on {field}")
    x, y, groups = prepared_inputs(inputs, binding)
    ids = inputs["fit"]["sample_ids"]
    operands = {"X": mat(x)}
    if y is not None:
        operands["Y"] = mat(y)
    if groups is not None:
        operands["groups"] = groups.tolist()
    request = {
        "id": scenario,
        "op": "procedure",
        "method_id": scope["method"],
        "params": binding["params"],
        "inputs": operands,
        "operator_clock": True,
    }
    repeats = 1
    gc_samples, draw_samples = [], []

    def native_call():
        result = native(encoded)
        if (
            result["status"],
            result["id"],
            result["symbols"][0],
            result["operator_calls"],
        ) != (
            "ok",
            scenario,
            "n4m_procedure_run",
            repeats,
        ):
            raise ValueError(
                f"Native worker returned an unexpected splitter result: {result}"
            )
        return canonical_folds(result["outputs"]["folds"], ids), result[
            "operator_ms"
        ] / repeats

    if method in R_METHODS:
        ref_runtime, r = r_worker
        params = reference["params"]
        prepared = r(json.dumps({"op": "prepare", "X": x.tolist()}, allow_nan=False))
        if prepared["input_sha256"] != splitters.splitter_input_sha256(x):
            raise ValueError("The R reference decoded different calibration inputs")

        def reference_call():
            starts = []
            draw_ms = 0.0
            if method == "split_splitter":
                for _ in range(repeats):
                    started = perf_counter_ns()
                    start = (
                        int(np.random.default_rng(params["seed"]).random() * len(x)) + 1
                    )
                    draw_ms += (perf_counter_ns() - started) / 1e6
                    starts.append(start)
            result = r(
                json.dumps(
                    {
                        "op": "run",
                        "method": method,
                        "params": params,
                        "repetitions": repeats,
                        "starts": starts,
                    }
                )
            )
            if result["operator_calls"] != repeats:
                raise ValueError(
                    "The R worker timed a different number of splitter calls"
                )
            gc_samples.append(result["forced_gc_ms"] / repeats)
            draw_samples.append(draw_ms / repeats)
            return canonical_folds(result["folds"], ids), (
                draw_ms + result["operator_ms"]
            ) / repeats
    else:
        ref_runtime = runtime
        splitter = splitters.IndependentSplitter(
            method,
            reference["params"],
            reference.get("quantile_method"),
        )

        def compute():
            return list(splitter.split_prepared(x, y, groups))

        def reference_call():
            folds, elapsed = repeated_call(compute, repeats)
            return canonical_folds(folds, ids), elapsed

    operations = {"native": native_call, "reference": reference_call}
    with patch.object(
        splitters,
        "sklearn_kmeans",
        partial(splitters.sklearn_kmeans, limit_threads=False),
    ):
        encoded = json.dumps(request, allow_nan=False)
        if method != "kennard_stone":
            pilot = paired_trials(operations, 3)
            fastest, slowest = sorted(
                median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
            )
            repeats = max(1, min(256, math.ceil(2 / fastest), math.floor(25 / slowest)))
            gc_samples.clear()
            draw_samples.clear()
        encoded = json.dumps(
            {**request, "operator_repetitions": repeats}, allow_nan=False
        )
        trials = paired_trials(operations, samples)
    extra = {}
    if method == "kennard_stone":
        extra["reference_forced_gc_ms"] = gc_samples[WARMUPS:]
        extra["reference_forced_gc_warmup_ms"] = gc_samples[:WARMUPS]
    if method == "split_splitter":
        extra["reference_shared_start_ms"] = draw_samples[WARMUPS:]
        extra["reference_shared_start_warmup_ms"] = draw_samples[:WARMUPS]
    pair = {
        **timing_pair(scope, trials, operation=CLI_SCOPE, warmups=WARMUPS),
        **provenance,
        **extra,
        "method": scope["method"],
        "clock_samples": clocks(trials),
        "order": ORDER,
        "calls_per_sample": repeats,
        "native_call": "n4m_procedure_run",
        "reference_call": reference["operator"],
        "reference_runtime": ref_runtime,
    }
    return kennard_stone_compute_clock(pair) if method == "kennard_stone" else pair


def group_partition(groups):
    if groups is None:
        return None
    labels = {}
    return [labels.setdefault(value, len(labels)) for value in groups]


@contextmanager
def sdk_operator_clock(arm, inputs, node):
    expected_x, expected_y, expected_groups = prepared_inputs(inputs, node)
    group_ids = group_partition(expected_groups)
    times, checks = [], []

    def check_inputs(x, y, groups):
        if (
            not np.array_equal(x, expected_x)
            or (
                expected_y is not None
                and not np.array_equal(np.asarray(y).reshape(len(x), -1), expected_y)
            )
            or group_partition(groups) != group_ids
        ):
            raise ValueError(
                f"{arm}: SDK splitter received different calibration rows, targets or groups"
            )
        checks.append(True)

    def timed(function, *args):
        started = perf_counter_ns()
        output = function(*args)
        times.append((perf_counter_ns() - started) / 1e6)
        return output

    with ExitStack() as stack:
        if arm == "binding":
            prepare, run = native_roles._fit_inputs, native_roles.lib.n4m_procedure_run

            def fit_inputs(keep, X, y=None, **options):
                check_inputs(X, y, options.get("groups"))
                return prepare(keep, X, y, **options)

            stack.enter_context(patch.object(native_roles, "_fit_inputs", fit_inputs))
            stack.enter_context(
                patch.object(native_roles.lib, "n4m_procedure_run", partial(timed, run))
            )
        else:
            reference = splitters.IndependentSplitter.split_prepared

            def prepared(self, x, y, groups=None):
                check_inputs(x, y, groups)
                return iter(timed(lambda: list(reference(self, x, y, groups))))

            stack.enter_context(
                patch.object(splitters.IndependentSplitter, "split_prepared", prepared)
            )
            stack.enter_context(
                patch.object(
                    splitters,
                    "sklearn_kmeans",
                    partial(splitters.sklearn_kmeans, limit_threads=False),
                )
            )
        yield times
    if len(checks) != 1 or len(times) != 1:
        raise ValueError(f"{arm}: expected exactly one matching SDK splitter call")


def sdk_pair(scope, inputs, recipes, runtime, samples):
    runs = {
        run["role"]: run
        for run in scope["runs"]
        if run["id"] in {"sdk-methods", "sdk-reference"}
    }
    executed = {}

    def operation(arm):
        result, record, elapsed = splitters.sdk_split(
            scope["scenario"], inputs, recipes[arm]
        )
        execution = record["sdk_execution"]
        run = runs[arm]
        identity = {
            "recipe_sha256": sha256(execution["recipe"].encode()).hexdigest(),
            "output_sha256": digest(result),
        }
        if execution["recipe_sha256"] != identity["recipe_sha256"] or any(
            value != run[key] for key, value in identity.items()
        ):
            raise ValueError(
                f"{arm}: the SDK replay differs from the archived recipe or fold output"
            )
        executed[arm] = identity
        return None, elapsed

    def method_trial(arm):
        with sdk_operator_clock(
            arm, inputs, recipes["binding"]["pipeline"][0]
        ) as times:
            _, wall = operation(arm)
        return wall, times[0]

    operator = paired_trials({arm: partial(method_trial, arm) for arm in runs}, samples)
    pipeline = paired_trials({arm: partial(operation, arm) for arm in runs}, samples)

    def record(trials, scope):
        values = clocks(trials)
        return {
            "scope": scope,
            "samples": samples,
            "clock_samples": values,
            "order": "binding-first then reference-first, alternating",
            **{f"{arm}_ms": median(rows["samples_ms"]) for arm, rows in values.items()},
        }

    return {
        "method": scope["method"],
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "binding": runs["binding"]["id"],
        "reference": runs["reference"]["id"],
        "executed": executed,
        "runtime": runtime,
        "pipeline": record(pipeline, SDK_SCOPE),
        "operator": record(operator, SDK_METHOD_SCOPE),
        "calls": {
            "binding": "n4m_procedure_run",
            "reference": recipes["reference"]["pipeline"][0]["operator"],
        },
        "shared_ms": mean(
            wall - elapsed
            for rows in operator.values()
            for wall, elapsed in rows[WARMUPS:]
        ),
    }


def sdk_runtime(runtime):
    import nirs4all

    root = Path(nirs4all.__file__).resolve().parents[1]
    git = ["git", "-C", str(root)]
    if subprocess.check_output(
        [*git, "status", "--porcelain", "--", "nirs4all"], text=True
    ).strip():
        raise ValueError("The timed SDK source contains uncommitted changes")
    return {
        **runtime,
        "nirs4all": nirs4all.__version__,
        "sdk_source_revision": subprocess.check_output(
            [*git, "rev-parse", "HEAD"], text=True
        ).strip(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "out", "library", "runner"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    fixtures = parser.add_mutually_exclusive_group(required=True)
    fixtures.add_argument("--manifest", type=Path)
    fixtures.add_argument("--archive", type=Path)
    parser.add_argument("--rscript", default=RSCRIPT)
    parser.add_argument("--mode", choices=("cli", "sdk"), required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--scenario", action="append", default=[])
    args = parser.parse_args()
    manifest = (
        {
            (entry["method"], entry["scenario"]): entry
            for entry in json.loads(args.manifest.read_bytes())["scenarios"]
        }
        if args.manifest
        else None
    )
    campaign = args.campaign.read_bytes()
    scopes = [
        scope
        for scope in json.loads(gzip.decompress(campaign))["scopes"]
        if scope["method"].startswith("splitters.")
        and (
            not args.method or scope["method"].removeprefix("splitters.") in args.method
        )
        and (not args.scenario or scope["scenario"] in args.scenario)
    ]
    if not scopes:
        raise ValueError("The campaign selection contains no splitter fixtures")
    runtime = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": version("scikit-learn"),
        "library_sha256": files_sha(args.library),
    }
    receipt = {
        "campaign_sha256": sha256(campaign).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    with ExitStack() as stack:
        cpu = stack.enter_context(pinned_cpu())
        stack.enter_context(threadpool_limits(limits=1))
        if args.mode == "cli":
            identity, native = stack.enter_context(
                worker([str(args.runner.resolve()), "--single-thread"])
            )
            if Path(identity["library_path"]).resolve() != args.library.resolve():
                raise ValueError(
                    "The splitter worker loaded a different native library"
                )
            provenance = {
                "native_library_sha256": runtime["library_sha256"],
                "native_executable_sha256": files_sha(args.runner),
                "native_revision": identity["git_revision"],
                "native_version": identity["version"],
                "cpu_affinity": [cpu],
                "native_threads": 1,
            }
            r_worker = None
            if any(
                scope["method"].removeprefix("splitters.") in R_METHODS
                for scope in scopes
            ):
                r_worker = stack.enter_context(
                    worker([args.rscript, "--vanilla", str(R_DRIVER)])
                )
                for package, version_pin in R_PINS.items():
                    if (
                        r_worker[0]["R" if package == "base" else package]
                        != version_pin
                    ):
                        raise ValueError(
                            f"The R splitter worker uses another {package} version"
                        )
        else:
            if Path(library_path()).resolve() != args.library.resolve():
                raise ValueError("The SDK loaded a different native library")
            runtime = {
                **sdk_runtime(runtime),
                "cpu_affinity": [cpu],
                "native_threads": 1,
            }
        for scope in scopes:
            if args.mode == "sdk":
                canonical = [
                    run
                    for run in scope["runs"]
                    if run["id"] in {"sdk-methods", "sdk-reference"}
                ]
                if len(canonical) != 2 or any(
                    run.get("entry_point") != "nirs4all.run" for run in canonical
                ):
                    receipt["excluded"].append(
                        {
                            "method": scope["method"],
                            "fixture": scope["scenario"],
                            "fixture_sha256": scope["fixture_sha256"],
                            "mode": "sdk",
                            "reason": (
                                "The archived native R SDK recipe captures folds during nirs4all_native_split. "
                                "The canonical R reference fits a ranking controller and calls nirs4all_predict "
                                "to retrieve ranks. The retained Python recipe has a different identity."
                            ),
                        }
                    )
                    continue
            if manifest is None:
                inputs, recipes = fixture(scope, args.archive)
            else:
                key = scope["method"], scope["scenario"]
                inputs, recipes = manifest_fixture(
                    scope, args.manifest.parent, manifest[key]
                )
            try:
                if args.mode == "cli":
                    pair = cli_pair(
                        scope,
                        inputs,
                        recipes,
                        native,
                        r_worker,
                        provenance,
                        runtime,
                        args.samples,
                    )
                else:
                    pair = sdk_pair(scope, inputs, recipes, runtime, args.samples)
            except (ValueError, KeyError) as error:
                raise ValueError(
                    f"{scope['method']} / {scope['scenario']}: {error}"
                ) from error
            receipt[args.mode].append(pair)
    args.out.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    print(
        f"{len(receipt[args.mode])} paired splitter {args.mode} fixtures, {len(receipt['excluded'])} excluded"
    )


if __name__ == "__main__":
    main()
