# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Decompose paired Python SDK timings of sealed campaign fixtures.

The same-SDK timing receipt reports one end-to-end clock per arm. This tool
replays both arms through the same public driver, checks every output against
the archived observation, and splits the clocked window into the operator's
own ``fit``/``transform`` calls, the observer capture, the SDK orchestration
around them and the work done after ``nirs4all.run`` returns but before the
clock stops. A separate profiled trial attributes the orchestration share to
the SDK functions that spend it.
"""

import argparse
import cProfile
import gzip
import json
import pstats
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures

SCHEMA = "nirs4all-methods.sdk-timing-decomposition.v1"


class _Clock:
    def __init__(self):
        self.calls = defaultdict(list)

    def add(self, name, elapsed, shape=None):
        self.calls[name].append((elapsed, shape))

    def total(self, name):
        return sum(elapsed for elapsed, _ in self.calls.get(name, ()))


def _wrap(owner, name, clock, label, shape_of=None, when=None):
    original = owner.__dict__[name]

    def wrapper(*args, **kwargs):
        if when is not None and not when():
            return original(*args, **kwargs)
        started = perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            shape = shape_of(args) if shape_of else None
            clock.add(label, (perf_counter() - started) * 1000, shape)

    setattr(owner, name, wrapper)
    return lambda: setattr(owner, name, original)


def _shape(args):
    value = args[1] if len(args) > 1 else None
    return list(np.shape(value)) if value is not None else None


@contextmanager
def instrumented(clock, estimator_types):
    """Clock the operator calls, the capture and the run inside the replay window."""
    import nirs4all
    from nirs4all.pipeline.runner import PipelineRunner

    from benchmarks.cross_binding import run_transform_qualification as transforms

    restore = []
    # The SDK applies generic scikit-learn transformers of its own (for example
    # target bookkeeping), so a binary64-adapted operator only counts the calls
    # made through the adapter that wraps it.
    adapted = [0]
    adapter = not issubclass(estimator_types[0], transforms.SpectraTransformerMixin)
    for kind in estimator_types:
        for name in ("fit", "transform"):
            owner = next(c for c in kind.__mro__ if name in c.__dict__)
            restore.append(
                _wrap(
                    owner, name, clock, f"operator.{name}", _shape,
                    when=(lambda: adapted[0] > 0) if adapter else None,
                )
            )
    for name in ("fit", "transform"):
        original = transforms.Float64Transformer.__dict__[name]

        def entered(*args, _original=original, **kwargs):
            adapted[0] += 1
            try:
                return _original(*args, **kwargs)
            finally:
                adapted[0] -= 1

        setattr(transforms.Float64Transformer, name, entered)
        restore.append(
            lambda name=name, original=original: setattr(
                transforms.Float64Transformer, name, original
            )
        )
        restore.append(
            _wrap(transforms.Float64Transformer, name, clock, f"adapter.{name}", _shape)
        )
    restore.append(_wrap(PipelineRunner, "__init__", clock, "runner.setup"))
    restore.append(
        _wrap(transforms.CaptureSpectra, "execute", clock, "observer.capture")
    )
    original_run = nirs4all.run

    def run(*args, **kwargs):
        started = perf_counter()
        try:
            return original_run(*args, **kwargs)
        finally:
            clock.add("nirs4all.run", (perf_counter() - started) * 1000)

    nirs4all.run = run
    original_directory = transforms.TemporaryDirectory

    class TimedDirectory(original_directory):
        def __exit__(self, *exc):
            started = perf_counter()
            try:
                return super().__exit__(*exc)
            finally:
                clock.add("workspace.cleanup", (perf_counter() - started) * 1000)

    transforms.TemporaryDirectory = TimedDirectory
    try:
        yield
    finally:
        transforms.TemporaryDirectory = original_directory
        nirs4all.run = original_run
        for undo in reversed(restore):
            undo()


def _operator_types(recipe):
    from benchmarks.cross_binding.run_transform_qualification import (
        transform_estimator,
    )

    node = recipe["pipeline"][0]
    estimator = transform_estimator(node["operator"], node["params"])
    return [type(estimator)]


def _package(path, name):
    """The distribution or area that owns a profiled frame."""
    if path == "~":  # native method frames carry their owner in the name
        if "sqlite3" in name:
            return "sqlite3 (workspace store)"
        if "builtins.Py" in name:
            return "polars"
        return "python builtins"
    if "site-packages/" in path:
        return path.split("site-packages/", 1)[1].split("/", 1)[0].split(".", 1)[0]
    if "/benchmarks/cross_binding/" in path:
        return "qualification harness"
    if "/python/nirs4all/" in path:
        return "nirs4all"
    if "/bindings/python/src/n4m/" in path:
        return "n4m"
    return "python stdlib"


def _sdk_profile(profile, limit):
    """Exclusive profiled time per package and the SDK frames with most cumulative time."""
    stats = pstats.Stats(profile)
    exclusive = defaultdict(float)
    rows = []
    for (path, line, name), (_, calls, total, cumulative, _) in stats.stats.items():
        package = _package(path, name)
        exclusive[package] += total * 1000
        if package == "nirs4all":
            module = path.split("/python/nirs4all/", 1)[1]
            rows.append(
                {
                    "function": f"nirs4all/{module}:{line}({name})",
                    "calls": calls,
                    "cumulative_ms": cumulative * 1000,
                }
            )
    rows.sort(key=lambda row: -row["cumulative_ms"])
    return {
        "exclusive_ms_by_package": dict(
            sorted(exclusive.items(), key=lambda item: -item[1])
        ),
        "top_sdk_functions": rows[:limit],
    }


def measure(key, fixture, pair, runs, repetitions, profile_rows):
    from benchmarks.cross_binding.remeasure_python_sdk_pairs import replay

    method, scenario, _ = key
    root, manifest = fixture
    routes = {route["route"]: route for route in manifest["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    recipes = {
        arm: read_record(root, routes[name]["recipe"])
        for arm, name in (("binding", "methods"), ("reference", "reference"))
    }
    trials = {arm: [] for arm in recipes}
    profiles = {}
    for trial in range(repetitions + 2):
        order = ("binding", "reference") if trial % 2 else ("reference", "binding")
        for arm in order:
            clock = _Clock()
            profile = cProfile.Profile() if trial == repetitions + 1 else None
            with instrumented(clock, _operator_types(recipes[arm])):
                if profile:
                    profile.enable()
                output, _, elapsed = replay(
                    scenario, method, manifest.get("operation"), inputs,
                    deepcopy(recipes[arm]),
                )
                if profile:
                    profile.disable()
            digest = sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
            if digest != runs[pair[arm]]["output_sha256"]:
                raise ValueError(f"{arm}: the replay differs from the archived output")
            if profile:
                profiles[arm] = _sdk_profile(profile, profile_rows)
                continue
            if not clock.calls.get("operator.fit") and not clock.calls.get(
                "operator.transform"
            ):
                # The SDK reached the operator through another entry point, so
                # this replay cannot clock its calls.
                raise ValueError(f"{arm}: no fit or transform call of the operator was observed")
            if trial == 0:
                continue  # warm-up
            run_ms = clock.total("nirs4all.run")
            operator = {
                name.split(".", 1)[1]: {
                    "calls": len(clock.calls[name]),
                    "input_shapes": [shape for _, shape in clock.calls[name]],
                    "ms": clock.total(name),
                }
                for name in ("operator.fit", "operator.transform")
                if name in clock.calls
            }
            operator_ms = sum(item["ms"] for item in operator.values())
            capture_ms = clock.total("observer.capture")
            setup_ms = clock.total("runner.setup")
            adapter_ms = clock.total("adapter.fit") + clock.total("adapter.transform")
            trials[arm].append(
                {
                    "receipt_window_ms": elapsed,
                    "nirs4all_run_ms": run_ms,
                    "operator_ms": operator_ms,
                    "operator": operator,
                    "adapter_overhead_ms": adapter_ms - operator_ms if adapter_ms else 0.0,
                    "capture_ms": capture_ms,
                    "runner_setup_ms": setup_ms,
                    "sdk_orchestration_ms": (
                        run_ms - max(adapter_ms, operator_ms) - capture_ms - setup_ms
                    ),
                    "workspace_cleanup_ms": clock.total("workspace.cleanup"),
                    "after_run_ms": elapsed - run_ms,
                }
            )
    arms = {}
    for arm, rows in trials.items():
        summary = {
            field: median(row[field] for row in rows)
            for field in (
                "receipt_window_ms", "nirs4all_run_ms", "operator_ms",
                "adapter_overhead_ms", "capture_ms", "runner_setup_ms",
                "sdk_orchestration_ms", "workspace_cleanup_ms", "after_run_ms",
            )
        }
        summary["operator_calls"] = {
            name: {
                "calls": rows[0]["operator"][name]["calls"],
                "input_shapes": rows[0]["operator"][name]["input_shapes"],
                "median_ms": median(row["operator"][name]["ms"] for row in rows),
            }
            for name in rows[0]["operator"]
        }
        summary["operator"] = recipes[arm]["pipeline"][0]["operator"]
        summary["output_sha256"] = runs[pair[arm]]["output_sha256"]
        summary["profiled_trial"] = profiles[arm]
        arms[arm] = summary
    return {
        "method": method,
        "fixture": scenario,
        "fixture_sha256": key[2],
        "binding": pair["binding"],
        "reference": pair["reference"],
        "samples": repetitions,
        "archived_receipt_ms": {arm: pair[f"{arm}_ms"] for arm in recipes},
        "arms": arms,
    }


def _transform_driver(key, inputs):
    """Whether the public SDK replay of this fixture is the spectral transform driver."""
    if key not in inputs:
        return False
    root, manifest = inputs[key]
    routes = {route["route"]: route for route in manifest["routes"]}
    recipe = read_record(root, routes["methods"]["recipe"])
    method = key[0]
    return (
        manifest.get("operation") not in (
            None, "prediction", "diagnostics", "classification", "folds", "multiblock",
        )
        and not method.startswith(("filters.", "augmentation."))
        and not (method.startswith("selection.") and "operand" in recipe["pipeline"][0])
        and "controller" not in recipe["pipeline"][0]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "sdk_timings", "out"):
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument(
        "--method", action="append", default=[],
        help="Restrict to these methods (default: every Python transform pair)",
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--profile-rows", type=int, default=25)
    args = parser.parse_args()
    raw = args.campaign.read_bytes()
    bundle = json.loads(gzip.decompress(args.sdk_timings.read_bytes()))
    if bundle["campaign_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The SDK timing receipt names another campaign")
    scopes = {
        (case["method"], case["scenario"], case["fixture_sha256"]): {
            run["id"]: run for run in case["runs"]
        }
        for case in json.loads(gzip.decompress(raw))["scopes"]
    }
    inputs = dict(fixtures(args.manifest))
    results = []
    for case in bundle["cases"]:
        key = case["method"], case["fixture"], case["fixture_sha256"]
        if (args.method and key[0] not in args.method) or not _transform_driver(
            key, inputs
        ):
            continue
        for pair in case["pairs"]:
            if "binding_ms" not in pair or scopes[key][pair["reference"]][
                "language"
            ].casefold() != "python":
                continue
            try:
                results.append(
                    measure(
                        key, inputs[key], pair, scopes[key], args.repetitions,
                        args.profile_rows,
                    )
                )
            except (ArithmeticError, KeyError, RuntimeError, TypeError, ValueError) as error:
                print(f"{key[0]}/{key[1]}: {error}", flush=True)
                continue
            arms = results[-1]["arms"]
            print(
                key[0], key[1],
                {arm: round(arms[arm]["receipt_window_ms"], 2) for arm in arms},
                flush=True,
            )
    import platform

    import nirs4all
    from n4m._ffi import library_path

    library = Path(library_path()).resolve()
    receipt = {
        "schema": SCHEMA,
        "campaign_sha256": bundle["campaign_sha256"],
        "sdk_timings_sha256": sha256(args.sdk_timings.read_bytes()).hexdigest(),
        "native_library_sha256": sha256(library.read_bytes()).hexdigest(),
        "nirs4all_version": nirs4all.__version__,
        "host": {"machine": platform.machine(), "processor": platform.processor()},
        "timing_scope": (
            "Instrumented replay of the same public nirs4all JSON recipes; "
            "operator calls are the fit and transform calls of the tested operator"
        ),
        "cases": results,
    }
    text = json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n"
    if args.out.suffix == ".gz":
        args.out.write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        args.out.write_text(text)


if __name__ == "__main__":
    main()
