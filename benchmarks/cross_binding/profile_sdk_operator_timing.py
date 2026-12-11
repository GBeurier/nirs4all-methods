# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Pair operator-only clocks of public SDK replays across every driver.

The same-SDK timing receipt reports one end-to-end clock per arm. This tool
replays both arms of a timed pair through the same public driver used by that
receipt, checks each output against the archived observation digest and the
estimator inputs between arms, and clocks only the calls of the tested
operator inside the replay window:

* Python estimator drivers (prediction, transforms, domain transforms,
  augmentation, splitters, retention filters, classification) clock the
  outermost compute calls (``fit``, ``predict``, ``transform``, ``split``...)
  made on the operator object of each arm. Calls made by the SDK on other
  objects, by the operator on itself, and the binary64 adapters around the
  operator stay outside the clock;
* Python function drivers (diagnostics, multiblock observations, joint
  mixtures) clock the declared callable that computes the arm's result, so
  decoding, input checks, other generator scenarios and output encoding stay
  outside;
* ``--r`` and ``--octave`` rerun the paired R and Octave SDK pipelines of the
  receipt and clock the fit and predict (apply) calls each arm's controller
  makes inside the SDK.

Nothing is subtracted from wall times and no CLI time is reused. A pair is
excluded, with the reason kept in the receipt, when an arm's output differs
from its archive, the arms make different operator calls, the operator starts
a separate process inside its clock, or the reference only returns values
computed before the call. The receipt uses the decomposition schema read by
the documentation; ``--merge`` unions it with ``profile_sdk_pair_timing``.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import inspect
import json
import platform
import subprocess
import sys
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures, replay

SCHEMA = "nirs4all-methods.sdk-timing-decomposition.v1"
COMPUTE = (
    "fit", "transform", "fit_transform", "predict", "fit_predict", "predict_proba",
    "decision_function", "inverse_transform", "transform_with_d", "split",
    "get_mask", "apply", "run", "augment",
)
# Binding calls that read a declared classification field the reference
# returns from its own ``predict``.
OBSERVATION_CALLS = {"decision_function", "predict_proba"}
_HARNESS = "benchmarks.cross_binding."
ESTIMATOR_BOUNDARY = (
    "Outermost compute calls on the operator object of each arm inside the "
    "public SDK run, excluding SDK orchestration, binary64 adapters and capture"
)
FUNCTION_BOUNDARY = (
    "Declared callable computing the arm's result inside the SDK controller, "
    "excluding decoding, input checks, other generator scenarios and encoding"
)
SELECTOR_BOUNDARY = (
    "MeasuredSelector fit and transform in both SDK arms, including the "
    "calibration snapshot and selected column capture"
)


# Names a reference closure may use to wrap values it did not compute.
_PACKAGING = frozenset({
    "np", "numpy", "array", "asarray", "reshape", "atleast_2d", "float", "int", "list",
    "tuple", "T", "ravel", "copy",
})


def precomputed(function):
    """Whether a reference closure only returns values computed before it was called."""
    def names(code):
        found = set(code.co_names) | set(code.co_freevars)
        for constant in code.co_consts:
            if hasattr(constant, "co_names"):
                found |= names(constant)
        return found

    return names(function.__code__) <= _PACKAGING


class Unsupported(ValueError):
    """The route has no separable operator call for this arm."""


class Clock:
    """Outermost clocked calls, by label, for one replay."""

    def __init__(self):
        self.calls = defaultdict(list)
        self.depth = 0
        self.inside = 0  # adapter nesting, when the arm declares an adapter
        self.spawned = []  # processes started inside a clocked call
        self.precomputed = False  # a clocked reference closure returned stored values

    def reset(self):
        self.calls.clear()

    def wrap(self, function, label, gate=None, starts_case=False):
        @wraps(function)
        def clocked(*args, **kwargs):
            if self.depth or (gate is not None and not gate(args)):
                return function(*args, **kwargs)
            if starts_case:
                self.reset()
            self.depth += 1
            shape = _shape(args)
            started = perf_counter()
            try:
                result = function(*args, **kwargs)
                if label.endswith(".split") and inspect.isgenerator(result):
                    # Splitters yield lazily; draw every fold inside the clock.
                    result = iter(list(result))
                return result
            finally:
                self.calls[label].append(((perf_counter() - started) * 1000, shape))
                self.depth -= 1

        return clocked

    def total(self, label=None):
        return sum(
            elapsed
            for name, rows in self.calls.items()
            if label is None or name == label
            for elapsed, _ in rows
        )


def _shape(args):
    for value in args[1:2]:
        shape = np.shape(value) if hasattr(value, "shape") or isinstance(value, list) else None
        return list(shape) if shape else None
    return None


# --- arm operator resolution -------------------------------------------------


def _estimator(kinds, adapters=(), *, operator):
    return {"kind": "estimator", "types": tuple(kinds), "adapters": tuple(adapters), "operator": operator}


def _function(targets, *, operator):
    return {"kind": "function", "targets": list(targets), "operator": operator}


def _type_of(value):
    close = getattr(value, "close", None)
    if callable(close):
        close()
    return type(value)


def _prediction(recipe):
    from benchmarks.cross_binding import run_prediction_qualification as prediction

    learner = recipe["pipeline"][1]
    return _estimator(
        [type(prediction.sdk_model(learner))], [prediction.Float64Regressor],
        operator=learner["operator"],
    )


def _transform(scenario, inputs, recipe):
    from benchmarks.cross_binding import run_transform_qualification as transforms

    node = recipe["pipeline"][0]
    if "controller" in node:
        from benchmarks.cross_binding.run_domain_transform_qualification import (
            domain_estimator,
        )

        return _estimator(
            [_type_of(domain_estimator(node, node["controller"]))], operator=node["operator"]
        )
    if node["operator"] == "specdal.operator.jump_correct":
        specdal = importlib.import_module("specdal.operator")
        return _function([(specdal, "jump_correct", False)], operator=node["operator"])
    kind = type(transforms.transform_estimator(node["operator"], node["params"]))
    # A generic scikit-learn operator is counted only through the binary64
    # adapter that wraps it, because the SDK also applies such transformers.
    adapted = recipe.get("compute_dtype") == "float64" and not issubclass(
        kind, transforms.SpectraTransformerMixin
    )
    adapters = (transforms.Float64Transformer,) if adapted else ()
    return _estimator([kind], adapters, operator=node["operator"])


def _augmentation(scenario, inputs, recipe):
    from benchmarks.cross_binding.run_augmentation_qualification import (
        augmentation_estimator,
    )

    return _estimator(
        [type(augmentation_estimator(scenario, inputs, recipe))],
        operator=recipe["pipeline"][1]["operator"],
    )


def _mixture(recipe):
    from benchmarks.cross_binding import run_mixup_qualification as mixup

    node = recipe["pipeline"][1]
    factory = mixup.METHODS[node["method"]]
    if node["operator"] == f"n4m.roles.{factory.__name__}":
        return _estimator([factory], operator=node["operator"])
    return _function([(mixup, "independent_mix", False)], operator=node["operator"])


def _splitter(inputs, recipe):
    from benchmarks.cross_binding import run_splitter_qualification as splitters

    operator = splitters.splitter_operator(inputs, recipe)
    if isinstance(operator, splitters.XOnlyMethodsSplitter):
        operator = operator.splitter
    return _estimator([type(operator)], operator=recipe["pipeline"][0]["operator"])


def _filter(recipe):
    from benchmarks.cross_binding import run_filter_qualification as filters

    step = recipe["pipeline"][0]
    if step["operand"] == "reference":
        kind = filters.IndependentSampleFilter
    elif step["method"] == "filters.composite":
        kind = filters.CompositeSampleFilter
    else:
        kind = filters.ROLES[step["method"]]
    return _estimator([kind], operator=step["operator"])


def _classifier(recipe):
    from benchmarks.cross_binding import run_classification_qualification as classes

    step = recipe["pipeline"][1]
    if step["operand"] == "binding":
        kind = classes.CLASSIFIERS[step["method"]]
    elif step["operand"] == "reference":
        kind = type(classes.REFERENCES[step["method"]](n_classes=len(classes.CLASSES), **step["params"]))
    else:
        raise Unsupported(f"no replay factory for the {step['operand']} operand")
    return _estimator([kind], operator=step["operator"])


def _selector(recipe):
    from benchmarks.cross_binding import run_selector_qualification as selectors

    step = recipe["pipeline"][0]
    return _estimator([selectors.MeasuredSelector], operator=step["operator"])


def _multiblock(recipe):
    from benchmarks.cross_binding import run_multiblock_observation_sdk as multiblock

    return _function([(multiblock, "observe", False)], operator=recipe["pipeline"][0]["operator"])


def _diagnostic(recipe):
    """The callable of the arm's evaluation branch in ``evaluate_diagnostic``."""
    from benchmarks.cross_binding import diagnostic_operator_clock as declared
    from benchmarks.cross_binding import run_diagnostic_qualification as diagnostics

    supplements, boundaries = diagnostics.supplements, diagnostics.boundaries
    [node] = recipe["pipeline"]
    entry, label, implementation = node["entry"], node["label"], node["implementation"]
    binding = implementation == diagnostics.BINDING
    live = diagnostics.sdk_diagnostic_profiles.live
    if implementation in boundaries.BOUNDARY_CALLS and implementation in boundaries.PROFILES.get(entry, {}).get(label, ()):
        return _function([(boundaries, "python_call", False)], operator=implementation)
    if entry in diagnostics.REF_GENERATORS:
        if binding:
            return _function([(diagnostics, "binding", False)], operator=implementation)
        reference = {
            "fanova": [(importlib.import_module(_HARNESS + "stock_fanova"), "reference", False)],
            "mixed": [(importlib.import_module("parity.generate_mixed_effects_reference"),
                       "live_mixed_effects_reference", True)],
            "tree_shap": declared._tree_shap_targets(),
        }.get(entry)
        if reference is None:
            raise Unsupported(
                "the reference is inline NumPy inside the scenario generator, "
                "interleaved with the fixture synthesis"
            )
        return _function(reference, operator=implementation)
    if entry == supplements.COX or diagnostics.is_cuda_sweep(entry, label) or (
        entry, label
    ) in supplements.profiles():
        outputs = {
            supplements.SHAP: "shap_outputs",
            supplements.HDBSCAN: "hdbscan_outputs",
            supplements.AOM_SCORES: "score_aom_candidates",
            supplements.COX: "cox_outputs",
            supplements.SWEEP: "sweep_outputs",
            supplements.AOM_RIDGE_GRID: "inline_operator",
            supplements.NORMALIZE: "inline_operator",
            supplements.QUANTILES: "inline_operator",
        }
        if entry in outputs:
            return _function([(supplements, outputs[entry], False)], operator=implementation)
        if binding:
            return _function([], operator=implementation)  # resolved with the reference
        if entry == supplements.SIGNAL:
            raise Unsupported("the reference returns the declared expected values; no operator runs")
        raise Unsupported("the reference is inline NumPy inside the supplement evaluation")
    if node.get("reference_runtime") == "current-sdk" and not binding:
        name = {live.RANKING: "complete_block_ranking", live.RELATIVE_GAIN: "relative_gain_array"}[entry]
        return _function([(live, name, False)], operator=implementation)
    if binding:
        return _function([(live, "binding", False)], operator=implementation)
    if entry == "diagnostics.pca_monitor":
        monitor = importlib.import_module("parity.generators.domain_shift_v1")
        return _function([(monitor, "monitor_values", False)], operator=implementation)
    if entry == "diagnostics.adjusted_rand_index":
        metrics = importlib.import_module("sklearn.metrics")
        return _function([(metrics, "adjusted_rand_score", False)], operator=implementation)
    return _function(["live profile reference"], operator=implementation)


def driver_of(method, operation, recipe):
    """The public replay driver of one recipe, as dispatched by ``replay``."""
    if operation in (None, "prediction"):
        return "prediction"
    if operation == "diagnostics":
        return "diagnostics"
    if method.startswith("filters."):
        return "retention" if operation == "retention" else "selection"
    for name in ("classification", "folds", "multiblock"):
        if operation == name:
            return name
    if method.startswith("augmentation.mixup."):
        return "mixture"
    if method.startswith("augmentation."):
        return "augmentation"
    if method.startswith("selection.") and "operand" in recipe["pipeline"][0]:
        return "selection"
    return "transform"


def resolve(method, operation, scenario, inputs, recipe):
    """Name the driver and the operator boundary of one recipe arm."""
    driver = driver_of(method, operation, recipe)
    spec = {
        "prediction": lambda: _prediction(recipe),
        "diagnostics": lambda: _diagnostic(recipe),
        "retention": lambda: _filter(recipe),
        "selection": lambda: _selector(recipe),
        "classification": lambda: _classifier(recipe),
        "folds": lambda: _splitter(inputs, recipe),
        "multiblock": lambda: _multiblock(recipe),
        "mixture": lambda: _mixture(recipe),
        "augmentation": lambda: _augmentation(scenario, inputs, recipe),
        "transform": lambda: _transform(scenario, inputs, recipe),
    }[driver]()
    return driver, spec


# --- instrumentation ----------------------------------------------------------


def _patch(owner, name, replacement):
    original = owner.__dict__[name] if isinstance(owner, type) else getattr(owner, name)
    if type(original).__name__ == "_AvailableIfDescriptor":
        # scikit-learn exposes conditional methods through a descriptor.
        function = original.fn
        original.fn = replacement(function)
        return lambda: setattr(original, "fn", function)
    setattr(owner, name, replacement(original))
    return lambda: setattr(owner, name, original)


@contextmanager
def instrumented(clock, spec):
    import nirs4all

    restore = []
    if spec["kind"] == "estimator":
        kinds = spec["types"]
        adapted = bool(spec["adapters"])

        def gate(args):
            return isinstance(args[0], kinds) and (not adapted or clock.inside > 0)

        for adapter in spec["adapters"]:
            for name in ("fit", "transform", "predict"):
                if name not in adapter.__dict__:
                    continue

                def entered(original):
                    @wraps(original)
                    def call(*args, **kwargs):
                        clock.inside += 1
                        try:
                            return original(*args, **kwargs)
                        finally:
                            clock.inside -= 1

                    return call

                restore.append(_patch(adapter, name, entered))
        owners = set()
        for kind in kinds:
            for name in COMPUTE:
                owner = next((c for c in kind.__mro__ if name in c.__dict__), None)
                if owner is None or owner is object or (owner, name) in owners:
                    continue
                member = owner.__dict__[name]
                if isinstance(member, (staticmethod, classmethod, property)) or not (
                    callable(member) or type(member).__name__ == "_AvailableIfDescriptor"
                ):
                    continue
                owners.add((owner, name))
                restore.append(
                    _patch(owner, name, lambda original, name=name: clock.wrap(original, f"operator.{name}", gate))
                )
    else:
        for target in spec["targets"]:
            if target == "live profile reference":
                profiles = importlib.import_module(_HARNESS + "sdk_diagnostic_profiles")

                def make_profile(original):
                    def build(method, label, x, implementation, packages, reference, params, **options):
                        clocked = clock.wrap(reference, "operator.call")
                        if precomputed(reference):
                            def stored(*args, _clocked=clocked, **kwargs):
                                clock.precomputed = True
                                return _clocked(*args, **kwargs)

                            clocked = stored
                        return original(
                            method, label, x, implementation, packages, clocked, params, **options,
                        )

                    return build

                restore.append(_patch(profiles, "make_profile", make_profile))
                continue
            owner, name, starts_case = target
            restore.append(
                _patch(owner, name, lambda original, s=starts_case: clock.wrap(original, "operator.call", starts_case=s))
            )
    original_run = nirs4all.run

    def run(*args, **kwargs):
        started = perf_counter()
        try:
            return original_run(*args, **kwargs)
        finally:
            clock.calls["nirs4all.run"].append(((perf_counter() - started) * 1000, None))

    nirs4all.run = run
    import subprocess

    original_popen = subprocess.Popen.__init__

    def popen(self, args, *rest, **kwargs):
        if clock.depth:
            clock.spawned.append(str(args if isinstance(args, str) else args[0]))
        return original_popen(self, args, *rest, **kwargs)

    subprocess.Popen.__init__ = popen
    try:
        yield
    finally:
        subprocess.Popen.__init__ = original_popen
        nirs4all.run = original_run
        for undo in reversed(restore):
            undo()


def _work(driver, arm, pattern):
    """The operator passes of one arm, for the equal-work check between arms."""
    pattern = dict(pattern)
    if driver == "classification" and arm == "binding":
        for name in OBSERVATION_CALLS:
            pattern.pop(name, None)
    if driver == "augmentation" and "augment" in pattern:
        # The SDK augments a native augmenter in one call and fits then
        # transforms a scikit-learn reference on the same calibration batch.
        calls = pattern.pop("augment")
        pattern["fit"] = pattern.get("fit", 0) + calls
        pattern["transform"] = pattern.get("transform", 0) + calls
    return pattern


def _arm_specs(method, operation, scenario, inputs, recipes):
    specs = {}
    for arm, recipe in recipes.items():
        driver, spec = resolve(method, operation, scenario, inputs, deepcopy(recipe))
        specs[arm] = spec
    if specs["binding"]["kind"] == "function" and not specs["binding"]["targets"]:
        # Supplement profiles that share one evaluation callable for both arms.
        raise Unsupported("the binding has no declared callable for this supplement")
    return driver, specs


def measure(key, fixture, pair, runs, repetitions):
    method, scenario, _ = key
    root, manifest = fixture
    routes = {route["route"]: route for route in manifest["routes"]}
    inputs = read_record(root, routes["methods"]["dataset"])
    recipes = {
        arm: read_record(root, routes[name]["recipe"])
        for arm, name in (("binding", "methods"), ("reference", "reference"))
    }
    if {recipe["language"].casefold() for recipe in recipes.values()} != {"python"}:
        raise Unsupported("both recipes must run in Python")
    operation = manifest.get("operation")
    driver, specs = _arm_specs(method, operation, scenario, inputs, recipes)
    trials = {arm: [] for arm in recipes}
    effective = {}
    for trial in range(repetitions + 1):
        order = ("binding", "reference") if trial % 2 else ("reference", "binding")
        for arm in order:
            clock = Clock()
            try:
                with instrumented(clock, specs[arm]):
                    output, result, elapsed = replay(
                        scenario, method, operation, inputs, deepcopy(recipes[arm])
                    )
            except Exception:
                if not clock.spawned:
                    raise
            if clock.precomputed:
                raise Unsupported(
                    f"{arm}: the reference closure returns values computed while the "
                    "scenario was generated, so no operator runs inside the clock"
                )
            if clock.spawned:
                raise Unsupported(
                    f"{arm}: the operator runs in a separate process "
                    f"({Path(clock.spawned[0]).name}), so its clock would include process start"
                )
            digest = sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
            if digest != runs[pair[arm]]["output_sha256"]:
                raise ValueError(f"{arm}: the replay differs from the archived output")
            signature = result.get("effective_input_sha256")
            if effective.setdefault(arm, signature) != signature:
                raise ValueError(f"{arm}: the operator received other inputs between trials")
            operator = {
                name.split(".", 1)[1]: rows
                for name, rows in clock.calls.items()
                if name.startswith("operator.")
            }
            if not operator:
                raise ValueError(f"{arm}: no call of the operator was observed")
            if not trial:
                continue  # warm-up of both arms
            run_ms = clock.total("nirs4all.run")
            operator_ms = sum(elapsed for rows in operator.values() for elapsed, _ in rows)
            trials[arm].append(
                {
                    "receipt_window_ms": elapsed,
                    "nirs4all_run_ms": run_ms,
                    "operator_ms": operator_ms,
                    "sdk_orchestration_ms": run_ms - operator_ms,
                    "after_run_ms": elapsed - run_ms,
                    "operator": operator,
                }
            )
    if effective["binding"] != effective["reference"]:
        raise ValueError("the arms received different effective estimator inputs")
    patterns = {
        arm: {name: len(rows) for name, rows in trials[arm][0]["operator"].items()}
        for arm in trials
    }
    for arm, rows in trials.items():
        if any({n: len(r) for n, r in row["operator"].items()} != patterns[arm] for row in rows):
            raise ValueError(f"{arm}: the operator call pattern changed between trials")
    compared = {arm: _work(driver, arm, pattern) for arm, pattern in patterns.items()}
    if (
        all(specs[arm]["kind"] == "estimator" for arm in specs)
        and compared["binding"] != compared["reference"]
    ):
        raise ValueError(f"the arms made different operator calls: {patterns}")
    arms = {}
    for arm, rows in trials.items():
        summary = {
            field: median(row[field] for row in rows)
            for field in (
                "receipt_window_ms", "nirs4all_run_ms", "operator_ms",
                "sdk_orchestration_ms", "after_run_ms",
            )
        }
        summary["operator_calls"] = {
            name: {
                "calls": len(calls),
                "input_shapes": [shape for _, shape in calls],
                "median_ms": median(sum(e for e, _ in row["operator"][name]) for row in rows),
            }
            for name, calls in rows[0]["operator"].items()
        }
        summary["operator"] = specs[arm]["operator"]
        summary["output_sha256"] = runs[pair[arm]]["output_sha256"]
        arms[arm] = summary
    return {
        "method": method,
        "fixture": scenario,
        "fixture_sha256": key[2],
        "binding": pair["binding"],
        "reference": pair["reference"],
        "samples": repetitions,
        "driver": driver,
        "boundary": SELECTOR_BOUNDARY if driver == "selection" else (
            ESTIMATOR_BOUNDARY if specs["binding"]["kind"] == "estimator" else FUNCTION_BOUNDARY
        ),
        "effective_input_sha256": effective["binding"],
        "archived_receipt_ms": {arm: pair[f"{arm}_ms"] for arm in recipes},
        "arms": arms,
    }


R_BOUNDARY = (
    "Fit and predict closures of each arm's operator inside the R SDK pipeline "
    "(nirs4all_fit / nirs4all_predict), for every declared fold and the refit"
)


def _r_output(operation, job, inputs, recipe, ids, values):
    """The archived observation built from one R arm, as the campaign recorded it."""
    from benchmarks.cross_binding.run_reference_typed_fixtures import class_output

    if operation == "selection":
        return {"name": "selected-spectra", "sample_ids": ids, **values}
    if operation == "folds":
        return [{"name": "fold-0", "input_partition": "fit", "sample_ids": ids, "values": values}]
    if operation == "classification":
        matrix = np.asarray(values)
        return class_output(inputs, recipe["pipeline"][-1]["observation"], matrix, np.argmax(matrix, axis=1))
    return {"linear_risk": values, "sample_ids": ids}


def r_cases(args, bundle, scopes):
    """Clock the operator closures of the paired R SDK reruns of the timing receipt."""
    import os
    import subprocess
    from tempfile import TemporaryDirectory

    from benchmarks.cross_binding.rerun_reference_sdk_timings import (
        DRIVERS,
        cox_jobs,
        fixture_records,
        r_jobs,
        requests,
    )

    items = []
    for case in bundle["cases"]:
        key = case["method"], case["fixture"], case["fixture_sha256"]
        if args.method and key[0] not in args.method:
            continue
        for pair in case["pairs"]:
            if pair.get("sdk") == "R" and "samples" in pair:
                runs = scopes[key]
                items.append((key, runs[pair["reference"]], runs[pair["binding"]], "r"))
    fixtures = fixture_records(args.manifest)
    originals = requests(args.r_request, lambda job: job["recipe"])
    library = args.library.resolve()
    digest = sha256(library.read_bytes()).hexdigest()
    results, skipped = [], []
    with TemporaryDirectory(prefix="n4m-r-operator-timing-") as directory:
        root = Path(directory)
        planned = [*r_jobs(items, fixtures, originals, root), *cox_jobs(items, fixtures, args.cox_recipe, root)]
        planned_keys = {identity[0] for identity, _ in planned}
        for key, reference, binding, _ in items:
            if key not in planned_keys:
                skipped.append({"method": key[0], "fixture": key[1], "binding": binding["id"],
                                "reference": reference["id"],
                                "reason": "no archived R reference job reproduces this pair's recipe"})
        request, response = root / "jobs.json", root / "response.json"
        # Recipes store sorted keys and the R factory compares nested lists in order.
        request.write_text(json.dumps([job for _, job in planned], sort_keys=True))
        subprocess.run(
            [args.rscript, "--vanilla", str(DRIVERS / "r_split_class_reference.R"),
             "paired-sdk-operator", str(request), str(response)],
            check=True,
            env={**os.environ, "LD_PRELOAD": str(library), "N4M_ANCHORED_LIBRARY_SHA256": digest},
        )
        observed = json.loads(response.read_bytes())
        for (identity, job), result in zip(planned, observed, strict=True):
            key, reference, binding, _ = identity
            try:
                if "error" in result:
                    raise ValueError(result["error"])
                operation = job["operation"]
                ids = result["sample_ids"]
                if ids != job["fit_ids" if operation == "folds" else "query_ids"]:
                    raise ValueError("the R SDK used different sample identities")
                directory_, route = fixtures[key]
                inputs = read_record(directory_, route["dataset"])
                recipe = read_record(directory_, route["recipe"])
                recipes = {"reference": job["recipe"], "binding": job["binding_recipe"]}
                expected = {"reference": reference, "binding": binding}
                trials = {arm: [] for arm in recipes}
                for pair in result["pairs"]:
                    for arm, observation in pair.items():
                        if observation["recipe_sha256"] != sha256(Path(recipes[arm]).read_bytes()).hexdigest():
                            raise ValueError(f"{arm}: the R SDK executed other recipe bytes")
                        output = _r_output(operation, job, inputs, recipe, ids, observation["values"])
                        if sha256(json.dumps(output, sort_keys=True).encode()).hexdigest() != expected[arm]["output_sha256"]:
                            raise ValueError(f"{arm}: the R SDK rerun differs from the archived output")
                        trials[arm].append(observation)
                patterns = {arm: rows[0]["operator_calls"] for arm, rows in trials.items()}
                if patterns["binding"] != patterns["reference"] or any(
                    row["operator_calls"] != patterns[arm] for arm, rows in trials.items() for row in rows
                ):
                    raise ValueError(f"the arms made different operator calls: {patterns}")
                arms = {}
                for arm, rows in trials.items():
                    window = median(row["elapsed_ms"] for row in rows)
                    operator_ms = median(sum(row["operator_ms"].values()) for row in rows)
                    forced_gc = [row["forced_gc_ms"] for row in rows if "forced_gc_ms" in row]
                    gc_ms = median(forced_gc) if forced_gc else 0.0
                    arms[arm] = {
                        "receipt_window_ms": window,
                        "nirs4all_run_ms": window,
                        "operator_ms": operator_ms,
                        "sdk_orchestration_ms": window - operator_ms - gc_ms,
                        **({"forced_gc_ms": gc_ms} if forced_gc else {}),
                        "after_run_ms": 0.0,
                        "operator_calls": {
                            name: {"calls": calls, "input_shapes": [],
                                   "median_ms": median(row["operator_ms"][name] for row in rows)}
                            for name, calls in patterns[arm].items()
                        },
                        "operator": expected[arm]["implementation"],
                        "output_sha256": expected[arm]["output_sha256"],
                    }
                pair = next(
                    p for case in bundle["cases"] if (case["method"], case["fixture"], case["fixture_sha256"]) == key
                    for p in case["pairs"] if p["reference"] == reference["id"] and p["binding"] == binding["id"]
                )
                results.append({
                    "method": key[0], "fixture": key[1], "fixture_sha256": key[2],
                    "binding": binding["id"], "reference": reference["id"], "samples": len(result["pairs"]),
                    "driver": f"r-{operation}", "boundary": R_BOUNDARY,
                    "native_library_sha256": digest,
                    "archived_receipt_ms": {arm: pair[f"{arm}_ms"] for arm in recipes},
                    "arms": arms,
                })
                print(key[0], key[1], results[-1]["driver"],
                      {arm: round(arms[arm]["operator_ms"], 3) for arm in arms}, flush=True)
            except (KeyError, ValueError) as error:
                skipped.append({"method": key[0], "fixture": key[1], "binding": binding["id"],
                                "reference": reference["id"], "reason": f"{type(error).__name__}: {error}"})
                print(f"skip {key[0]}/{key[1]}: {error}", flush=True)
    return results, skipped


OCTAVE_COMMAND = (
    'octave_reference("paired-sdk-operator", getenv("N4M_TIMING_REQUEST"), '
    'getenv("N4M_TIMING_RESPONSE"))'
)
OCTAVE_BOUNDARY = (
    "Fit and apply calls of each arm's controller inside the Octave host SDK "
    "pipeline (nirs4all.runHostPipeline), for every declared fold and the refit"
)


def octave_cases(args, bundle, scopes):
    """Clock the controller calls of the paired Octave SDK reruns of the timing receipt."""
    import os
    import subprocess
    from tempfile import TemporaryDirectory

    from benchmarks.cross_binding.rerun_reference_sdk_timings import (
        DRIVERS,
        fixture_records,
        octave_jobs,
        requests,
    )

    items, pairs = [], {}
    for case in bundle["cases"]:
        key = case["method"], case["fixture"], case["fixture_sha256"]
        if args.method and key[0] not in args.method:
            continue
        for pair in case["pairs"]:
            if pair.get("sdk") == "GNU Octave" and "samples" in pair:
                runs = scopes[key]
                items.append((key, runs[pair["reference"]], runs[pair["binding"]], "gnu octave"))
                pairs[key, pair["binding"], pair["reference"]] = pair
    fixtures = fixture_records(args.manifest)
    originals = requests(args.octave_request, lambda job: job["recipes"].get("reference"))
    library = args.library.resolve()
    digest = sha256(library.read_bytes()).hexdigest()
    results, skipped = [], []
    with TemporaryDirectory(prefix="n4m-octave-operator-timing-") as directory:
        root = Path(directory)
        planned = list(octave_jobs(items, fixtures, originals, root))
        planned_keys = {identity[0] for identity, _ in planned}
        for key, reference, binding, _ in items:
            if key not in planned_keys:
                skipped.append({"method": key[0], "fixture": key[1], "binding": binding["id"],
                                "reference": reference["id"],
                                "reason": "no archived Octave job reproduces this pair's reference recipe"})
        if planned:
            request, response = root / "jobs.json", root / "response.json"
            request.write_text(json.dumps([job for _, job in planned]))
            subprocess.run(
                [args.octave, "--quiet", "--norc", "--no-history", "--eval",
                 OCTAVE_COMMAND],
                check=True, stdout=subprocess.DEVNULL,
                env={
                    **os.environ,
                    "OCTAVE_PATH": os.pathsep.join(map(str, [*args.octave_path, DRIVERS])),
                    "LD_PRELOAD": str(library),
                    "N4M_ANCHORED_LIBRARY_SHA256": digest,
                    "N4M_TIMING_REQUEST": str(request),
                    "N4M_TIMING_RESPONSE": str(response),
                },
            )
            observed = json.loads(response.read_bytes())
        else:
            observed = []
        for (identity, job), result in zip(planned, observed, strict=True):
            key, reference, binding, _ = identity
            try:
                if "error" in result:
                    raise ValueError(result["error"])
                if result["matrix_sha256"] != job["input_sha256"]:
                    raise ValueError("Octave processed different operands")
                recipes = {"reference": job["recipes"]["reference"], "binding": job["recipes"]["methods"]}
                expected = {"reference": reference, "binding": binding}
                root_, route = fixtures[key]
                ids = read_record(root_, route["dataset"])["evaluate"]["sample_ids"]
                count = len(ids)
                trials = {arm: [] for arm in recipes}
                for measured in result["pairs"]:
                    for arm, observation in measured.items():
                        if observation["recipe_sha256"] != sha256(Path(recipes[arm]).read_bytes()).hexdigest():
                            raise ValueError(f"{arm}: Octave executed other recipe bytes")
                        values = np.asarray(observation["values"]).reshape(count, -1)
                        # The reference archive keeps the fold predictions; the
                        # regression binding archive keeps the refit column.
                        candidates = (
                            {"values": values.tolist(), "sample_ids": ids, "folds": observation["folds"]},
                            {"values": values.ravel().tolist(), "sample_ids": ids},
                            {"values": values.tolist(), "sample_ids": ids},
                        )
                        if not any(
                            sha256(json.dumps(output, sort_keys=True).encode()).hexdigest()
                            == expected[arm]["output_sha256"]
                            for output in candidates
                        ):
                            raise ValueError(f"{arm}: the Octave SDK rerun differs from the archived output")
                        trials[arm].append(observation)
                patterns = {arm: rows[0]["operator_calls"] for arm, rows in trials.items()}
                if patterns["binding"] != patterns["reference"] or any(
                    row["operator_calls"] != patterns[arm] for arm, rows in trials.items() for row in rows
                ):
                    raise ValueError(f"the arms made different operator calls: {patterns}")
                arms = {}
                for arm, rows in trials.items():
                    window = median(row["elapsed_ms"] for row in rows)
                    operator_ms = median(sum(row["operator_ms"].values()) for row in rows)
                    arms[arm] = {
                        "receipt_window_ms": window, "nirs4all_run_ms": window,
                        "operator_ms": operator_ms, "sdk_orchestration_ms": window - operator_ms,
                        "after_run_ms": 0.0,
                        "operator_calls": {
                            name: {"calls": calls, "input_shapes": [],
                                   "median_ms": median(row["operator_ms"][name] for row in rows)}
                            for name, calls in patterns[arm].items()
                        },
                        "operator": expected[arm]["implementation"],
                        "output_sha256": expected[arm]["output_sha256"],
                    }
                pair = pairs[key, binding["id"], reference["id"]]
                results.append({
                    "method": key[0], "fixture": key[1], "fixture_sha256": key[2],
                    "binding": binding["id"], "reference": reference["id"], "samples": len(result["pairs"]),
                    "driver": "octave-host-pipeline", "boundary": OCTAVE_BOUNDARY,
                    "native_library_sha256": digest,
                    "archived_receipt_ms": {arm: pair[f"{arm}_ms"] for arm in recipes},
                    "arms": arms,
                })
                print(key[0], key[1], "octave", {arm: round(arms[arm]["operator_ms"], 3) for arm in arms}, flush=True)
            except (KeyError, ValueError) as error:
                skipped.append({"method": key[0], "fixture": key[1], "binding": binding["id"],
                                "reference": reference["id"], "reason": f"{type(error).__name__}: {error}"})
                print(f"skip {key[0]}/{key[1]}: {error}", flush=True)
    return results, skipped


def _library_sha256():
    from n4m._ffi import library_path

    return sha256(Path(library_path()).resolve().read_bytes()).hexdigest()


def receipt(campaign_sha256, sdk_timings_sha256, cases, library, excluded=()):
    import nirs4all

    return {
        "schema": SCHEMA,
        "campaign_sha256": campaign_sha256,
        "sdk_timings_sha256": sdk_timings_sha256,
        "native_library_sha256": library,
        "nirs4all_version": nirs4all.__version__,
        "host": {"machine": platform.machine(), "processor": platform.processor()},
        "timing_scope": (
            "Instrumented replay of the same public nirs4all JSON recipes; "
            "operator calls are the outermost compute calls of the tested operator"
        ),
        "cases": cases,
        # Timed pairs this producer did not clock, with the precise reason.
        "excluded": list(excluded),
    }


def _pair_key(item):
    return tuple(item[k] for k in ("method", "fixture", "binding", "reference"))


def merge(bundles):
    """Union decomposition receipts of the same campaign and SDK timing receipt."""
    head, cases, excluded = None, {}, {}
    for bundle in bundles:
        if bundle["schema"] != SCHEMA:
            raise ValueError("Unsupported decomposition schema")
        identity = (bundle["campaign_sha256"], bundle["sdk_timings_sha256"], bundle["nirs4all_version"])
        if head is None:
            head = {k: v for k, v in bundle.items() if k != "cases"}
        elif identity != (head["campaign_sha256"], head["sdk_timings_sha256"], head["nirs4all_version"]):
            raise ValueError("The decomposition receipts name other campaigns, SDK receipts or SDKs")
        for case in bundle["cases"]:
            if bundle["native_library_sha256"] != head["native_library_sha256"]:
                case = {"native_library_sha256": bundle["native_library_sha256"], **case}
            key = tuple(case[k] for k in ("method", "fixture", "fixture_sha256", "binding", "reference"))
            if key in cases:
                continue  # earlier receipts keep their measurement
            cases[key] = case
        for item in bundle.get("excluded", ()):
            excluded.setdefault(_pair_key(item), item)
    measured = {_pair_key(case) for case in cases.values()}
    return {
        **head,
        "cases": [cases[key] for key in sorted(cases)],
        "excluded": [excluded[key] for key in sorted(excluded) if key not in measured],
    }


def _write(path, data):
    text = json.dumps(data, sort_keys=True, allow_nan=False) + "\n"
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        path.write_text(text)


def _read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def frozen_registry(commit):
    """Load a trusted local Git revision of the independent reference adapters."""
    root = Path(__file__).resolve().parents[2]
    relative = "benchmarks/parity_timing/registry.py"
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "--verify", "--end-of-options", f"{commit}^{{commit}}"],
        text=True,
    ).strip()
    source = subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:{relative}"])
    name = "benchmarks.parity_timing.registry"
    if name in sys.modules:
        raise ValueError("Select the frozen registry before importing reference adapters")
    spec = importlib.util.spec_from_file_location(name, root / relative)
    if spec is None:
        raise ValueError("The reference registry is unavailable")
    registry = importlib.util.module_from_spec(spec)
    sys.modules[name] = registry
    exec(compile(source, spec.origin, "exec"), registry.__dict__)
    if revision == "7f492895cea1d22ecf8340f562be9077df45247a":
        # Older fits pass these options directly. Expose them for metadata capture.
        registry._OnPlsPythonReference.options = property(
            lambda self: {"max_iter": 1000, "eps": 1e-12}
        )
    return {
        "reference_registry_revision": revision,
        "reference_registry_sha256": sha256(source).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--sdk-timings", type=Path)
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--driver", action="append", default=[], help="Restrict to these drivers")
    parser.add_argument(
        "--skip", type=Path, action="append", default=[],
        help="Decomposition receipts whose pairs are already measured",
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument(
        "--registry-commit", help="Trusted local Git revision of the sealed reference adapters",
    )
    parser.add_argument("--merge", type=Path, action="append", default=[],
                        help="Only merge these receipts into --out")
    parser.add_argument("--r", action="store_true", help="Measure the paired R SDK reruns instead")
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--library", type=Path, help="Native library preloaded by R")
    parser.add_argument("--r-request", type=Path, action="append", default=[])
    parser.add_argument("--cox-recipe", type=Path, action="append", default=[])
    parser.add_argument("--octave", help="Measure the paired Octave SDK reruns with this interpreter")
    parser.add_argument("--octave-request", type=Path, action="append", default=[])
    parser.add_argument("--octave-path", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.merge:
        _write(args.out, merge(_read(path) for path in args.merge))
        return
    if args.repetitions < 3:
        parser.error("Use at least three measured pairs after warming both operators")
    reference_source = frozen_registry(args.registry_commit) if args.registry_commit else {}
    raw = args.campaign.read_bytes()
    timings = args.sdk_timings.read_bytes()
    bundle = json.loads(gzip.decompress(timings))
    if bundle["campaign_sha256"] != sha256(raw).hexdigest():
        raise ValueError("The SDK timing receipt names another campaign")
    done = {
        tuple(case[k] for k in ("method", "fixture", "fixture_sha256", "binding", "reference"))
        for path in args.skip
        for case in _read(path)["cases"]
    }
    scopes = {
        (case["method"], case["scenario"], case["fixture_sha256"]): {
            run["id"]: run for run in case["runs"]
        }
        for case in json.loads(gzip.decompress(raw))["scopes"]
    }
    if args.r or args.octave:
        results, skipped = (r_cases if args.r else octave_cases)(args, bundle, scopes)
        _write(args.out, receipt(sha256(raw).hexdigest(), sha256(timings).hexdigest(), results,
                                 _library_sha256(), skipped))
        print(f"measured {len(results)}, skipped {len(skipped)}", file=sys.stderr)
        return
    inputs = defaultdict(list)
    for key, fixture in fixtures(args.manifest):
        inputs[key].append(fixture)
    results, skipped = [], []
    for case in bundle["cases"]:
        key = case["method"], case["fixture"], case["fixture_sha256"]
        if (args.method and key[0] not in args.method) or key not in inputs:
            continue
        for pair in case["pairs"]:
            if "binding_ms" not in pair or "samples" not in pair:
                continue
            if scopes[key][pair["reference"]]["language"].casefold() != "python":
                continue
            if (*key, pair["binding"], pair["reference"]) in done:
                continue
            if args.driver:
                root, manifest = inputs[key][0]
                routes = {route["route"]: route for route in manifest["routes"]}
                recipe = read_record(root, routes["methods"]["recipe"])
                if driver_of(key[0], manifest.get("operation"), recipe) not in args.driver:
                    continue
            case_result, reasons = None, []
            for fixture in inputs[key]:
                # Several fixture sets may carry the same scope; the archived
                # output digest selects the one that reproduces the run.
                try:
                    case_result = measure(key, fixture, pair, scopes[key], args.repetitions)
                    break
                except (ArithmeticError, ImportError, KeyError, OSError, RuntimeError,
                        TypeError, ValueError) as error:
                    reasons.append(f"{type(error).__name__}: {error}")
                    if isinstance(error, Unsupported):
                        break
            if case_result is None:
                reason = " | ".join(dict.fromkeys(reasons))
                skipped.append({"method": key[0], "fixture": key[1], "binding": pair["binding"],
                                "reference": pair["reference"], "reason": reason})
                print(f"skip {key[0]}/{key[1]}: {reason}", flush=True)
                continue
            results.append(case_result)
            results[-1].update(reference_source)
            arms = results[-1]["arms"]
            print(
                key[0], key[1], results[-1]["driver"],
                {arm: round(arms[arm]["operator_ms"], 3) for arm in arms},
                flush=True,
            )
    _write(args.out, receipt(sha256(raw).hexdigest(), sha256(timings).hexdigest(), results,
                             _library_sha256(), skipped))
    print(f"measured {len(results)}, skipped {len(skipped)}", file=sys.stderr)


if __name__ == "__main__":
    main()
