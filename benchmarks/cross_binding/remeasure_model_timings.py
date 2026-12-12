# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Remeasure model fit and prediction against exact campaign fixtures and observations."""

import argparse
import gzip
import json
import math
import platform
import subprocess
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from hashlib import file_digest, sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import nirs4all
import numpy as np
import scipy
from n4m import library_path
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.augmentation_timing import pinned_cpu
from benchmarks.cross_binding.model_classifier_timing import classifier_trials
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
)
from benchmarks.cross_binding.profile_sdk_operator_timing import (
    ESTIMATOR_BOUNDARY,
    Clock,
    instrumented,
    resolve,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_cli_pairs import (
    digest,
    native_predict,
    scope_key,
    timing_pair,
)
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_prediction_qualification import (
    WEIGHT_POLICY,
    materialize_prediction_dataset,
    prediction_fit_arrays,
    sdk_model,
    sdk_predictions,
)
from benchmarks.cross_binding.spectral_estimator_probe import OperatorProbeSession

PYTHON_PREDICTION = (
    "Fit on prepared calibration inputs and predict the same held-out rows"
)
SDK_SCOPE = "Public Python nirs4all.run of the declared recipe, including calibration folds, refit and held-out predictions"
PROJECTION_OPERATIONS = {"multiblock", "spectra"}


def files_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def clocks(trials):
    return {
        arm: {
            "warmup_ms": [ms for _, ms in items[:WARMUPS]],
            "samples_ms": [ms for _, ms in items[WARMUPS:]],
        }
        for arm, items in trials.items()
    }


def prediction_operands(scenario, inputs, recipes):
    binding, reference = (recipes[arm] for arm in ("binding", "reference"))
    for key in ("fit_influence", "target_domain", "compute_dtype", "na_policy"):
        if binding.get(key) != reference.get(key):
            raise ValueError(f"Prediction recipes disagree on {key}")
    native, independent = (recipe["pipeline"][-1] for recipe in (binding, reference))
    if not native["operator"].startswith("n4m.roles."):
        raise ValueError(
            "The archived binding requires another native prediction adapter"
        )
    data, _ = materialize_prediction_dataset(scenario, inputs, binding)
    x, y, query = prediction_fit_arrays(data).values()
    target = (
        np.asarray(inputs["target_domain"]["x"], dtype=np.float64)
        if binding.get("target_domain")
        else None
    )
    weights = None
    if influence := binding.get("fit_influence"):
        if influence != WEIGHT_POLICY:
            raise ValueError("Unknown physical sample weight policy")
        groups = inputs["fit"]["physical_sample_ids"]
        occurrences = Counter(groups)
        weights = np.asarray([1.0 / occurrences[group] for group in groups])
    return native, independent, x, y, query, target, weights


def python_cli(args, scope, inputs, recipes, runtime, provenance):
    method, scenario, _ = scope_key(scope)
    native, reference, x, y, query, target, weights = prediction_operands(
        scenario, inputs, recipes
    )
    ids = inputs["evaluate"]["sample_ids"]
    fit = {}
    if target is not None:
        fit["X_target"] = target
    if weights is not None:
        fit["sample_weight"] = weights

    def output(prediction):
        return {
            "sample_ids": ids,
            "values": np.asarray(prediction).reshape(len(ids), -1).tolist(),
        }

    repeats = 1
    with OperatorProbeSession(include_fit=True) as session:

        def native_call():
            values, elapsed = native_predict(
                args,
                method,
                native["params"],
                x,
                y,
                query,
                target_domain=target,
                sample_weights=weights,
                operator_trials=repeats,
                session=session,
            )
            return output(values), elapsed

        def reference_call():
            duration = 0
            for _ in range(repeats):
                estimator = sdk_model(reference)
                started = perf_counter_ns()
                estimator.fit(x, y, **fit)
                prediction = estimator.predict(query)
                duration += perf_counter_ns() - started
            return output(prediction), duration / 1e6 / repeats

        arms = {"native": native_call, "reference": reference_call}
        pilot = paired_trials(arms, 3)
        # Short fits need several calls before each paired observation is useful.
        fastest, slowest = sorted(
            median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
        )
        repeats = max(1, min(32, math.ceil(1 / fastest), math.floor(15 / slowest)))
        trials = paired_trials(arms, args.samples)
    return {
        **timing_pair(scope, trials, operation=PYTHON_PREDICTION, warmups=WARMUPS),
        **provenance,
        "method": method,
        "clock_samples": clocks(trials),
        "order": ORDER,
        "calls_per_sample": repeats,
        "native_call": "n4m_estimator_fit + n4m_estimator_predict",
        "reference_call": reference["operator"],
        "reference_runtime": runtime,
    }


def python_sdk(scope, inputs, recipes, runtime, samples):
    method, scenario, fixture_sha256 = scope_key(scope)
    candidates = [
        run
        for run in scope["runs"]
        if run["mode"] == "sdk"
        and run["role"] in ("binding", "reference")
        and run["language"].casefold() == "python"
        and run.get("entry_point") == "nirs4all.run"
        and run.get("build") in (None, "dev-release")
    ]
    runs = {
        arm: next(run for run in candidates if run["role"] == arm)
        for arm in ("binding", "reference")
    }
    executed, effective = {}, {}
    for key in ("fit_influence", "target_domain", "compute_dtype", "na_policy"):
        if recipes["binding"].get(key) != recipes["reference"].get(key):
            raise ValueError(f"SDK prediction recipes disagree on {key}")
    if recipes["binding"]["pipeline"][0] != recipes["reference"]["pipeline"][0]:
        raise ValueError("The SDK recipes declare different calibration folds")

    # The learner node of each arm, clocked around its fit and predict calls in the same run.
    specs, unresolved = {}, None
    try:
        for arm in runs:
            specs[arm] = resolve(method, "prediction", scenario, inputs, deepcopy(recipes[arm]))[1]
    except (ValueError, KeyError, AttributeError) as error:
        unresolved = f"No separable SDK learner node: {error}"
    signature = {}

    def measure(arm, attest_inputs=False, operators=False):
        recipe = deepcopy(recipes[arm])
        if not recipe.get("fit_influence"):
            recipe["engine"] = "dag-ml"
        clock = Clock()
        with instrumented(clock, specs[arm]) if operators else nullcontext():
            record = sdk_predictions(
                scenario,
                inputs,
                recipe,
                record_refit_inputs=attest_inputs,
                require_recipe_file=True,
            )
        result = {key: record["outputs"][0][key] for key in ("sample_ids", "values")}
        execution = record["sdk_execution"]
        identity = {
            "recipe_sha256": sha256(execution["recipe"].encode()).hexdigest(),
            "output_sha256": digest(result),
        }
        for field, value in identity.items():
            if value != runs[arm][field]:
                raise ValueError(f"{arm}: SDK replay differs from archived {field}")
        if execution["recipe_sha256"] != identity["recipe_sha256"]:
            raise ValueError(
                f"{arm}: recipe execution receipt differs from the executed bytes"
            )
        executed[arm] = identity
        if attest_inputs:
            effective[arm] = record["effective_input_sha256"]
        if not operators:
            return None, record["elapsed_ms"]
        operator = {
            name: rows for name, rows in clock.calls.items() if name.startswith("operator.")
        }
        if not operator or clock.spawned or len(clock.calls["nirs4all.run"]) != 1:
            raise ValueError(f"{arm}: the learner calls were not observable inside the SDK run")
        calls = {name: [shape for _, shape in rows] for name, rows in operator.items()}
        if signature.setdefault(arm, calls) != calls:
            raise ValueError(f"{arm}: the SDK learner call pattern varies between trials")
        return record["elapsed_ms"], sum(ms for rows in operator.values() for ms, _ in rows)

    for arm in runs:
        measure(arm, attest_inputs=True)
    if effective["binding"] != effective["reference"]:
        raise ValueError(
            "The SDK arms used a different calibration refit or held-out cohort"
        )
    def summary(raw, scope):
        return {
            "scope": scope,
            "samples": samples,
            "clock_samples": raw,
            "order": "binding-first then reference-first, alternating",
            **{f"{arm}_ms": median(rows["samples_ms"]) for arm, rows in raw.items()},
        }

    result = {
        "method": method,
        "fixture": scenario,
        "fixture_sha256": fixture_sha256,
        "binding": runs["binding"]["id"],
        "reference": runs["reference"]["id"],
        "executed": executed,
        "runtime": runtime,
    }
    try:
        if unresolved:
            raise ValueError(unresolved)
        trials = paired_trials(
            {arm: partial(measure, arm, operators=True) for arm in runs}, samples
        )
        if signature["binding"] != signature["reference"]:
            raise ValueError("The SDK learners made different fit and predict calls")
    except (ValueError, RuntimeError) as error:
        result["operator_exclusion"] = str(error)
        trials = paired_trials({arm: partial(measure, arm) for arm in runs}, samples)
        result["pipeline"] = summary(clocks(trials), SDK_SCOPE)
        return result
    # Pipeline and operator clocks of the same SDK runs.
    walls = {arm: [(None, wall) for wall, _ in rows] for arm, rows in trials.items()}
    result["pipeline"] = summary(clocks(walls), SDK_SCOPE)
    result["operator"] = summary(clocks(trials), ESTIMATOR_BOUNDARY)
    result["shared_ms"] = float(np.mean(
        [wall - elapsed for rows in trials.values() for wall, elapsed in rows[WARMUPS:]]
    ))
    result["call_signature"] = signature["binding"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "out", "library", "probe"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--mode", choices=("cli", "sdk"), required=True)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--fixture-list", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.samples < 3:
        parser.error("At least three measured observations are required")
    campaign = args.campaign.read_bytes()
    archived = dict(fixtures(args.manifest))
    selected = (
        None
        if args.fixture_list is None
        else {tuple(key) for key in json.loads(args.fixture_list.read_bytes())}
    )
    scopes = [
        scope
        for scope in json.loads(gzip.decompress(campaign))["scopes"]
        if scope["method"].startswith("models.")
        and (selected is None or scope_key(scope) in selected)
        and (not args.method or scope["method"] in args.method)
        and (not args.scenario or scope["scenario"] in args.scenario)
    ]
    if not scopes:
        parser.error("No archived models match the query")
    if Path(library_path()).resolve() != args.library.resolve():
        raise ValueError("The Python binding loaded a different native library")
    receipt = {
        "campaign_sha256": sha256(campaign).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    with pinned_cpu() as cpu, threadpool_limits(limits=1):
        runtime = {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": version("scikit-learn"),
            "library_sha256": files_sha(args.library),
            "cpu_affinity": [cpu],
            "native_threads": 1,
        }
        if args.mode == "sdk":
            from dag_ml import DagMlRuntimeError

            sdk_root = Path(nirs4all.__file__).resolve().parents[1]
            git = ["git", "-C", str(sdk_root)]
            if subprocess.check_output(
                [*git, "status", "--porcelain", "--", "nirs4all"], text=True
            ).strip():
                raise ValueError("The SDK source contains uncommitted changes")
            runtime.update(
                nirs4all=nirs4all.__version__,
                sdk_source_revision=subprocess.check_output(
                    [*git, "rev-parse", "HEAD"], text=True
                ).strip(),
            )
        provenance = {
            "native_library_sha256": runtime["library_sha256"],
            "native_executable_sha256": files_sha(args.probe),
            "native_revision": args.revision,
            "native_version": args.version,
            "cpu_affinity": [cpu],
            "native_threads": 1,
        }
        try:
            runtime["diPLSlib"] = version("diPLSlib")
        except PackageNotFoundError:
            pass
        errors = (
            ArithmeticError,
            ImportError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        )
        if args.mode == "sdk":
            errors += (DagMlRuntimeError,)
        checkpoint = args.out.with_suffix(args.out.suffix + ".jsonl")
        header = {
            "campaign_sha256": receipt["campaign_sha256"],
            "mode": args.mode,
            "samples": args.samples,
            "fixture_keys": [list(scope_key(scope)) for scope in scopes],
            "runtime": runtime,
            "native": provenance,
        }
        completed = set()
        if args.resume and checkpoint.is_file():
            recorded_header, *rows = [
                json.loads(line) for line in checkpoint.read_text().splitlines()
            ]
            if header != recorded_header:
                raise ValueError(
                    "The checkpoint belongs to a different cohort or timing runtime"
                )
            for collection, row in rows:
                receipt[collection].append(row)
                completed.add((row["method"], row["fixture"], row["fixture_sha256"]))
        else:
            checkpoint.write_text(json.dumps(header, sort_keys=True) + "\n")

        def save(collection, row):
            receipt[collection].append(row)
            with checkpoint.open("a") as stream:
                stream.write(
                    json.dumps([collection, row], sort_keys=True, allow_nan=False)
                    + "\n"
                )

        for scope in scopes:
            method, scenario, fixture_sha256 = key = scope_key(scope)
            if key in completed:
                continue
            exclusion = {
                "method": method,
                "fixture": scenario,
                "fixture_sha256": fixture_sha256,
                "mode": args.mode,
            }
            references = [
                r
                for r in scope["runs"]
                if r["mode"] == args.mode and r["role"] == "reference"
            ]
            if not references:
                save(
                    "excluded",
                    {
                        **exclusion,
                        "reason": "The campaign contains no independent reference for this route.",
                    },
                )
                continue
            [reference] = references
            if reference["language"].casefold() != "python":
                if reference["language"] == "GNU Octave":
                    save(
                        "excluded",
                        {
                            **exclusion,
                            "reason": "A paired native and libPLS ECR fit/predict clock for every declared calibration fold and refit has no replay receipt in this run.",
                        },
                    )
                continue
            if key not in archived:
                save(
                    "excluded",
                    {
                        **exclusion,
                        "reason": "No retained manifest contains the campaign fixture bytes for both arms.",
                    },
                )
                continue
            root, entry = archived[key]
            operation = entry.get("operation")
            sdk_projection = args.mode == "sdk" and operation in PROJECTION_OPERATIONS
            if not sdk_projection and operation not in (None, "prediction", "classification"):
                scope_notes = {
                    "spectra": "This archived model route fits paired instrument-transfer spectra and materializes an aligned transformed matrix.",
                    "multiblock": "This archived model route fits named blocks and returns a held-out block projection.",
                    "diagnostics": "This archived OnPLS route returns joint and orthogonal score and reconstruction fields.",
                }
                save(
                    "excluded",
                    {
                        **exclusion,
                        "reason": scope_notes.get(
                            operation,
                            "This archived model route has operation-specific outputs.",
                        )
                        + " A matched clock for those outputs has no replay receipt in this run.",
                    },
                )
                continue
            if operation == "classification" and args.mode == "sdk":
                save(
                    "excluded",
                    {
                        **exclusion,
                        "reason": "The archived SDK capture can repeat a prediction to observe extra native fields while the Python reference reuses predictions. A matched operator workload was not attested.",
                    },
                )
                continue
            routes = {route["route"]: route for route in entry["routes"]}
            inputs = read_record(root, routes["methods"]["dataset"])
            recipes = {
                arm: read_record(root, routes[route]["recipe"])
                for arm, route in (("binding", "methods"), ("reference", "reference"))
            }
            try:
                if sdk_projection:
                    from benchmarks.cross_binding.remeasure_preprocessing_timings import (
                        sdk_case,
                    )

                    reference_operator = recipes["reference"]["pipeline"][0]["operator"]
                    if reference_operator.replace("/", ".") == "multiblock.sopls":
                        raise ValueError(
                            "The reference starts an R process inside the Python SDK observation."
                        )
                    record = sdk_case(
                        argparse.Namespace(sdk_samples=args.samples, sdk_operators=True, sdk_runtime=runtime),
                        scope,
                        (root, entry),
                        {"binding": "sdk-binding-dev-release", "reference": "sdk-reference-dev-release"},
                    )
                elif operation == "classification":
                    pair, trials, executable, details = classifier_trials(
                        args, scope, inputs, recipes
                    )
                    record = {
                        **pair,
                        **provenance,
                        **details,
                        "clock_samples": clocks(trials),
                        "native_executable_sha256": files_sha(executable),
                        "reference_runtime": runtime,
                    }
                elif args.mode == "cli":
                    record = python_cli(
                        args, scope, inputs, recipes, runtime, provenance
                    )
                else:
                    record = python_sdk(scope, inputs, recipes, runtime, args.samples)
            except errors as error:
                reason = str(error).splitlines()[0] or type(error).__name__
                print(f"{method}/{scenario}: {reason}", flush=True)
                save("excluded", {**exclusion, "reason": reason})
            else:
                save(args.mode, record)
    args.out.write_text(json.dumps(receipt, sort_keys=True, allow_nan=False) + "\n")
    print(
        f"{len(receipt[args.mode])} paired model {args.mode} fixtures, {len(receipt['excluded'])} excluded"
    )


if __name__ == "__main__":
    main()
