# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Collect paired standalone and public Python SDK diagnostic clocks."""

import argparse
import gzip
import json
import math
import os
import platform
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from n4m._ffi import library_path
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import diagnostic_operator_clock
from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic
from benchmarks.cross_binding.augmentation_timing import pinned_cpu, worker
from benchmarks.cross_binding.category_timing_receipts import SCHEMA
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
    timing_reference,
)
from benchmarks.cross_binding.profile_sdk_operator_timing import (
    Clock,
    _arm_specs,
    instrumented,
)
from benchmarks.cross_binding.remeasure_cli_pairs import (
    CLI_REFERENCE_LIMITS,
    digest,
    scope_key,
    timing_pair,
)
from benchmarks.cross_binding.remeasure_preprocessing_timings import (
    package_versions,
    read,
    receipt,
)
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_anchored_partition_fixtures import (
    native_diagnostic_configuration,
)
from benchmarks.cross_binding.run_reference_typed_fixtures import (
    direct_diagnostic,
    operands,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    DIAGNOSTIC_SYMBOLS,
    OperatorProbeSession,
)

CLI_SCOPE = "Compute the requested diagnostic on prepared fixture inputs. Excludes fixture preparation, transport and output capture."
SDK_SCOPE = "Execute the diagnostic recipe through the public Python SDK, including ordered output capture."
METHOD_SCOPE = "Compute the declared diagnostic inside the public Python SDK recipe. Excludes fixture decoding and output capture."
CORRELATION = "diagnostics.correlation_test"
TREE_SHAP = "diagnostics.explain.tree_shap"


def diagnostic_specs(method, scenario, inputs, recipes):
    _, specs = _arm_specs(method, "diagnostics", scenario, inputs, recipes)
    if method in {"diagnostics.adjusted_rand_index", "diagnostics.pca_monitor"}:
        # These closures have already captured locally imported package symbols.
        # Clock the prepared callable, including its relabeling or field packing.
        specs["reference"]["targets"] = ("live profile reference",)
    return specs


def key_of(record):
    return record["method"], record["fixture"], record["fixture_sha256"]


def candidates(manifests, category):
    matches = defaultdict(dict)
    for key, fixture in fixtures(manifests):
        if key[0].partition(".")[0] == category:
            signature = tuple(
                route["recipe"]["sha256"]
                for route in fixture[1]["routes"]
                if route["route"] in {"methods", "reference"}
            )
            matches[key].setdefault(signature, fixture)
    return {key: tuple(matches.values()) for key, matches in matches.items()}


@contextmanager
def prepared_profile(recipe):
    """Build the one independent profile before either clock and keep its closure alive."""
    [node] = recipe["pipeline"]
    key = node["entry"], node["label"]
    profiles = diagnostic.sdk_diagnostic_profiles
    if key in diagnostic.supplements.profiles() or key[0] in diagnostic.REF_GENERATORS:
        yield
        return
    profiles.profiles()
    generator = profiles.live.cases(profiles.make_profile)
    try:
        frozen = next(
            item
            for item in generator
            if item is not None and (item.method, item.label) == key
        )

        def one_case(factory):
            yield factory(
                frozen.method,
                frozen.label,
                frozen.x,
                frozen.implementation,
                frozen.packages,
                frozen.reference,
                frozen.parameters,
                rtol=frozen.rtol,
                atol=frozen.atol,
                target=frozen.target,
                target_domain=frozen.target_domain,
                seed=frozen.seed,
                external_reference=frozen.external_reference,
            )

        with patch.object(profiles.live, "cases", one_case):
            yield
    except StopIteration as error:
        raise ValueError(f"No live independent profile for {key}") from error
    finally:
        generator.close()


def role_configs(args, inputs, recipes):
    [node] = recipes["methods"]["pipeline"]
    entry = node["entry"]
    if entry in diagnostic.OPTIONAL_BACKENDS:
        flag, _, available = diagnostic.OPTIONAL_BACKENDS[entry]
        if not available():
            raise ValueError(
                f"The timed native build omits {flag}, required by the archived analysis-all arm"
            )
    template = direct_diagnostic(inputs, recipes["methods"])
    runner = {
        "executable": str(args.role_runner),
        "library": str(args.library),
        "revision": args.revision,
        "version": args.version,
        "threads": 1,
    }
    native_recipe = native_diagnostic_configuration(
        recipes["methods"], {"probe": args.probe}, runner, template
    )
    if runner["route"] == "probe":
        if entry == "fanova":
            raise ValueError(
                "The specialized fANOVA runner has no isolated forest fit, importance and validation clock"
            )
        if entry == "mixed":
            raise ValueError(
                "The specialized mixed-effects runner has no isolated REML/ML and conditional covariance clock"
            )
        raise ValueError(
            "The archived specialized C++ driver has no separate operation clock"
        )
    return native_recipe, runner


def direct_case(args, scope, fixture):
    root, case = fixture
    inputs, recipes = operands(case, root)
    method = scope["method"]
    native_recipe, runner = role_configs(args, inputs, recipes)
    [node] = recipes["reference"]["pipeline"]
    entry = node["entry"]
    specs = diagnostic_specs(
        method,
        case["scenario"],
        inputs,
        {"binding": recipes["methods"], "reference": recipes["reference"]},
    )
    reference_route = node["implementation"]
    faster = method == CORRELATION
    if faster:
        from benchmarks.cross_binding.diagnostic_live_cases import (
            correlation_timing_reference,
        )

        reference_route = "NumPy batched correlation, SciPy average ranks"

    with ExitStack() as stack:
        stack.enter_context(prepared_profile(recipes["reference"]))
        if runner["route"] == "spectral_probe":
            runner["operator_session"] = stack.enter_context(
                OperatorProbeSession(env=os.environ.copy())
            )
            call = DIAGNOSTIC_SYMBOLS[entry]
        else:
            runner["operator_worker"] = stack.enter_context(
                worker([runner["executable"], "--single-thread"])
            )
            call = {
                diagnostic.supplements.HDBSCAN: "n4m_cluster_hdbscan",
                diagnostic.supplements.NORMALIZE: "n4m_component_normalize_loss_v1",
            }.get(entry, "n4m_procedure_run")

        repeats = 1

        def native():
            raw = []
            output = direct_diagnostic(
                inputs,
                native_recipe,
                native_runner={
                    **runner,
                    "operator_trials": repeats,
                    "operator_measurements": raw,
                },
            )
            if len(raw) != repeats:
                raise ValueError(
                    "The portable C++ operation did not return its isolated clock"
                )
            return output, mean(raw)

        def reference_call():
            if faster:
                clock = diagnostic_operator_clock.OperatorClock()
                with clock.patch(
                    method, "reference", timing_reference=correlation_timing_reference
                ):
                    output = direct_diagnostic(inputs, recipes["reference"])
                return output, clock.elapsed_ms
            clock = Clock()
            with instrumented(clock, specs["reference"]):
                output = direct_diagnostic(inputs, recipes["reference"])
            if clock.precomputed or clock.spawned:
                raise ValueError(
                    "The independent adapter returns stored values or runs a separate process"
                )
            elapsed = sum(
                duration
                for name, calls in clock.calls.items()
                if name.startswith("operator.")
                for duration, _ in calls
            )
            return output, elapsed

        def reference():
            measured = [reference_call() for _ in range(repeats)]
            return measured[-1][0], mean(elapsed for _, elapsed in measured)

        operations = {"native": native, "reference": reference}
        pilot = paired_trials(operations, 3)
        fastest, slowest = sorted(
            median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
        )
        repeats = max(1, min(32, math.ceil(1 / fastest), math.floor(20 / slowest)))
        trials = paired_trials(operations, args.samples)
        if faster:
            # Clock the archived public reference once, as the swapped baseline's provenance.
            clock = Clock()
            with instrumented(clock, specs["reference"]):
                public = direct_diagnostic(inputs, recipes["reference"])
            public_ms = sum(
                duration
                for name, calls in clock.calls.items()
                if name.startswith("operator.")
                for duration, _ in calls
            )
    pair = timing_pair(scope, trials, operation=CLI_SCOPE, warmups=WARMUPS)
    if faster:
        if digest(public) != pair["reference_output"]:
            raise ValueError("The timing baseline does not reproduce the archived reference output")
        pair["reference_route"] = reference_route
        pair["timing_reference"] = timing_reference(
            reference_route, node["implementation"], pair["reference_output"], public_ms
        )
    if limit := reference_limit(method, node):
        pair["reference_limit"] = limit
    return {
        "method": method,
        **pair,
        **receipt(trials, CLI_SCOPE),
        "order": ORDER,
        "calls_per_sample": repeats,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "native_threads": 1,
        "native_call": call,
        "native_revision": args.revision,
        "native_version": args.version,
        "native_library_sha256": args.library_sha256,
        "native_executable_sha256": sha256(
            Path(runner["executable"]).read_bytes()
        ).hexdigest(),
        "reference_call": reference_route,
        "reference_runtime": args.runtime,
    }


def reference_limit(method, node):
    if method == diagnostic.supplements.NORMALIZE and node["parameters"].get("invalid"):
        return "The fixture observes an input refusal and performs no successful normalization."
    if (
        method == diagnostic.supplements.SHAP
        and node["parameters"].get("method") != "exact_shap"
    ):
        return (
            "The exact or analytic oracle evaluates a different explanation algorithm."
        )
    return CLI_REFERENCE_LIMITS.get(method)


def sdk_case(args, scope, fixture, pair):
    if not pair or pair["sdk"] != "Python":
        raise ValueError("No matching public Python SDK recipe pair")
    if scope["method"] == TREE_SHAP:
        raise ValueError(
            "The reference rebuilds and fits its scikit-learn tree in the SDK controller. "
            "The binding receives the flattened fitted tree."
        )
    if scope["method"] == "model_selection.fanova":
        raise ValueError(
            "The reference recipe adds a second deterministic stock forest fit and NumPy integration controls."
        )
    if (
        scope["method"] == "model_selection.mixed_effects"
        and not diagnostic.OPTIONAL_BACKENDS["mixed"][2]()
    ):
        raise ValueError(
            "The timed native build omits the optional mixed-effects backend."
        )
    root, case = fixture
    inputs, routes = operands(case, root)
    recipes = {"binding": routes["methods"], "reference": routes["reference"]}
    left, right = recipes["binding"], recipes["reference"]
    [left_node], [right_node] = left["pipeline"], right["pipeline"]
    if {k: v for k, v in left.items() if k != "pipeline"} != {
        k: v for k, v in right.items() if k != "pipeline"
    } or {
        k: v
        for k, v in left_node.items()
        if k not in {"implementation", "reference_runtime"}
    } != {
        k: v
        for k, v in right_node.items()
        if k not in {"implementation", "reference_runtime"}
    }:
        raise ValueError("The declared SDK diagnostic workload differs between arms")
    specs = diagnostic_specs(scope["method"], scope["scenario"], inputs, recipes)
    runs = {run["id"]: run for run in scope["runs"] if run["mode"] == "sdk"}
    executed = {}

    def execute(arm):
        output, result, elapsed = diagnostic.sdk_run(inputs, recipes[arm])
        run = runs[pair[arm]]
        execution = result["sdk_execution"]
        actual = {
            "recipe_sha256": sha256(execution["recipe"].encode()).hexdigest(),
            "output_sha256": digest(output),
        }
        if any(actual[field] != run[field] for field in actual):
            raise ValueError(
                f"{arm}: the executed SDK diagnostic recipe or output differs from the archive"
            )
        if (
            execution["entry_point"] != run["entry_point"]
            or execution["recipe_format"] != "json"
        ):
            raise ValueError(
                f"{arm}: the SDK used a different public recipe entry point"
            )
        executed[arm] = actual
        return None, elapsed

    pattern = {}

    def method_trial(arm):
        clock = Clock()
        with instrumented(clock, specs[arm]):
            _, wall = execute(arm)
        if clock.precomputed or clock.spawned:
            raise ValueError(
                f"{arm}: the SDK operator returns precomputed values or spawns an external process"
            )
        observed = {
            name: rows
            for name, rows in clock.calls.items()
            if name.startswith("operator.")
        }
        if not observed:
            raise ValueError(f"{arm}: the SDK did not execute a measurable diagnostic")
        signature = {name: len(rows) for name, rows in observed.items()}
        if pattern.setdefault(arm, signature) != signature:
            raise ValueError(f"{arm}: the SDK operator call pattern varied")
        return wall, sum(elapsed for rows in observed.values() for elapsed, _ in rows)

    with prepared_profile(recipes["reference"]):
        methods = paired_trials(
            {arm: lambda arm=arm: method_trial(arm) for arm in recipes},
            args.sdk_samples,
        )
        pipelines = paired_trials(
            {arm: lambda arm=arm: execute(arm) for arm in recipes}, args.sdk_samples
        )
    result = {
        "method": scope["method"],
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "binding": pair["binding"],
        "reference": pair["reference"],
        "executed": executed,
        "runtime": args.runtime,
        "pipeline": receipt(pipelines, SDK_SCOPE),
    }
    limit = reference_limit(scope["method"], left_node)
    if limit:
        result["operator_exclusion"] = limit
        result["pipeline"]["reference_limit"] = limit
    elif pattern["binding"] == pattern["reference"]:
        result["operator"] = receipt(methods, METHOD_SCOPE)
        result["shared_ms"] = mean(
            wall - elapsed
            for rows in methods.values()
            for wall, elapsed in rows[WARMUPS:]
        )
    else:
        result["operator_exclusion"] = "Outermost SDK operator call patterns differ"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "sdk-timings", "library", "probe", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--category", choices=("diagnostics", "model_selection"), default="diagnostics"
    )
    parser.add_argument("--mode", choices=("cli", "sdk", "both"), default="both")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--sdk-samples", type=int, default=3)
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    if args.samples < 3 or args.sdk_samples < 3:
        parser.error("sample counts must be at least three")
    args.library = args.library.resolve()
    args.probe = args.probe.resolve()
    args.role_runner = args.probe.with_name("n4m_standalone_role_runner")
    if Path(library_path()).resolve() != args.library:
        raise ValueError("N4M_LIB_PATH must identify the timed native library")
    args.library_sha256 = sha256(args.library.read_bytes()).hexdigest()
    args.runtime = {
        "python": platform.python_version(),
        **package_versions(
            "numpy",
            "scipy",
            "scikit-learn",
            "statsmodels",
            "hdbscan",
            "shap",
            "numba",
            "nirs4all",
        ),
        "native_library_sha256": args.library_sha256,
        "native_revision": args.revision,
        "cpu_affinity": [min(os.sched_getaffinity(0))],
    }
    catalog = read(args.campaign)
    sdk_catalog = read(args.sdk_timings)
    campaign_sha256 = sha256(args.campaign.read_bytes()).hexdigest()
    if sdk_catalog["campaign_sha256"] != campaign_sha256:
        raise ValueError("The archived SDK pairs name another campaign")
    current = {
        "schema": SCHEMA,
        "category": args.category,
        "campaign_sha256": campaign_sha256,
        "sdk_timings_sha256": sha256(args.sdk_timings.read_bytes()).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    frozen = candidates(args.manifest, args.category)
    sdk = {key_of(row): row["pairs"][0] for row in sdk_catalog["cases"] if row["pairs"]}
    modes = ("cli", "sdk") if args.mode == "both" else (args.mode,)
    with pinned_cpu(), threadpool_limits(limits=1):
        for scope in catalog["scopes"]:
            method, scenario, fixture_sha256 = key = scope_key(scope)
            if (
                method.partition(".")[0] != args.category
                or args.method
                and method not in args.method
            ):
                continue
            for mode in modes:
                failures = []
                for fixture in frozen.get(key, ()):
                    try:
                        observed = (
                            direct_case(args, scope, fixture)
                            if mode == "cli"
                            else sdk_case(args, scope, fixture, sdk.get(key))
                        )
                        current[mode].append(observed)
                    except (
                        ArithmeticError,
                        AttributeError,
                        ImportError,
                        KeyError,
                        OSError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ) as error:
                        message = str(error).strip() or type(error).__name__
                        if message not in failures:
                            failures.append(message)
                    else:
                        break
                else:
                    current["excluded"].append(
                        {
                            "method": method,
                            "fixture": scenario,
                            "fixture_sha256": fixture_sha256,
                            "mode": mode,
                            "reason": " / ".join(failures)
                            or "No frozen paired recipes",
                        }
                    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        gzip.compress(json.dumps(current, sort_keys=True).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
