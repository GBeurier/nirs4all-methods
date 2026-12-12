# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure matched diagnostic procedures on their frozen direct and SDK recipes."""

import argparse
import gzip
import json
import math
import os
from copy import deepcopy
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median

import numpy as np
from n4m._ffi import library_path
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import run_diagnostic_qualification as diagnostics
from benchmarks.cross_binding import sdk_diagnostic_supplements as supplements
from benchmarks.cross_binding.augmentation_timing import pinned_cpu, worker
from benchmarks.cross_binding.category_timing_receipts import SCHEMA, cli_spread
from benchmarks.cross_binding.paired_operator_timing import (
    ORDER,
    WARMUPS,
    paired_trials,
    repeated_call,
)
from benchmarks.cross_binding.profile_sdk_operator_timing import (
    FUNCTION_BOUNDARY,
    Clock,
    _arm_specs,
    instrumented,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.remeasure_cli_pairs import digest, timing_pair
from benchmarks.cross_binding.remeasure_diagnostic_timings import direct_case
from benchmarks.cross_binding.remeasure_filter_timings import sample_receipt
from benchmarks.cross_binding.remeasure_python_sdk_pairs import fixtures
from benchmarks.cross_binding.run_reference_typed_fixtures import direct_diagnostic
from benchmarks.cross_binding.run_standalone_originals import mat, matrix_of

QUANTILE_SCOPE = "Compute finite-only Type-7 quantiles and finite counts on prepared calibration spectra"
PROCEDURE_SCOPES = {
    supplements.QUANTILES: QUANTILE_SCOPE,
    supplements.AOM_RIDGE_GRID: "Compute all 50 ridge penalties from floored population variance on prepared calibration spectra",
    supplements.AOM_SCORES: "Score the same identity and finite-difference ridge candidates in the declared folds, without a final refit",
}
SDK_SCOPE = "Run the public Python SDK recipe with the same diagnostic inputs and output capture"
SDK_GENERATOR_LIMIT = (
    "The archived reference controller regenerates fixture scenarios during the SDK run. "
    "The binding uses the cached profiles, so the end-to-end clocks do not compare equivalent work."
)


def boundary_mismatch(method, recipe):
    if method == supplements.SIGNAL:
        return "The reference returns archived signal types and confidence values without running detection."
    if method == "utilities.transfer_metrics":
        return (
            "The reference computes principal angles and explained variance, then inserts constants for "
            "CKA, RV, trustworthiness and Procrustes disparity. The native procedure computes every metric."
        )
    if (
        method == "utilities.sweep"
        and not diagnostics.archive_parameters(
            recipe["pipeline"][0]["parameters"], decode=True
        )["score_only"]
    ):
        return (
            "The native sweep refits the chosen ridge model on all calibration rows. The reference "
            "stops after calculating candidate cross-validation RMSE."
        )
    return None


def procedure_pair(args, scope, inputs, recipes, request):
    method = scope["method"]
    native_node, reference_node = (
        recipes[arm]["pipeline"][0] for arm in ("binding", "reference")
    )
    profile = supplements.profiles()[(reference_node["entry"], reference_node["label"])]
    native_params, reference_params = (
        diagnostics.archive_parameters(node["parameters"], decode=True)
        for node in (native_node, reference_node)
    )
    if native_params != reference_params or reference_params != profile.parameters:
        raise ValueError("The archived procedure parameters differ")
    arrays = {
        name: diagnostics.decode_tensor(field)
        for name, field in inputs["auxiliary"].items()
    }
    for role, (x_name, y_name) in diagnostics.primary_roles(
        reference_node["entry"], reference_node["label"]
    ).items():
        arrays[x_name] = diagnostics.decode_tensor(inputs[role]["x"])
        if y_name is not None:
            arrays[y_name] = diagnostics.decode_tensor(inputs[role]["y"])
    if arrays.keys() != profile.inputs.keys() or any(
        not np.array_equal(values, profile.inputs[name], equal_nan=True)
        for name, values in arrays.items()
    ):
        raise ValueError("The archived procedure operands differ")
    x = arrays["X"]
    template = direct_diagnostic(inputs, recipes["reference"])
    fit = {"X": mat(x)}
    if method == supplements.AOM_SCORES:
        fit.update(Y=mat(arrays["Y"]), fold_ids=arrays["fold_ids"].tolist())
        calculate = partial(
            supplements.score_aom_candidates_reference, arrays, native_params
        )
    elif method == supplements.AOM_RIDGE_GRID:
        calculate = partial(supplements.linear_ridge_grid_reference, x)
    else:
        calculate = partial(
            supplements.finite_column_quantile_reference,
            x,
            native_params["probabilities"],
        )
    native_spec = {
        "id": scope["scenario"],
        "op": "procedure",
        "method_id": method,
        "params": native_params,
        "inputs": fit,
        "operator_clock": True,
    }
    repeats = 1

    def output(fields):
        if fields.keys() != template["fields"].keys():
            raise ValueError(
                "The operation returned different fields from the archived result"
            )
        return {
            **template,
            "fields": {
                name: diagnostics.tensor(
                    np.asarray(values, dtype=template["fields"][name]["dtype"])
                )
                for name, values in fields.items()
            },
        }

    def native():
        result = request(
            json.dumps({**native_spec, "operator_repetitions": repeats}, allow_nan=True)
        )
        if (
            result["status"] != "ok"
            or result["id"] != native_spec["id"]
            or result["symbols"][0] != "n4m_procedure_run"
            or result["operator_calls"] != repeats
        ):
            raise ValueError(
                f"The native procedure clock failed: {result.get('message', result['status'])}"
            )
        fields = result["outputs"]["result"]
        if method == supplements.AOM_SCORES:
            packed = supplements.aom_score_fields(
                matrix_of(fields["candidate_scores"]["value"]),
                fields["score_only"]["value"],
                sum(
                    matrix_of(fields[name]["value"]).size
                    for name in supplements.AOM_FITTED_FIELDS
                ),
            )
            if packed["score_only"] != 1 or packed["fitted_elements"] != 0:
                raise ValueError(
                    "The native AOM candidate score retained a fitted model"
                )
        else:
            packed = {
                name: matrix_of(field["value"])
                if field["kind"] == "double_matrix"
                else field["value"]
                for name, field in fields.items()
                if name in template["fields"]
            }
        return output(packed), result["operator_ms"] / repeats

    def reference():
        fields, elapsed = repeated_call(calculate, repeats)
        return output(fields), elapsed

    operations = {"native": native, "reference": reference}
    pilot = paired_trials(operations, 3)
    fastest, slowest = sorted(
        median(ms for _, ms in rows[WARMUPS:]) for rows in pilot.values()
    )
    repeats = max(1, min(256, math.ceil(2 / fastest), math.floor(25 / slowest)))
    trials = paired_trials(operations, args.samples)
    boundary = PROCEDURE_SCOPES[method]
    pair = {
        "method": method,
        **timing_pair(scope, trials, operation=boundary, warmups=WARMUPS),
        **sample_receipt(trials, boundary),
        "order": ORDER,
        "calls_per_sample": repeats,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "native_threads": 1,
        "native_call": "n4m_procedure_run",
        "native_revision": args.runtime["methods_revision"],
        "native_version": args.runtime["methods_version"],
        "native_library_sha256": args.runtime["methods_library_sha256"],
        "native_executable_sha256": args.runner_sha256,
        "reference_call": reference_node["implementation"],
        "reference_runtime": {
            "python": args.runtime["python"],
            "numpy": version("numpy"),
        },
    }
    cli_spread(pair)
    return pair


def sdk_pair(args, scope, inputs, recipes, pair):
    runs = {run["id"]: run for run in scope["runs"] if run["mode"] == "sdk"}
    executed = {}
    _, specs = _arm_specs(
        scope["method"], "diagnostics", scope["scenario"], inputs, recipes
    )

    def pipeline(arm):
        output, route, elapsed = diagnostics.sdk_run(inputs, deepcopy(recipes[arm]))
        run = runs[pair[arm]]
        execution = route["sdk_execution"]
        actual = {
            "recipe_sha256": sha256(execution["recipe"].encode()).hexdigest(),
            "output_sha256": digest(output),
        }
        if (
            execution["entry_point"] != run["entry_point"]
            or execution["recipe_sha256"] != actual["recipe_sha256"]
            or actual["recipe_sha256"] != run["recipe_sha256"]
        ):
            raise ValueError(f"{arm}: the executed SDK recipe differs from the archive")
        if actual["output_sha256"] != run["output_sha256"]:
            raise ValueError(f"{arm}: the executed SDK output differs from the archive")
        executed[arm] = actual
        return output, elapsed

    patterns = {}

    def compute(arm):
        clock = Clock()
        with instrumented(clock, specs[arm]):
            _, wall = pipeline(arm)
        calls = clock.calls["operator.call"]
        if (
            clock.precomputed
            or clock.spawned
            or len(calls) != 1
            or len(clock.calls["nirs4all.run"]) != 1
        ):
            raise ValueError(
                f"{arm}: no single live diagnostic operation was observed inside the SDK"
            )
        count = len(calls)
        if patterns.setdefault(arm, count) != count:
            raise ValueError(
                f"{arm}: different numbers of SDK operator calls between trials"
            )
        return wall, calls[0][0]

    operation = paired_trials(
        {arm: lambda arm=arm: compute(arm) for arm in recipes}, args.sdk_samples
    )
    trials = paired_trials(
        {arm: lambda arm=arm: pipeline(arm) for arm in recipes}, args.sdk_samples
    )
    wall_clock = sample_receipt(trials, SDK_SCOPE)
    if (
        scope["method"].startswith("utilities.")
        and scope["method"] != supplements.QUANTILES
    ):
        wall_clock["reference_limit"] = SDK_GENERATOR_LIMIT
    return {
        "method": scope["method"],
        "fixture": scope["scenario"],
        "fixture_sha256": scope["fixture_sha256"],
        "binding": pair["binding"],
        "reference": pair["reference"],
        "executed": executed,
        "pipeline": wall_clock,
        "operator": sample_receipt(operation, FUNCTION_BOUNDARY),
        "shared_ms": mean(
            wall - elapsed
            for clock in operation.values()
            for wall, elapsed in clock[WARMUPS:]
        ),
        "runtime": args.runtime,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "campaign", "sdk-timings", "runner", "library", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--sdk-samples", type=int, default=5)
    parser.add_argument(
        "--category", choices=("utilities", "aom_pop"), default="utilities"
    )
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    if min(args.samples, args.sdk_samples) < 3:
        parser.error("Sample counts must be at least three")
    if Path(library_path()).resolve() != args.library.resolve():
        raise ValueError(
            "Set N4M_LIB_PATH to the library used by the standalone runner"
        )
    args.runtime = {
        **diagnostics.runtime(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
    }
    args.runner = args.runner.resolve(strict=True)
    args.runner_sha256 = sha256(args.runner.read_bytes()).hexdigest()
    campaign_raw, sdk_raw = args.campaign.read_bytes(), args.sdk_timings.read_bytes()
    campaign, sdk = (
        json.loads(gzip.decompress(data)) for data in (campaign_raw, sdk_raw)
    )
    campaign_sha = sha256(campaign_raw).hexdigest()
    if sdk["campaign_sha256"] != campaign_sha:
        raise ValueError("The SDK timing index names another campaign")
    scopes = [
        scope
        for scope in campaign["scopes"]
        if scope["method"].startswith(f"{args.category}.")
        and (
            args.category == "utilities"
            or any(run["role"] == "reference" for run in scope["runs"])
        )
        and (not args.method or scope["method"] in args.method)
    ]
    if not scopes:
        parser.error("No archived utility matches the request")
    matched = dict(fixtures(sorted(args.archive.glob("*/manifest.json"))))
    sdk_pairs = {
        (case["method"], case["fixture"], case["fixture_sha256"]): case["pairs"][0]
        for case in sdk["cases"]
        if case["method"].startswith(f"{args.category}.")
    }
    direct_args = argparse.Namespace(
        role_runner=args.runner,
        probe=args.runner.with_name("n4m_spectral_estimator_probe"),
        library=args.library.resolve(),
        library_sha256=sha256(args.library.read_bytes()).hexdigest(),
        revision=args.runtime["methods_revision"],
        version=args.runtime["methods_version"],
        runtime=args.runtime,
        samples=args.samples,
    )
    receipt = {
        "schema": SCHEMA,
        "category": args.category,
        "campaign_sha256": campaign_sha,
        "sdk_timings_sha256": sha256(sdk_raw).hexdigest(),
        "cli": [],
        "sdk": [],
        "excluded": [],
    }
    with (
        pinned_cpu(),
        threadpool_limits(limits=1),
        worker([args.runner, "--single-thread"]) as (identity, request),
    ):
        if (
            Path(identity["library_path"]).resolve() != args.library.resolve()
            or identity["git_revision"] != args.runtime["methods_revision"]
            or identity["version"] != args.runtime["methods_version"]
        ):
            raise ValueError("The timing worker loaded a different native build")
        for scope in scopes:
            key = scope["method"], scope["scenario"], scope["fixture_sha256"]
            identity = {"method": key[0], "fixture": key[1], "fixture_sha256": key[2]}
            for mode in ("cli", "sdk"):
                try:
                    root, case = matched[key]
                    routes = {route["route"]: route for route in case["routes"]}
                    inputs, reference_inputs = (
                        read_record(root, routes[arm]["dataset"])
                        for arm in ("methods", "reference")
                    )
                    if inputs != reference_inputs:
                        raise ValueError("The two archived dataset members differ")
                    recipes = {
                        arm: read_record(root, routes[route]["recipe"])
                        for arm, route in (
                            ("binding", "methods"),
                            ("reference", "reference"),
                        )
                    }
                    if reason := boundary_mismatch(key[0], recipes["reference"]):
                        raise ValueError(reason)
                    if mode == "sdk":
                        result = sdk_pair(args, scope, inputs, recipes, sdk_pairs[key])
                    elif key[0] in PROCEDURE_SCOPES:
                        result = procedure_pair(args, scope, inputs, recipes, request)
                    else:
                        # The C ABI call against the bare reference operation, as for diagnostics.
                        result = direct_case(direct_args, scope, (root, case))
                except (KeyError, RuntimeError, ValueError) as error:
                    receipt["excluded"].append(
                        {**identity, "mode": mode, "reason": str(error)}
                    )
                    print(mode, *key[:2], str(error), flush=True)
                else:
                    receipt[mode].append(result)
                    print(mode, *key[:2], "verified", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(
        gzip.compress((json.dumps(receipt, sort_keys=True) + "\n").encode(), mtime=0)
    )
    print(
        f"{len(receipt['cli'])} CLI, {len(receipt['sdk'])} SDK, {len(receipt['excluded'])} exclusions"
    )


if __name__ == "__main__":
    main()
