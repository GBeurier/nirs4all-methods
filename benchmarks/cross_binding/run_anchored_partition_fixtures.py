# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure fold membership and calibration retention against portable C++."""

import argparse
import json
import os
import subprocess
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.paired_operator_timing import (
    CPP_IN_PROCESS,
    SDK_NODE_TIMING,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_DIAGNOSTIC_OPERATOR,
    classification_check,
    compare_diagnostic_outputs,
    compare_fold_outputs,
    compare_retention,
    compare_selection,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_anchored_spectral_fixtures import PROFILES
from benchmarks.cross_binding.run_classification_qualification import sdk_classify
from benchmarks.cross_binding.run_diagnostic_qualification import (
    SPECTRAL_DIAGNOSTICS,
    supports_runner_diagnostic,
)
from benchmarks.cross_binding.run_diagnostic_qualification import (
    sdk_run as sdk_diagnostic,
)
from benchmarks.cross_binding.run_filter_qualification import sdk_filter
from benchmarks.cross_binding.run_r_diagnostic_cohort import same_seed_edges
from benchmarks.cross_binding.run_reference_typed_fixtures import (
    direct_classification,
    direct_diagnostic,
    direct_folds,
    direct_retention,
    direct_selection,
    operands,
)
from benchmarks.cross_binding.run_selector_qualification import sdk_select
from benchmarks.cross_binding.run_splitter_qualification import sdk_split
from benchmarks.cross_binding.spectral_estimator_probe import native_clock

DIRECT = {
    "folds": direct_folds,
    "retention": direct_retention,
    "classification": direct_classification,
    "diagnostics": direct_diagnostic,
    "selection": direct_selection,
}
SDK = {"folds": sdk_split, "retention": sdk_filter, "classification": sdk_classify}
CPP_SUBPROCESS_SUFFIX = ", including C++ subprocess startup and data transfer"
CLI_SCOPE = "C++ operation and ordered output capture"
SDK_SCOPE = "Public nirs4all JSON recipe with a native C++ operator"


def in_process(clocked, measurements):
    """The C++ clocks reported by the probe or role runner, or None without one."""
    values = [*clocked, *measurements]
    measurements.clear()
    return sum(values) if values else None


def native_diagnostic_configuration(recipe, build, runner, observed):
    recipe = deepcopy(recipe)
    [node] = recipe["pipeline"]
    entry = node["entry"]
    if supports_runner_diagnostic(entry):
        runner["route"] = "role_runner"
    elif entry in SPECTRAL_DIAGNOSTICS:
        runner.update(route="spectral_probe", executable=str(build["probe"]))
    else:
        runner.update(
            route="probe",
            executable=str(build["probe"].with_name("n4m_diagnostics_live_native")),
        )
    runner["shapes"] = {
        key: value["shape"] for key, value in observed["fields"].items()
    }
    node.update(operator=CPP_DIAGNOSTIC_OPERATOR, implementation="Methods C++")
    return recipe


def run_native(operation, scenario, inputs, recipe, profile, build, observed):
    meta = build["metadata"]
    probe_operation = operation in {"retention", "selection"}
    runner = {
        "executable": str(
            build["probe"]
            if probe_operation
            else build["probe"].with_name("n4m_standalone_role_runner")
        ),
        "library": str(build["library_path"]),
        "revision": meta["library_revision"],
        "version": meta["library_version"],
        "threads": meta["effective_threads"],
    }
    if operation == "diagnostics":
        recipe = native_diagnostic_configuration(recipe, build, runner, observed)
    if operation in {"folds", "classification"} or runner.get("route") == "role_runner":
        runner.update(operator_trials=1, operator_measurements=[])
    measurements = runner.get("operator_measurements", [])
    env = {
        key: build["env"][key]
        for key in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES",
        )
        if key in build["env"]
    }
    with patch.dict(os.environ, env):
        with native_clock() as clocked:
            started = perf_counter()
            direct = DIRECT[operation](inputs, recipe, native_runner=runner)
            elapsed = (perf_counter() - started) * 1000
        cli_clock = in_process(clocked, measurements)
        with native_clock() as clocked:
            if operation == "diagnostics":
                pipeline, receipt, sdk_ms = sdk_diagnostic(inputs, recipe, native=runner)
            elif operation == "selection":
                pipeline, receipt, sdk_ms = sdk_select(
                    scenario, inputs, recipe, native_probe=runner
                )
            else:
                pipeline, receipt, sdk_ms = SDK[operation](
                    scenario, inputs, recipe, native_runner=runner
                )
        sdk_clock = in_process(clocked, measurements)
    role = "native" if profile in {"dev-release", "analysis-all"} else "variant"
    common = {
        "role": role,
        "implementation": "n4m C++",
        "language": "C++",
        "build": profile,
        "version": meta["library_version"],
    }
    yield {
        **common,
        "mode": "cli",
        "id": f"cli-cpp-{profile}",
        "output": direct,
        # Only routes without an in-process C++ clock keep the parent's wall clock.
        "elapsed_ms": elapsed if cli_clock is None else cli_clock,
        "timing_scope": CLI_SCOPE + CPP_SUBPROCESS_SUFFIX
        if cli_clock is None
        else f"C++ operation calls, {CPP_IN_PROCESS}",
    }
    yield {
        **common,
        "mode": "sdk",
        "id": f"sdk-cpp-{profile}",
        "output": pipeline,
        "elapsed_ms": sdk_ms if sdk_clock is None else sdk_clock,
        "timing_scope": SDK_SCOPE + CPP_SUBPROCESS_SUFFIX
        if sdk_clock is None
        else SDK_NODE_TIMING,
        "sdk_execution": receipt["sdk_execution"],
    }


def evaluate(scope, fixtures, raw, builds):
    operation = scope["operation"]
    inputs, recipes = operands(scope, fixtures)
    runs = {"cli": [], "sdk": []}
    edges = []
    gaps = []
    for mode, observations in runs.items():
        for arm in ("methods", "reference"):
            identifier = f"{mode}-{arm}"
            if identifier not in raw:
                gaps.append(
                    {
                        "reason": raw.get("error")
                        or f"The current run did not return {identifier}"
                    }
                )
                continue
            data = raw[identifier]
            role = "binding" if arm == "methods" else "reference"
            recipe = recipes[arm]
            operator = recipe["pipeline"][-1 if operation == "classification" else 0][
                "operator"
            ]
            if operation == "diagnostics":
                operator = recipe["pipeline"][0]["implementation"]
            run = {
                "id": identifier,
                "mode": mode,
                "implementation": operator,
                "role": role,
                "language": "R" if "::" in operator else recipe["language"],
                "output": data["output"],
                "elapsed_ms": data["elapsed_ms"],
                "timing_scope": "Operator and ordered output capture",
            }
            if mode == "sdk":
                run["sdk_execution"] = data["receipt"]["sdk_execution"]
            if "version" in data:
                run["version"] = data["version"]
            if (
                role == "reference" and scope["method"] == "model_selection.mixed_effects"
                and (versions := run["output"].get("reference_versions"))
            ):
                run.update(language="R", version=versions["lme4"])
            observations.append(run)
    if any(len(side) != 2 for side in runs.values()):
        return {"runs": {}, "comparisons": [], "gaps": gaps}
    for profile, build in builds.items():
        try:
            cli, sdk = run_native(
                operation,
                scope["scenario"],
                inputs,
                recipes["methods"],
                profile,
                build,
                raw["cli-methods"]["output"],
            )
        except (
            ArithmeticError,
            KeyError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            ValueError,
        ) as error:
            gaps.append({"profile": profile, "reason": str(error)})
        else:
            runs["cli"].append(cli)
            runs["sdk"].append(sdk)
    alternative = (
        recipes["reference"].get("comparison_scope") == "exploratory_default_quantile"
    )
    for mode, observations in runs.items():
        native = next((r for r in observations if r["role"] == "native"), None)
        if native is None:
            continue
        for other in observations:
            if other is native:
                continue
            external = other["role"] == "reference"
            left, right = (native, other) if external else (other, native)
            if operation == "selection":
                result = compare_selection(left["output"], right["output"])
                selected_left = set(left["output"]["selected_columns"])
                selected_right = set(right["output"]["selected_columns"])
                edges.append(
                    {
                        "mode": mode,
                        "left": left["id"],
                        "right": right["id"],
                        "delta": len(selected_left ^ selected_right),
                        "metric": "Selected column differences",
                        "atol": 0,
                        "status": "pass" if result["passed"] else "fail",
                    }
                )
                if selected_left == selected_right:
                    a, b = (
                        np.asarray(run["output"]["values"]) for run in (left, right)
                    )
                    if a.shape == b.shape:
                        edges.append(
                            {
                                "mode": mode,
                                "left": left["id"],
                                "right": right["id"],
                                "delta": float(np.max(np.abs(a - b), initial=0)),
                                "metric": "Selected values absolute error",
                                "atol": 0,
                                "status": "pass" if np.array_equal(a, b) else "fail",
                            }
                        )
                continue
            if operation == "classification":
                tolerance = scope["tolerance"] if external else 1e-12
                delta = classification_check(
                    {"outputs": left["output"]},
                    {"outputs": right["output"]},
                    tolerance,
                    left["id"],
                    right["id"],
                )
                for field in delta["fields"]:
                    metric, value = (
                        ("Different class labels", field["different_labels"])
                        if "different_labels" in field
                        else (
                            f"{field['field']} absolute error",
                            field["maximum_absolute_difference"],
                        )
                    )
                    edges.append(
                        {
                            "mode": mode,
                            "left": left["id"],
                            "right": right["id"],
                            "delta": value,
                            "metric": metric,
                            "atol": field.get("atol", 0),
                            "status": "pass" if field["passed"] else "fail",
                        }
                    )
                continue
            if operation == "diagnostics":
                actual, expected = left["output"], right["output"]
                if not external and "attribution_standard_error" in expected["fields"]:
                    delta = same_seed_edges(actual, expected)
                else:
                    delta = compare_diagnostic_outputs(actual, expected)
                for field in delta:
                    edges.append(
                        {
                            "mode": mode,
                            "left": left["id"],
                            "right": right["id"],
                            "delta": field.get(
                                "measured_difference", field.get("max_absolute_error")
                            ),
                            "metric": f"{field['field']} · {field['metric']}",
                            "atol": field.get("atol"),
                            "status": "pass" if field["status"] == "pass" else "fail",
                        }
                    )
                continue
            compare = (
                compare_retention if operation == "retention" else compare_fold_outputs
            )
            delta = compare(left["output"], right["output"])
            passed = delta["passed"] and (
                external or not delta.get("order_differences", 0)
            )
            status = (
                "measured"
                if external and alternative
                else ("pass" if passed else "fail")
            )
            for name in ("membership_differences", "order_differences"):
                if name not in delta:
                    continue
                edges.append(
                    {
                        "mode": mode,
                        "left": left["id"],
                        "right": right["id"],
                        "delta": delta[name],
                        "metric": name.replace("_", " "),
                        "atol": 0,
                        "status": status,
                    }
                )
    scopes = {run["id"]: run["timing_scope"] for side in runs.values() for run in side}
    for edge in edges:
        edge["timing_paired"] = scopes[edge["left"]] == scopes[edge["right"]]
    return {"runs": runs, "comparisons": edges, "gaps": gaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "typed-runs", "build", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--operation", choices=tuple(DIRECT), default="folds")
    parser.add_argument(
        "--baseline", choices=("dev-release", "analysis-all"), default="dev-release"
    )
    parser.add_argument("--device")
    parser.add_argument("--profile", choices=PROFILES, action="append")
    parser.add_argument("--method", action="append")
    args = parser.parse_args()
    profiles = tuple(dict.fromkeys((args.baseline, *(args.profile or ()))))
    builds = {
        name: identify_build(
            args.build,
            PROFILES.get(name, "native_c_abi"),
            name,
            args.revision,
            device=args.device,
        )
        for name in profiles
    }
    scopes = json.loads((args.fixtures / "manifest.json").read_bytes())["scenarios"]
    args.out.mkdir(parents=True)
    results = []
    host = execution_host()
    for scope in scopes:
        method, scenario = scope["method"], scope["scenario"]
        if scope["operation"] != args.operation or (
            args.method and method not in args.method
        ):
            continue
        fixture = scope["routes"][0]["dataset"]["sha256"]
        try:
            raw = json.loads(
                (
                    args.typed_runs / f"{fixture[:12]}-{method}-{scenario}.json"
                ).read_bytes()
            )
            row = evaluate(scope, args.fixtures, raw, builds)
        except (
            ArithmeticError,
            AssertionError,
            KeyError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            row = {"runs": {}, "comparisons": [], "gaps": [{"reason": str(error)}]}
        write_json(
            args.out / f"{len(results):04}.json",
            {
                "method": method,
                "scenario": scenario,
                "fixture_sha256": fixture,
                "revision": args.revision,
                "host": host,
                **row,
            },
        )
        print(
            method,
            scenario,
            dict(Counter(edge["status"] for edge in row["comparisons"])),
            row["gaps"],
            flush=True,
        )
        results.append(row)
    write_json(
        args.out / "summary.json",
        {
            "scopes": len(results),
            "profiles": profiles,
            "comparisons": dict(
                Counter(
                    edge["status"] for row in results for edge in row["comparisons"]
                )
            ),
            "uncovered_scopes": sum(not row["comparisons"] for row in results),
        },
    )


if __name__ == "__main__":
    main()
