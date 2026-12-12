# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure paired calibration, external parameters, encoding and physical axes."""

import argparse
import hashlib
import json
import subprocess
import sys
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.paired_operator_timing import (
    CPP_IN_PROCESS,
    SDK_NODE_TIMING,
    sdk_node_clock,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    CPP_MULTIBLOCK_OPERATOR,
    CPP_REFERENCE_OPERATOR,
    ENCODER_KINDS,
    write_json,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_anchored_spectral_fixtures import PROFILES, match_mode
from benchmarks.cross_binding.run_domain_cli_pairs import direct
from benchmarks.cross_binding.run_domain_transform_qualification import (
    ENCODING,
    sdk_run,
)
from benchmarks.cross_binding.run_mixture_cli_pairs import direct as direct_mixture
from benchmarks.cross_binding.run_mixup_qualification import (
    sdk_mixture as sdk_mixture_reference,
)
from benchmarks.cross_binding.run_multiblock_cli_pairs import DRIVER as SOPLS_DRIVER
from benchmarks.cross_binding.run_multiblock_observation_sdk import (
    FIT_RESULT_OBSERVATIONS,
    OPERATIONS,
    observe,
    sdk_observe,
)
from benchmarks.cross_binding.run_sdk_mixture_reference import mixture_edge
from benchmarks.cross_binding.run_transform_qualification import spectra
from benchmarks.cross_binding.sdk_mixture_route import (
    CAPTURE,
    CONTROL,
    mixture_ids,
    sdk_mixture,
    standalone_mixture,
)
from benchmarks.cross_binding.spectral_estimator_probe import native_clock

CLI_TIMING = "Calibration fit and held-out projection"
SDK_TIMING = "Public nirs4all JSON recipe"
CPP_SUBPROCESS_SUFFIX = ", including C++ subprocess startup and data transfer"
CPP_CLI_TIMING = f"C ABI calibration fit and held-out projection calls, {CPP_IN_PROCESS}"


def timed_runner(runner):
    """A role-runner configuration that returns the in-process operator clock."""
    return {**runner, "operator_trials": 1, "operator_measurements": []}


def native_node_scope(calls):
    """The C ABI node scope; the probe repeats the calibration fit for each transform call."""
    if calls == 1:
        return SDK_NODE_TIMING
    return f"{SDK_NODE_TIMING}, with a C++ calibration fit in each of {calls} transform calls"


def measure_mixture(mode, scenario, inputs, recipe, role, runner):
    step = recipe["pipeline"][1]
    if mode == "sdk":
        if role == "reference":
            output, receipt, elapsed = sdk_mixture_reference(scenario, inputs, recipe)
            output["sample_ids"] = mixture_ids(scenario, len(output["sample_ids"]))
        else:
            pipeline = deepcopy(recipe)
            pipeline["pipeline"][0].update(
                operator="sample_augmentation", params=CONTROL
            )
            pipeline["pipeline"][2]["operator"] = CAPTURE
            output, receipt, elapsed, _ = sdk_mixture(
                scenario, inputs, pipeline, native_runner=runner
            )
        return output, elapsed, {"sdk_execution": receipt["sdk_execution"]}
    if runner:
        timed = timed_runner(runner)
        output = standalone_mixture(
            scenario, inputs, step["method"], step["params"], timed
        )
        return output, sum(timed["operator_measurements"]), {}
    output, elapsed = direct_mixture(
        scenario, inputs, recipe, reference=role == "reference"
    )
    return output, elapsed, {}


def measure_observation(mode, scenario, inputs, recipe, probe, runner):
    [step] = recipe["pipeline"]
    if step["operator"] == "multiblock.sopls":
        return measure_stock_sopls(mode, scenario, inputs, step)
    native_runner = (
        runner
        if probe and (step["method"], step["operation"]) in FIT_RESULT_OBSERVATIONS
        else None
    )
    if mode == "sdk":
        output, receipt, elapsed, _ = sdk_observe(
            scenario, inputs, recipe, native_probe=probe, native_runner=native_runner
        )
        return output, elapsed, {"sdk_execution": receipt["sdk_execution"]}
    partition, name, unit = OPERATIONS[step["operation"]]
    fit, query = inputs["fit"], inputs[partition]
    x, q = (
        np.asarray(block["x"], dtype=np.float32).astype(np.float64)
        for block in (fit, query)
    )
    y = (
        np.linspace(0.125, 1.125, len(x))
        if fit["y"] is None
        else np.asarray(fit["y"], dtype=np.float32)
    ).astype(np.float64)
    if native_runner:
        native_runner = timed_runner(native_runner)
    with native_clock() as clocked:
        started = perf_counter()
        values, _ = observe(
            x,
            y.reshape(len(x), -1),
            q,
            {**step, "native_probe": probe, "native_runner": native_runner},
        )
        elapsed = (perf_counter() - started) * 1000
    if probe:
        # The C++ arm reports its in-process clocks, never the parent's wall clock.
        elapsed = sum(clocked) + sum(native_runner["operator_measurements"] if native_runner else ())
    output = spectra(
        query["sample_ids"],
        np.arange(values.shape[1]),
        values,
        "Declared columns of the observed result",
    )
    return (
        {**output, "name": name, "axis_unit": unit, "input_partition": partition},
        elapsed,
        {},
    )


def measure_stock_sopls(mode, scenario, inputs, step):
    partition, name, unit = OPERATIONS[step["operation"]]
    calibration = partition == "fit"
    with TemporaryDirectory(prefix="n4m-sopls-reference-") as temporary:
        root = Path(temporary)
        plan, result, recipe = (
            root / f"{name}.json" for name in ("plan", "result", "pipeline")
        )
        write_json(
            plan,
            [
                {
                    "id": scenario,
                    "recipe": str(recipe),
                    "data": inputs,
                    "widths": step["blocks"],
                    "components": step["params"]["n_components_per_block"],
                    "calibration": calibration,
                }
            ],
        )
        subprocess.run(
            ["Rscript", "--vanilla", str(SOPLS_DRIVER), mode, str(plan), str(result)],
            check=True,
        )
        [record] = json.loads(result.read_bytes())
        ids = inputs[partition]["sample_ids"]
        if record["id"] != scenario or record["sample_ids"] != ids:
            raise ValueError(
                f"{scenario}: the R reference changed the observed identities"
            )
        values = np.asarray(record["values"], dtype=np.float64).reshape(len(ids), -1)
        output = spectra(
            ids, np.arange(values.shape[1]), values, "Declared SO-PLS predictions"
        )
        execution = {}
        if mode == "sdk":
            sha = hashlib.sha256(recipe.read_bytes()).hexdigest()
            if sha != record["recipe_sha256"]:
                raise ValueError(
                    f"{scenario}: the R SDK executed different recipe bytes"
                )
            execution = {
                "sdk_execution": {
                    "entry_point": "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
                    "recipe_format": "json",
                    "recipe_sha256": sha,
                }
            }
        return (
            {**output, "name": name, "axis_unit": unit, "input_partition": partition},
            record["elapsed_ms"],
            execution,
        )


def run_mode(args):
    build = identify_build(
        args.build,
        PROFILES[args.profile],
        args.profile,
        args.revision,
        device=args.device,
    )
    meta = build["metadata"]
    probe = {
        "library": str(build["library_path"]),
        "probe": str(build["probe"]),
        "revision": args.revision,
        "version": meta["library_version"],
    }
    observations = []
    for root in args.fixtures:
        for case in json.loads((root / "manifest.json").read_bytes())["scenarios"]:
            routes = {route["route"]: route for route in case["routes"]}
            dataset = routes["methods"]["dataset"]
            if dataset["sha256"] != routes["reference"]["dataset"]["sha256"]:
                raise ValueError(
                    f"{case['scenario']}: the operands use different fixtures"
                )
            inputs = read_record(root, dataset)
            recipes = {
                role: read_record(root, routes[role]["recipe"])
                for role in ("methods", "reference")
            }
            cpp = deepcopy(recipes["methods"])
            mixture = case["operation"] == "mixture"
            multiblock = case["operation"] == "multiblock"
            node = cpp["pipeline"][int(mixture)]
            if node.get("controller") == ENCODING:
                node["encoding_kind"] = ENCODER_KINDS[node["operator"]]
            node.update(
                operator=CPP_AUGMENTATION_OPERATOR
                if mixture
                else CPP_MULTIBLOCK_OPERATOR
                if multiblock
                else CPP_REFERENCE_OPERATOR,
                method=case["method"],
            )
            runner = {
                **{k: probe[k] for k in ("library", "revision", "version")},
                "executable": str(
                    build["probe"].with_name("n4m_standalone_role_runner")
                ),
            }
            plan = [
                (
                    "native" if args.profile == "dev-release" else "variant",
                    cpp,
                    runner if mixture else probe,
                )
            ]
            if args.profile == "dev-release":
                reference = recipes["reference"]
                if case["method"] == "models.multiblock.so_pls":
                    stock = deepcopy(reference)
                    stock["pipeline"][0]["operator"] = "multiblock.sopls"
                    plan.append(("third_party", stock, None))
                    reference = deepcopy(reference)
                    reference["pipeline"][0]["operator"] = "numpy.sopls_holdout"
                    reference["language"] = "Python"
                elif node.get("controller") == ENCODING:
                    reference = deepcopy(reference)
                    source = reference["pipeline"][0]
                    kind = recipes["methods"]["pipeline"][0]["operator"].rsplit(".", 1)[-1].lower()
                    source.update(operator="spectral_encoding_reference", params={"kind": kind, **source["params"]})
                plan += [
                    ("binding", recipes["methods"], None),
                    ("reference", reference, None),
                ]
            elif args.binding_variants and not mixture:
                plan.append(("binding", recipes["methods"], None))
            runs, gaps = [], []
            for role, recipe, native_probe in plan:
                mode = args.mode
                identifier = f"{mode}-{role}-{args.profile}"
                implementation = (
                    "n4m C++"
                    if native_probe
                    else recipe["pipeline"][int(mixture)]["operator"]
                )
                r_reference = implementation == "multiblock.sopls"
                first = recipe["pipeline"][0]
                sdk_runner = bool(native_probe) and mode == "sdk" and (
                    mixture
                    or multiblock
                    and (first.get("method"), first.get("operation")) in FIT_RESULT_OBSERVATIONS
                )
                node_clock = (
                    sdk_node_clock(case["method"], case["operation"], case["scenario"], inputs, recipe)
                    if mode == "sdk" and not native_probe and not r_reference
                    else nullcontext([])
                )
                try:
                    with native_clock() as clocked, node_clock as node:
                        if mixture:
                            output, elapsed, execution = measure_mixture(
                                mode, case["scenario"], inputs, recipe, role, native_probe
                            )
                        elif multiblock:
                            output, elapsed, execution = measure_observation(
                                mode, case["scenario"], inputs, recipe, native_probe, runner
                            )
                        elif mode == "cli":
                            output, elapsed = direct(
                                inputs, recipe, native_probe=native_probe
                            )
                            execution = {}
                        else:
                            output, receipt, elapsed = sdk_run(
                                case["scenario"], inputs, recipe, native_probe=native_probe
                            )
                            execution = {"sdk_execution": receipt["sdk_execution"]}
                    if mode == "cli":
                        scope = CPP_CLI_TIMING if native_probe else CLI_TIMING
                        if native_probe and not (mixture or multiblock):
                            elapsed = sum(clocked)
                    elif native_probe and not sdk_runner:
                        # The C ABI calls of the node, clocked by the probe inside the SDK run.
                        elapsed, scope = sum(clocked), native_node_scope(len(clocked))
                    elif native_probe:
                        # The SDK serialises the runner configuration, so its clock stays in the child.
                        scope = SDK_TIMING + CPP_SUBPROCESS_SUFFIX
                    elif node:
                        elapsed, scope = node[0], SDK_NODE_TIMING
                    else:
                        scope = SDK_TIMING
                    runs.append(
                        {
                            "id": identifier,
                            "mode": mode,
                            "implementation": (
                                "multiblock::sopls" if recipe["pipeline"][0]["operation"] == "calibration_fitted"
                                else "multiblock::predict.sopls"
                            )
                            if r_reference
                            else implementation,
                            "role": role,
                            "language": "R"
                            if r_reference
                            else "C++"
                            if native_probe
                            else recipe["language"],
                            "output": output,
                            "elapsed_ms": elapsed,
                            "timing_scope": scope,
                            **execution,
                            **(
                                {
                                    "build": args.profile,
                                    "version": meta["library_version"],
                                }
                                if native_probe
                                else {
                                    "build": args.profile,
                                    "version": meta["library_version"],
                                    "binding_route": "python",
                                }
                                if role == "binding"
                                else {}
                            ),
                        }
                    )
                except (
                    ArithmeticError,
                    AssertionError,
                    ImportError,
                    KeyError,
                    OSError,
                    RuntimeError,
                    subprocess.SubprocessError,
                    TypeError,
                    ValueError,
                ) as error:
                    gaps.append(
                        {
                            "profile": f"{args.profile} {mode} {role}",
                            "reason": str(error),
                        }
                    )
            observations.append(
                {
                    "method": case["method"],
                    "scenario": case["scenario"],
                    "tolerance": case["tolerance"],
                    "mixture": mixture,
                    "fixture_sha256": dataset["sha256"],
                    "runs": runs,
                    "gaps": gaps,
                }
            )
    write_json(args.out, observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, action="append", required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, action="append", default=[])
    parser.add_argument("--binding-variants", action="store_true",
                        help="Measure the Python binding against each requested native build")
    parser.add_argument("--device")
    parser.add_argument("--mode", choices=("cli", "sdk"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode:
        (args.profile,) = args.profile
        return run_mode(args)
    args.out.mkdir(parents=True)
    profiles = tuple(dict.fromkeys(("dev-release", *args.profile)))
    observed = {}
    for profile in profiles:
        for mode in ("cli", "sdk"):
            path = args.out / f"{profile}-{mode}.json"
            command = [
                sys.executable,
                "-m",
                __spec__.name,
                "--build",
                str(args.build),
                "--revision",
                args.revision,
                "--out",
                str(path),
                "--profile",
                profile,
                "--mode",
                mode,
            ]
            for root in args.fixtures:
                command += ["--fixtures", str(root)]
            if args.device:
                command += ["--device", args.device]
            if args.binding_variants:
                command.append("--binding-variants")
            build = identify_build(
                args.build,
                PROFILES[profile],
                profile,
                args.revision,
                device=args.device,
            )
            subprocess.run(command, check=True, env=build["env"])
            for row in json.loads(path.read_bytes()):
                key = row["method"], row["scenario"], row["fixture_sha256"]
                case = observed.setdefault(
                    key, {**row, "runs": {"cli": [], "sdk": []}, "gaps": []}
                )
                case["runs"][mode].extend(row["runs"])
                case["gaps"].extend(row["gaps"])
    host = execution_host()
    for index, case in enumerate(observed.values()):
        edges = []
        for mode, observations in case["runs"].items():
            anchor = next(
                (run for run in observations if run["role"] == "native"), None
            )
            if not anchor:
                continue
            for run in observations:
                if run is anchor:
                    continue
                if not case["mixture"]:
                    edge = match_mode(case, mode, anchor, run, False)
                    edge["timing_paired"] = run["timing_scope"] == anchor["timing_scope"]
                    if run["implementation"] == "multiblock::predict.sopls":
                        edge.update(status="measured", atol=None, rtol=None,
                                    reason="Stock SO-PLS prediction uses a different held-out projection rule.")
                    edges.append(edge)
                    continue
                external = run["role"] == "reference"
                left, right = (anchor, run) if external else (run, anchor)
                runs = {
                    item["id"]: {"outputs": [item["output"]]} for item in (left, right)
                }
                tolerance = case["tolerance"] if external else 1e-12
                try:
                    result = mixture_edge(
                        runs, left["id"], right["id"], "portable_cpp", tolerance
                    )
                except ValueError as error:
                    edges.append(
                        {
                            "mode": mode,
                            "left": left["id"],
                            "right": right["id"],
                            "metric": "Mixture identity",
                            "delta": None,
                            "atol": 0,
                            "status": "fail",
                            "reason": str(error),
                            "timing_paired": False,
                        }
                    )
                    continue
                edges.extend(
                    {
                        "mode": mode,
                        "left": left["id"],
                        "right": right["id"],
                        "metric": metric,
                        "delta": result[field],
                        "atol": tolerance,
                        "status": result["status"],
                        "timing_paired": left["timing_scope"] == right["timing_scope"],
                    }
                    for field, metric in (
                        ("max_abs_error", "Maximum absolute error"),
                        ("max_target_error", "Mixed target absolute error"),
                        ("max_weight_error", "Parent weight absolute error"),
                    )
                )
        write_json(
            args.out / f"{index:04}.json",
            {**case, "host": host, "revision": args.revision, "comparisons": edges},
        )


if __name__ == "__main__":
    main()
