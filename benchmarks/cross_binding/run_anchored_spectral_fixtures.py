# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure matched transform runs with a direct C++ anchor in each execution mode."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from n4m import roles

from benchmarks.cross_binding import reference_model
from benchmarks.cross_binding.cpp_pipeline_spectral import (
    RESAMPLER_OPERATOR,
    CppProbeResampler,
    CppProbeTransformer,
    missing_resampler_options,
)
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_typed_evidence import compare
from benchmarks.cross_binding.paired_operator_timing import (
    CPP_IN_PROCESS,
    SDK_NODE_TIMING,
)
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_AUGMENTATION_OPERATOR,
    write_json,
)
from benchmarks.cross_binding.published_references.baselines import (
    WHITTAKER_METHODS,
    pybaselines_transform,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualify_compute_variants import CUDA
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.reference_identity_worker import ASTROPY_RAW_ABSORBANCE
from benchmarks.cross_binding.run_augmentation_qualification import (
    CAPTURE as AUGMENTED_CALIBRATION,
)
from benchmarks.cross_binding.run_augmentation_qualification import (
    compare_augmentation,
    sdk_augmentation,
)
from benchmarks.cross_binding.run_reference_transform_fixtures import (
    matrix,
    measure,
    operands,
)
from benchmarks.cross_binding.run_transform_qualification import (
    CAPTURE,
    declared_unit,
    missing_splice_options,
    runtime_versions,
    sdk_transform,
    spectra,
)
from benchmarks.cross_binding.run_transform_qualification import UNIT as RESAMPLER_UNIT
from benchmarks.cross_binding.spectral_estimator_probe import (
    native_clock,
    probe_transform,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    POSITIONAL_OUTPUT_UNITS,
    positional_output,
)
from benchmarks.cross_binding.validation_limits import SDK_LIMITS

PROFILES = {
    "dev-release": "native_c_abi",
    "blas-on": "native_blas",
    "omp-on": "native_openmp",
    "blas-omp": "native_blas_openmp",
    "cuda-on": CUDA,
}
MODES = {"cli": "out-n4a", "sdk": "in-n4a"}


def octave_spectral_runs(source):
    def read(name):
        return json.loads((source / name).read_bytes())

    binding = {mode: read(f"python-{mode}-spectra.json") for mode in MODES}
    reviewed = {row["scenario"]: row for row in read("summary.json")["observations"]}
    for job, cli, sdk in zip(
        read("request.json"), read("cli.json"), read("sdk.json"), strict=True
    ):
        if job["operation"] != "spectra":
            continue
        scenario = job["scenario"]
        if any(run["matrix_sha256"] != job["input_sha256"] for run in (cli, sdk)):
            raise ValueError(
                f"{scenario}: the Octave receipt changed the expected input bytes"
            )
        recipe = Path(job["recipes"]["reference"]).read_bytes()
        if hashlib.sha256(recipe).hexdigest() != sdk["reference"]["recipe_sha256"]:
            raise ValueError(f"{scenario}: the Octave SDK executed a different recipe")
        runs = []
        for mode, prefix in MODES.items():
            observed = binding[mode][scenario]
            octave = (cli if mode == "cli" else sdk)["reference"]
            shape = {
                key: value
                for key, value in observed.items()
                if key not in {"elapsed_ms", "recipe_sha256", "sdk_execution", "values"}
            }
            operators = (
                (
                    "methods",
                    "binding",
                    "Python",
                    "n4m.roles.BEADS",
                    observed,
                    observed["sdk_execution"],
                ),
                (
                    "reference",
                    "reference",
                    "GNU Octave",
                    "BEADS toolbox / beads(y, d, fc, r, lam0, lam1, lam2)",
                    octave,
                    {
                        "entry_point": "nirs4all.run",
                        "recipe_format": "json",
                        "recipe_sha256": octave["recipe_sha256"],
                    },
                ),
            )
            for arm, role, language, operator, result, execution in operators:
                values = np.asarray(
                    result["values"], dtype=job["fixture_dtype"]
                ).tolist()
                runs.append(
                    {
                        "id": f"{prefix}-{arm}",
                        "mode": prefix,
                        "role": role,
                        "outputs": [{**shape, "values": values}],
                        "recipe": {
                            "language": language,
                            "pipeline": [{"operator": operator}],
                        },
                        "runtime": {
                            "elapsed_ms": result["elapsed_ms"],
                            "sdk_execution": execution,
                            "timing_scope": f"BEADS transformation in {language}",
                        },
                    }
                )
        outcome = reviewed[scenario]
        edges = [
            {
                **edge,
                "left": edge["left"]
                .replace("cli-", "out-n4a-")
                .replace("sdk-", "in-n4a-"),
                "status": "warning"
                if outcome["status"] == "warning" and edge["status"] == "fail"
                else edge["status"],
            }
            for edge in outcome["comparisons"]
        ]
        yield (
            (job["method"], scenario),
            {
                "fixture_sha256": job["fixture_sha256"],
                "runs": runs,
                "comparisons": edges,
            },
        )


def native_augmentation(scope, inputs, recipe, build, *, direct_only=False):
    method, scenario = scope["method"], scope["scenario"]
    _, node, _ = recipe["pipeline"]
    fit, query = inputs["fit"], inputs["evaluate"]
    metadata = build["metadata"]
    threads = metadata["effective_threads"]
    probe, library = build["probe"], build["library_path"]
    revision, version = metadata["library_revision"], metadata["library_version"]
    wavelengths = np.asarray(fit["axis"])
    axis = (
        wavelengths
        if roles.method_class(method).input_requirements()["axis"] != "none"
        else None
    )
    x = matrix(fit)
    values, elapsed = probe_transform(
        probe,
        library,
        revision,
        version,
        method,
        node["params"],
        x,
        x,
        None,
        axis,
        False,
        env=build["env"],
        threads=threads,
        operator_trials=build.get("operator_trials", 0),
        operator_measurements=build.get("operator_measurements"),
    )
    start = len(x) + len(query["x"])
    output = spectra(
        [f"sample:{start + i}" for i in range(len(x))],
        wavelengths,
        np.asarray(values, dtype=np.float64),
        "Calibration input spectral axis",
    )
    output.update(
        axis_unit=fit["axis_unit"],
        partition="generated_calibration",
        origin_ids=fit["sample_ids"],
        origin_sample_indices=list(range(len(x))),
        y=fit["y"],
    )
    if direct_only:
        return output, elapsed
    pipeline = deepcopy(recipe)
    pipeline["pipeline"][1].update(operator=CPP_AUGMENTATION_OPERATOR, method=method)
    native_probe = {
        "probe": str(probe),
        "library": str(library),
        "revision": revision,
        "version": version,
        "threads": threads,
    }
    with native_clock() as clocked:
        sdk_output, route, _ = sdk_augmentation(
            scenario, inputs, pipeline, native_probe=native_probe
        )
    return output, elapsed, sdk_output, route, sum(clocked)


def native_transform(scope, inputs, recipe, build, *, direct_only=False):
    method, scenario = scope["method"], scope["scenario"]
    node, observer = recipe["pipeline"]
    fit, query = inputs["fit"], inputs["evaluate"]
    params = node["params"]
    output_kind = observer.get("params", {}).get("output", True)
    resampler = node["operator"] == RESAMPLER_OPERATOR
    splice = node["operator"] == "MethodsSdkSplice"
    role = (
        None
        if resampler or splice
        else getattr(roles, node["operator"].rsplit(".", 1)[-1])
    )
    with_target = role is not None and role.input_requirements()["y"] == "required"
    axis = np.asarray(fit["axis"]) if resampler or splice else None
    if splice and missing_splice_options(params):
        raise ValueError(f"{scenario}: the source recipe omitted splice options")
    if resampler:
        if missing_resampler_options(params):
            raise ValueError(f"{scenario}: the source recipe omitted resampler options")
        params = dict(params)
        params.update(declared_unit(params.pop("axis_unit"), RESAMPLER_UNIT))
    target = (
        np.asarray(fit["y"], dtype=np.float32).reshape(len(fit["x"]), -1)
        if with_target
        else None
    )
    metadata = build["metadata"]
    threads = metadata["effective_threads"]
    probe, library = build["probe"], build["library_path"]
    revision, version = metadata["library_revision"], metadata["library_version"]
    values, elapsed = probe_transform(
        probe,
        library,
        revision,
        version,
        method,
        params,
        matrix(fit),
        matrix(query),
        target,
        axis,
        resampler,
        env=build["env"],
        threads=threads,
        operator_trials=build.get("operator_trials", 0),
        operator_measurements=build.get("operator_measurements"),
        session=build.get("operator_session"),
    )
    values, output_axis = values if resampler else (values, query["axis"])
    values = np.asarray(values, dtype=np.float64)
    if output_kind in POSITIONAL_OUTPUT_UNITS:
        output = positional_output(output_kind, query["sample_ids"], values)
    else:
        output = spectra(
            query["sample_ids"], output_axis, values, "Portable C++ output axis"
        )
        output["axis_unit"] = query["axis_unit"]
    cli = output, elapsed
    if direct_only:
        return cli
    pipeline = deepcopy(recipe)
    pipeline["pipeline"][0]["operator"] = "qualification_cpp_transform"
    cpp = {
        "method": method,
        "library": str(library),
        "probe": str(probe),
        "revision": revision,
        "version": version,
        "threads": threads,
    }

    def factory(_, parameters):
        from benchmarks.cross_binding.sdk_operators import CppProbeSplice

        if resampler:
            return CppProbeResampler(**parameters, cpp=cpp)
        transformer = CppProbeTransformer(
            params=parameters, with_target=with_target, **cpp
        )
        return CppProbeSplice(transformer) if splice else transformer

    with native_clock() as clocked:
        sdk_output, route, _ = sdk_transform(
            scenario, inputs, pipeline, estimator_factory=factory
        )
    if sdk_output["sample_ids"] != query["sample_ids"]:
        raise ValueError(f"{method}/{scenario}: C++ SDK held-out rows did not match")
    return *cli, sdk_output, route, sum(clocked)


def native_runs(scope, inputs, recipe, profile, build):
    augmentation = recipe["pipeline"][-1]["operator"] == AUGMENTED_CALIBRATION
    measure_native = native_augmentation if augmentation else native_transform
    runtime_env = {
        name: build["env"][name]
        for name in (
            "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS",
            "CUDA_VISIBLE_DEVICES",
        )
        if name in build["env"]
    }
    with patch.dict(os.environ, runtime_env):
        output, elapsed, sdk_output, route, sdk_elapsed = measure_native(
            scope, inputs, recipe, build
        )
    metadata = build["metadata"]
    version = metadata["library_version"]
    run_kind = "native" if profile == "dev-release" else "variant"
    identity = {
        "role": run_kind,
        "implementation": "n4m C++",
        "language": "C++",
        "version": version,
        "build": profile,
        "runtime": metadata,
    }
    cli = {
        **identity,
        "id": f"cli-cpp-{profile}",
        "mode": "cli",
        "output": output,
        "elapsed_ms": elapsed,
        "timing_scope": "C++ calibration augmentation"
        if augmentation
        else "C++ estimator construction, fit and held-out transform",
    }

    execution = route["sdk_execution"]
    if execution["recipe_format"] != "json":
        raise ValueError("C++ SDK run did not attest a JSON recipe")
    sdk = {
        **identity,
        "id": f"sdk-cpp-{profile}",
        "mode": "sdk",
        "output": sdk_output,
        "elapsed_ms": sdk_elapsed,
        "timing_scope": f"{SDK_NODE_TIMING}, {CPP_IN_PROCESS}",
        "sdk_execution": execution,
    }
    if run_kind == "native" and reference_model.declaration(scope["method"]).get(
        "conditioning"
    ):
        params = recipe["pipeline"][0]["params"]
        query = inputs["evaluate"]
        cli["conditioning_inputs"] = {
            "params": params,
            "input_max_abs": float(np.max(np.abs(matrix(query)))),
        }
        sdk["conditioning_inputs"] = {"params": params}
        # The SDK runner checks that typed fixtures keep these values and dtype.
        if "x_dtype" in query:
            sdk["conditioning_inputs"] = cli["conditioning_inputs"]
    return cli, sdk


def match_mode(scope, mode, native, other, reviewed_warning):
    exact_route = other["role"] in {"binding", "variant"}
    tolerance = 1e-12 if exact_route else scope["tolerance"]
    left, right = (native, other) if other["role"] == "reference" else (other, native)
    comparator = compare_augmentation if "origin_ids" in native["output"] else compare
    edge = comparator(
        left["output"],
        right["output"],
        f"{left['id']} vs {right['id']}",
        tolerance or 0,
        record_failure=True,
    )
    if tolerance is None:
        edge.update(status="measured", atol=None)
    if other["implementation"] == ASTROPY_RAW_ABSORBANCE:
        edge.update(
            status="measured",
            atol=None,
            reason="Stock Astropy Dex uses unfloored transmittance.",
        )
    limit = SDK_LIMITS.get((scope["method"], scope["scenario"]))
    if (
        other["role"] == "reference"
        and reviewed_warning
        and limit
        and edge["status"] == "fail"
        and tolerance < edge["max_abs_error"] <= limit[-2]
    ):
        edge.update(status="warning", reason=limit[-1])
    return {"mode": mode, "left": left["id"], "right": right["id"], **edge}


def evaluate(scope, root, direct, builds, runtime, octave=None):
    if octave:
        declared = scope["routes"][0]
        if octave["fixture_sha256"] != declared["dataset"]["sha256"]:
            raise ValueError("The Octave receipt is from a different fixture")
        inputs = read_record(root, declared["dataset"])
        arms = {"methods": read_record(root, declared["recipe"])}
    else:
        inputs, arms = operands(scope, root)
    nodes = arms["methods"]["pipeline"]
    augmentation = nodes[-1]["operator"] == AUGMENTED_CALIBRATION
    if not augmentation and (
        len(nodes) != 2
        or (
            not nodes[0]["operator"].startswith("n4m.roles.")
            and nodes[0]["operator"] not in {RESAMPLER_OPERATOR, "MethodsSdkSplice"}
        )
        or nodes[1]["operator"] != CAPTURE
    ):
        raise NotImplementedError(
            "The fixture requires a different native operator adapter"
        )
    original = octave or measure(scope, root, runtime, direct)
    record_reference_weights(scope, inputs["evaluate"], arms.get("reference"), original)
    runs = {}
    edges = []
    gaps = []
    for mode, prefix in MODES.items():
        runs[mode] = []
        for row in original["runs"]:
            if row["mode"] != prefix:
                continue
            node = row["recipe"]["pipeline"][1 if augmentation else 0]
            run = {
                "id": row["id"],
                "role": row["role"],
                "mode": mode,
                "implementation": node["operator"],
                "language": row["recipe"]["language"],
                "elapsed_ms": row["runtime"]["elapsed_ms"],
                "timing_scope": row["runtime"]["timing_scope"],
                "output": row["outputs"][0],
            }
            if mode == "sdk":
                run["sdk_execution"] = row["runtime"]["sdk_execution"]
            if run["role"] == "reference" and node["operator"].startswith(
                ("n4m.", "pls4all.", "Methods")
            ):
                run["role"] = "binding"
            runs[mode].append(run)
    for profile, build in builds.items():
        try:
            cli, sdk = native_runs(scope, inputs, arms["methods"], profile, build)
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
    for mode, prefix in MODES.items():
        native = next((run for run in runs[mode] if run["role"] == "native"), None)
        if native is None:
            continue
        warning = any(
            edge["status"] == "warning" and edge["left"].startswith(prefix)
            for edge in original["comparisons"]
        )
        for other in runs[mode]:
            if other is not native:
                edges.append(match_mode(scope, mode, native, other, warning))
    return {"runs": runs, "comparisons": edges, "gaps": gaps}


def record_reference_weights(
    scope: dict, query: dict, recipe: dict | None, result: dict
) -> None:
    """Replay the matched pybaselines fit outside the measured transform time."""
    method = scope["method"].rsplit(".", 1)[-1]
    symbol = f"pybaselines.Baseline.{method}"
    if (
        recipe is None
        or method not in WHITTAKER_METHODS
        or recipe["pipeline"][0]["operator"] != symbol
        or not reference_model.declaration(scope["method"]).get("conditioning")
    ):
        return
    corrected, weights = pybaselines_transform(
        method, matrix(query), recipe["pipeline"][0]["params"], final_weights=True
    )
    assert weights is not None
    final_weights = weights.tolist()
    for row in result["runs"]:
        if (
            row["role"] != "reference"
            or row["recipe"]["pipeline"][0] != recipe["pipeline"][0]
            or (row["mode"] == "in-n4a" and "x_dtype" not in query)
        ):
            continue
        output = row["outputs"][0]
        if output["sample_ids"] == query["sample_ids"] and np.array_equal(
            output["values"], corrected.astype(output["dtype"], copy=False)
        ):
            output["final_weights"] = final_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "out", "build", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--profile", choices=PROFILES, action="append")
    parser.add_argument("--device", help="GPU index, name or UUID for the CUDA build")
    parser.add_argument("--method", action="append")
    parser.add_argument(
        "--octave-runs",
        type=Path,
        help="Current matched author-toolbox CLI and JSON pipeline runs",
    )
    args = parser.parse_args()
    profiles = tuple(dict.fromkeys(("dev-release", *(args.profile or ()))))
    builds = {
        name: identify_build(
            args.build, PROFILES[name], name, args.revision, device=args.device
        )
        for name in profiles
    }
    scopes = [
        scope
        for scope in json.loads((args.fixtures / "manifest.json").read_bytes())[
            "scenarios"
        ]
        if scope["operation"] == "spectra"
        and (not args.method or scope["method"] in args.method)
    ]
    args.out.mkdir(parents=True)
    direct = args.out / "cli-bindings-and-references.json"
    command = [
        sys.executable,
        "-m",
        "benchmarks.cross_binding.run_reference_transform_fixtures",
        "--fixtures",
        str(args.fixtures),
        "--out",
        str(direct),
        "--core-sdk",
        str(args.core_sdk),
        "--direct-worker",
    ]
    for method in args.method or ():
        command.extend(("--method", method))
    subprocess.run(command, check=True)
    host = execution_host()
    native, sdk = runtime_versions(builds["dev-release"]["library_path"])
    octave = dict(octave_spectral_runs(args.octave_runs)) if args.octave_runs else {}
    rows = []
    for scope, standalone in zip(scopes, json.loads(direct.read_bytes()), strict=True):
        method, scenario = scope["method"], scope["scenario"]
        fixture = scope["routes"][0]["dataset"]["sha256"]
        try:
            row = evaluate(
                scope,
                args.fixtures,
                standalone,
                builds,
                {**native, **sdk, "timing_host": host},
                octave.get((method, scenario)),
            )
        except (
            ArithmeticError,
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            row = {"runs": {}, "comparisons": [], "gaps": [{"reason": str(error)}]}
        write_json(
            args.out / f"{len(rows):04}.json",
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
        rows.append(row)
    write_json(
        args.out / "summary.json",
        {
            "scopes": len(rows),
            "profiles": profiles,
            "comparisons": dict(
                Counter(edge["status"] for row in rows for edge in row["comparisons"])
            ),
            "uncovered_scopes": sum(not row["comparisons"] for row in rows),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
