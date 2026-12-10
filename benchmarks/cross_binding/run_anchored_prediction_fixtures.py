# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure prediction routes against portable C++ in each execution mode."""

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from benchmarks.cross_binding.cpp_pipeline_prediction import (
    CppAffineStackCompression,
    CppProbeRegressor,
)
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_PREDICTION_OPERATOR,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.report_anchored_campaign import R_REFERENCE_REQUIRED
from benchmarks.cross_binding.rerun_prediction_fixtures import (
    load_fixture,
    prediction_index,
)
from benchmarks.cross_binding.run_anchored_spectral_fixtures import PROFILES
from benchmarks.cross_binding.run_prediction_qualification import (
    materialize_prediction_dataset,
    prediction_fit_arrays,
    prediction_fit_fingerprints,
    sdk_predictions,
)
from benchmarks.cross_binding.run_reference_aom_fixtures import (
    estimator as aom_estimator,
)
from benchmarks.cross_binding.run_reference_regression_cli import direct_reference
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

DIRECT_WORKER = "benchmarks.cross_binding.run_reference_regression_cli"
AFFINE_COMPRESSION = "aom_pop.linear_stack_compress"


def direct_python(learner, arrays, root, profile, *, aom=False):
    write_json(root / "learner.json", learner)
    np.savez(root / "operands.npz", **arrays)
    command = [
        sys.executable,
        "-m",
        __spec__.name if aom else DIRECT_WORKER,
        "--aom-cli-worker" if aom else "--reference-worker",
        str(root / "learner.json"),
        str(root / "operands.npz"),
        str(root / "prediction.json"),
    ]
    process = subprocess.run(
        command,
        check=False,
        env=profile["env"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if process.returncode:
        failures = process.stderr.strip().splitlines()
        raise ValueError(
            failures[-1]
            if failures
            else f"The CLI reference exited with {process.returncode}"
        )
    result = json.loads((root / "prediction.json").read_bytes())
    return result["values"], result["elapsed_ms"]


def _output(values, ids):
    return {
        "values": np.asarray(values).reshape(len(ids), -1).tolist(),
        "sample_ids": ids,
    }


def _observation(mode, role, implementation, language, output, elapsed, **receipt):
    suffix = receipt.get("build", role)
    return {
        "id": f"{mode}-{suffix}",
        "mode": mode,
        "role": role,
        "implementation": implementation,
        "language": language,
        "output": output,
        "elapsed_ms": elapsed,
        "timing_scope": (
            "CLI estimator construction, calibration fit and held-out prediction"
            if mode == "cli"
            else "Public nirs4all JSON recipe including CV, refit and prediction"
        ),
        **receipt,
    }


def native_values(method, arrays, build, params, threads, read_fit, native_estimator):
    if method == AFFINE_COMPRESSION:
        started = perf_counter()
        fitted = native_estimator(None).fit(arrays["x_train"], arrays["y_train"])
        values = fitted.predict(arrays["x_eval"])
        return values, (perf_counter() - started) * 1000
    metadata = build["metadata"]
    return probe_transform(
        build["probe"],
        build["library_path"],
        metadata["library_revision"],
        metadata["library_version"],
        method,
        params,
        arrays["x_train"],
        arrays["x_eval"],
        arrays["y_train"],
        None,
        False,
        target_domain=arrays.get("x_target"),
        sample_weights=arrays.get("sample_weight"),
        env=build["env"],
        threads=threads,
        role="predict",
        **read_fit,
    )


def native_prediction(method, fixture, inputs, recipe, arrays, ids, profile, build):
    params = dict(recipe["pipeline"][-1]["params"])
    metadata = build["metadata"]
    threads = metadata["effective_threads"]
    revision, version = metadata["library_revision"], metadata["library_version"]
    probe, library = build["probe"], build["library_path"]
    read_fit = {
        option: np.asarray(params.pop(key))
        for key, option in (
            ("blocks", "block_sizes"),
            ("feature_groups", "feature_groups"),
        )
        if key in params
    }
    if method == AFFINE_COMPRESSION:
        runner = {
            "executable": str(build["role_runner"]),
            "library": str(library),
            "revision": revision,
            "version": version,
        }
        native_estimator = lambda _: CppAffineStackCompression(params, runner)
    else:
        native_estimator = lambda _: CppProbeRegressor(
            method, params, str(probe), str(library), revision, version, threads
        )
    values, elapsed = native_values(
        method, arrays, build, params, threads, read_fit, native_estimator
    )
    role = "native" if profile == "dev-release" else "variant"
    cli = _observation(
        "cli",
        role,
        "n4m C++",
        "C++",
        _output(values, ids),
        elapsed,
        build=profile,
        version=version,
    )
    pipeline = deepcopy(recipe)
    pipeline["pipeline"][-1]["operator"] = CPP_PREDICTION_OPERATOR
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
        result = sdk_predictions(
            fixture["id"],
            inputs,
            pipeline,
            model_factory=native_estimator,
            record_refit_inputs=True,
            require_recipe_file=True,
        )
    sdk = _observe_sdk(
        role, "n4m C++", "C++", ids, arrays, result, build=profile, version=version
    )
    return cli, sdk


def _observe_sdk(role, label, language, ids, arrays, result, **receipt):
    (output,) = result["outputs"]
    effective_inputs = {key: arrays[key] for key in ("x_train", "y_train", "x_eval")}
    if output["sample_ids"] != ids or result[
        "effective_input_sha256"
    ] != prediction_fit_fingerprints(effective_inputs):
        raise ValueError(
            f"{label} SDK changed the materialized calibration or evaluation data"
        )
    if "sample_weight" in arrays and not np.array_equal(
        result.get("effective_refit_sample_weight"), arrays["sample_weight"]
    ):
        raise ValueError(f"{label} SDK changed the calibration weights")
    return _observation(
        "sdk",
        role,
        label,
        language,
        _output(output["values"], ids),
        result["elapsed_ms"],
        sdk_execution=result["sdk_execution"],
        **receipt,
    )


def evaluate(method, fixture, inputs, recipes, builds):
    recipes = {
        role: {
            **recipe,
            "engine": recipe["engine"] if recipe.get("fit_influence") else "dag-ml",
        }
        for role, recipe in recipes.items()
    }
    binding = recipes["binding"]
    aom = (
        method.startswith("aom_pop.") or method == "models.neural.multibranch_regressor"
    )
    if method != AFFINE_COMPRESSION and not binding["pipeline"][-1][
        "operator"
    ].startswith("n4m.roles."):
        raise NotImplementedError(
            "The fixture needs an operation-specific prediction adapter"
        )
    data, _ = materialize_prediction_dataset(fixture["id"], inputs, binding)
    ids = inputs["evaluate"]["sample_ids"]
    arrays = prediction_fit_arrays(data)
    if binding.get("target_domain"):
        arrays["x_target"] = np.asarray(inputs["target_domain"]["x"], dtype=np.float64)
    if binding.get("fit_influence"):
        groups = inputs["fit"]["physical_sample_ids"]
        occurrences = Counter(groups)
        arrays["sample_weight"] = np.asarray(
            [1.0 / occurrences[group] for group in groups]
        )
    runs = {"cli": [], "sdk": []}
    gaps = []
    for role, recipe in recipes.items():
        learner = recipe["pipeline"][-1]
        label = learner["operator"]
        if role == "reference" and label.startswith(
            ("r_reference.", "kernlab_pls_reference.")
        ):
            gaps.append({"reason": R_REFERENCE_REQUIRED})
            continue
        kind = (
            "binding"
            if role == "binding" or label.startswith(("n4m.", "pls4all."))
            else "reference"
        )
        with TemporaryDirectory(prefix="n4m-anchored-predict-") as temp:
            values, elapsed = direct_python(
                learner,
                arrays,
                Path(temp),
                builds["dev-release"],
                aom=aom,
            )
        runs["cli"].append(
            _observation(
                "cli",
                kind,
                label,
                recipe["language"],
                _output(values, ids),
                elapsed,
                id=f"cli-{role}",
            )
        )
        model_options = {"model_factory": aom_estimator} if aom else {}
        result = sdk_predictions(
            fixture["id"],
            inputs,
            recipe,
            record_refit_inputs=True,
            require_recipe_file=True,
            **model_options,
        )
        runs["sdk"].append(
            _observe_sdk(
                kind, label, recipe["language"], ids, arrays, result, id=f"sdk-{role}"
            )
        )
    for profile, build in builds.items():
        try:
            cli, sdk = native_prediction(
                method, fixture, inputs, binding, arrays, ids, profile, build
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
    comparisons = []
    for mode, observations in runs.items():
        native = next((run for run in observations if run["role"] == "native"), None)
        if native is None:
            continue
        for other in observations:
            if other is native:
                continue
            independent = other["role"] == "reference"
            left, right = (native, other) if independent else (other, native)
            tolerance = fixture["tolerance"] if independent else 1e-10
            diff = reference_parity(
                np.asarray(left["output"]["values"]),
                np.asarray(right["output"]["values"]),
                tolerance,
            )
            comparisons.append(
                {
                    "mode": mode,
                    "left": left["id"],
                    "right": right["id"],
                    "delta": diff.rmse_rel,
                    "metric": "Relative RMSE",
                    "atol": tolerance,
                    "status": "pass" if diff.ok else "fail",
                }
            )
    return {"runs": runs, "comparisons": comparisons, "gaps": gaps}


def main():
    if sys.argv[1:2] == ["--aom-cli-worker"]:
        return direct_reference(sys.argv[2:], model_factory=aom_estimator)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "out", "build"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--profile", choices=PROFILES, action="append")
    parser.add_argument("--device", help="GPU index or UUID for the CUDA build")
    parser.add_argument("--method", action="append")
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--role-runner-root", type=Path)
    args = parser.parse_args()
    profiles = tuple(dict.fromkeys(("dev-release", *(args.profile or ()))))
    builds = {
        name: identify_build(
            args.build, PROFILES[name], name, args.revision, device=args.device
        )
        for name in profiles
    }
    for name, build in builds.items():
        parent = (
            args.role_runner_root / name
            if args.role_runner_root
            else build["probe"].parent
        )
        build["role_runner"] = parent / "n4m_standalone_role_runner"
    index = prediction_index(args.fixtures)
    args.out.mkdir(parents=True)
    host = execution_host()
    outcomes = []
    for method, doc in index.items():
        if args.method and method not in args.method:
            continue
        for fixture in doc["cases"]:
            if args.scenario and fixture["id"] not in args.scenario:
                continue
            try:
                inputs, recipes = load_fixture(args.fixtures, fixture)
                row = evaluate(method, fixture, inputs, recipes, builds)
            except (
                ArithmeticError,
                AttributeError,
                KeyError,
                OSError,
                RuntimeError,
                subprocess.SubprocessError,
                TypeError,
                ValueError,
            ) as error:
                row = {"runs": {}, "comparisons": [], "gaps": [{"reason": str(error)}]}
            write_json(
                args.out / f"{len(outcomes):04}.json",
                {
                    "method": method,
                    "scenario": fixture["id"],
                    "fixture_sha256": fixture["dataset_sha256"],
                    "revision": args.revision,
                    "host": host,
                    **row,
                },
            )
            print(
                method,
                fixture["id"],
                dict(Counter(edge["status"] for edge in row["comparisons"])),
                row["gaps"],
                flush=True,
            )
            outcomes.append(row)
    write_json(
        args.out / "summary.json",
        {
            "scopes": len(outcomes),
            "profiles": profiles,
            "comparisons": dict(
                Counter(
                    edge["status"] for row in outcomes for edge in row["comparisons"]
                )
            ),
            "uncovered_scopes": sum(not row["comparisons"] for row in outcomes),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
