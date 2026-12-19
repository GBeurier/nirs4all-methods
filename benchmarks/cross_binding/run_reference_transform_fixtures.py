# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure fresh CLI and SDK transformations on the same sealed fixture inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from nirs4all.operators.base.spectra_mixin import SpectraTransformerMixin

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_typed_evidence import compare
from benchmarks.cross_binding.pipeline_qualification import collect, write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.reference_identity_worker import (
    ASTROPY_FLOORED_ABSORBANCE,
    ASTROPY_RAW_ABSORBANCE,
)
from benchmarks.cross_binding.run_augmentation_qualification import (
    CAPTURE as AUGMENTED_CALIBRATION,
)
from benchmarks.cross_binding.run_augmentation_qualification import (
    compare_augmentation,
    direct_augmentation,
    sdk_augmentation,
)
from benchmarks.cross_binding.run_transform_qualification import (
    CAPTURE,
    SDK_RESAMPLER_REFERENCE,
    UNIT,
    Float64Transformer,
    MethodsResampler,
    runtime_versions,
    sdk_transform,
    spectra,
    transform_estimator,
    verify_declared_unit,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    POSITIONAL_OUTPUT_UNITS,
    positional_output,
)
from benchmarks.cross_binding.validation_limits import SDK_LIMITS


def matrix(block: dict) -> np.ndarray:
    return np.asarray(block["x"], dtype=block.get("x_dtype")).astype(
        np.float64, copy=False
    )


def direct_transform(inputs: dict, recipe: dict, *, clock_function=None) -> tuple[dict, float]:
    """Fit and transform directly with the declared implementation in the Python CLI."""
    transform, observer = recipe["pipeline"]
    fit, query = inputs["fit"], inputs["evaluate"]
    x_train, x_eval = matrix(fit), matrix(query)
    target = np.asarray(fit.get("y", np.arange(len(x_train))), dtype=np.float32)
    output_kind = observer.get("params", {}).get("output", True)
    started = perf_counter()
    estimator = transform_estimator(transform["operator"], transform["params"])
    if clock_function is not None:
        estimator.func = clock_function(estimator.func)
    resampling = isinstance(estimator, MethodsResampler) or transform["operator"] == SDK_RESAMPLER_REFERENCE
    if resampling and (
        fit["axis_unit"] != UNIT or query["axis_unit"] != UNIT
        or not np.array_equal(fit["axis"], query["axis"])
    ):
        raise ValueError(f"This direct resampling profile requires one shared {UNIT} axis")
    if isinstance(estimator, MethodsResampler):
        estimator.fit(x_train, target, axis=np.asarray(fit["axis"]))
        verify_declared_unit(estimator, transform["params"].get("axis_unit"))
        values = estimator.transform(x_eval)
    elif transform["operator"] == SDK_RESAMPLER_REFERENCE:
        estimator.fit(x_train, target, wavelengths=np.asarray(fit["axis"]))
        values = estimator.transform(x_eval)
    elif isinstance(estimator, SpectraTransformerMixin):
        if fit["axis_unit"] != query["axis_unit"] or fit["axis"] != query["axis"]:
            raise ValueError("This direct transform requires one shared spectral axis")
        estimator.fit(x_train, target, wavelengths=np.asarray(fit["axis"]))
        values = estimator.transform(x_eval, wavelengths=np.asarray(query["axis"]))
    else:
        estimator = Float64Transformer(
            estimator, orient_components=output_kind == "component_scores"
        )
        values = estimator.fit(x_train, target).transform(x_eval)
    elapsed_ms = (perf_counter() - started) * 1000
    values = np.asarray(values, dtype=np.float64)
    if output_kind in POSITIONAL_OUTPUT_UNITS:
        return positional_output(output_kind, query["sample_ids"], values), elapsed_ms
    axis = transform["params"].get("target_wavelengths", query["axis"])
    if isinstance(estimator, MethodsResampler) and not np.array_equal(
        np.asarray(estimator.fit_result_["axis"]).ravel(), axis
    ):
        raise ValueError("The Methods resampler published a different grid from the request")
    result = spectra(
        query["sample_ids"], axis, values, "Declared fixture and transform output axis"
    )
    result["axis_unit"] = query["axis_unit"]
    return result, elapsed_ms


def operands(
    scope: dict, root: Path, *, beads_library: bool = False
) -> tuple[dict, dict]:
    """Resolve the shared data and recipes for this simple Python transform profile."""
    declared = {
        route["route"]: route
        for route in scope["routes"]
        if route["route"] in {"methods", "reference"}
    }
    if not scope["shared_primary_fixture"]:
        raise ValueError(
            "The method and reference require the same materialized dataset"
        )
    if beads_library:
        [reference] = [
            route
            for route in scope["routes"]
            if route["route"] == "pybaselines SDK archive"
        ]
        if reference["dataset"]["sha256"] != declared["methods"]["dataset"]["sha256"]:
            raise ValueError(
                "The pybaselines BEADS variant declares a different fixture"
            )
        declared["reference"] = reference
    inputs = read_record(root, declared["methods"]["dataset"])
    arms = {
        role: read_record(root, route["recipe"]) for role, route in declared.items()
    }
    for recipe in arms.values():
        pipeline = recipe["pipeline"]
        if (
            recipe["language"].lower() != "python"
            or len(pipeline) != 2
            or pipeline[-1]["operator"] != CAPTURE
            or pipeline[0].get("controller")
            or pipeline[0]["operator"].startswith("BEADS toolbox.")
        ):
            if (
                len(pipeline) == 3
                and pipeline[-1]["operator"] == AUGMENTED_CALIBRATION
                and pipeline[0]["operator"] == "sample_augmentation"
            ):
                continue
            raise NotImplementedError(
                "This fixture needs its operation-specific or reference-language SDK"
            )
    reference = arms["reference"]["pipeline"][0]
    if (
        scope["method"] == "preprocessing.signal_conversion.to_absorbance"
        and reference["operator"] == ASTROPY_RAW_ABSORBANCE
    ):
        arms["external-stock"] = deepcopy(arms["reference"])
        reference["operator"] = ASTROPY_FLOORED_ABSORBANCE
    return inputs, arms


def measure(
    scope: dict, root: Path, runtime: dict, direct: dict, *, beads_library: bool = False
) -> dict:
    """Execute the SDK recipes against observations from the standalone command."""
    scenario = scope["scenario"]
    inputs, arms = operands(scope, root, beads_library=beads_library)
    augmentation = arms["methods"]["pipeline"][-1]["operator"] == AUGMENTED_CALIBRATION
    if "error" in direct:
        raise ValueError(direct["error"])
    fingerprints = {
        role: hashlib.sha256(
            np.ascontiguousarray(matrix(inputs[role]), dtype="<f8").tobytes()
        ).hexdigest()
        for role in ("fit", "evaluate")
    }
    runs = []
    outputs = {}
    for mode in ("out-n4a", "in-n4a"):
        for arm, recipe in arms.items():
            identifier = f"{mode}-{arm}"
            if mode == "in-n4a":
                run_sdk = sdk_augmentation if augmentation else sdk_transform
                output, route, elapsed = run_sdk(scenario, inputs, recipe)
                timing_scope = "One public SDK run of the JSON pipeline"
                if route.get("sdk_execution", {}).get("recipe_format") != "json":
                    raise ValueError("The SDK did not attest a JSON pipeline")
            else:
                output, elapsed = direct[arm]
                timing_scope = (
                    "Python command-line construction and calibration augmentation"
                    if augmentation
                    else "Python command-line estimator construction, calibration fit and held-out transform"
                )
                route = {
                    "entry_point": "benchmarks.cross_binding.run_reference_transform_fixtures"
                }
            package_versions = (
                {"astropy": version("astropy")}
                if recipe["pipeline"][0]["operator"].startswith("astropy.")
                else {}
            )
            if recipe["pipeline"][0]["operator"].startswith("pybaselines."):
                package_versions.update(
                    {name: version(name) for name in ("pybaselines", "scipy")}
                )
            role = {
                "methods": "binding",
                "reference": "reference",
                "external-stock": "third_party",
            }[arm]
            runs.append(
                {
                    "id": identifier,
                    "mode": mode,
                    "role": role,
                    "recipe": recipe,
                    "outputs": [output],
                    "runtime": {
                        **runtime,
                        **package_versions,
                        "elapsed_ms": elapsed,
                        "timing_scope": timing_scope,
                        "effective_input_raw_f64le_sha256": fingerprints,
                        **route,
                    },
                }
            )
            outputs[identifier] = output
    comparisons = []
    for left, right in (
        ("out-n4a-methods", "out-n4a-reference"),
        ("in-n4a-methods", "in-n4a-reference"),
        ("out-n4a-methods", "in-n4a-methods"),
        ("out-n4a-reference", "in-n4a-reference"),
    ):
        exploratory = (
            scope["tolerance"] is None
            and left.rsplit("-", 1)[-1] != right.rsplit("-", 1)[-1]
        )
        comparison = compare_augmentation if augmentation else compare
        check = comparison(
            outputs[left],
            outputs[right],
            f"{left} vs {right}",
            scope["tolerance"] or 0.0,
            record_failure=True,
        )
        if exploratory or (
            beads_library and left.rsplit("-", 1)[-1] != right.rsplit("-", 1)[-1]
        ):
            check.update(status="measured", atol=None)
        comparisons.append({"left": left, "right": right, **check})
    limit = SDK_LIMITS.get((scope["method"], scenario))
    if limit:
        digest, operator, versions, params, ref_params, atol, bound, note = limit
        ref_step = arms["reference"]["pipeline"][0]
        reference_run = next(row for row in runs if row["id"] == "in-n4a-reference")
        if (
            all(
                r["dataset"]["sha256"] == digest
                for r in scope["routes"]
                if r["route"] in {"methods", "reference"}
            )
            and ref_step == {**ref_step, "operator": operator, "params": ref_params}
            and arms["methods"]["pipeline"][0]["params"] == params
            and scope["tolerance"] == atol
            and any(
                all(reference_run["runtime"].get(k) == v for k, v in pin.items())
                for pin in versions
            )
        ):
            for edge in comparisons:
                if (
                    edge["status"] == "fail"
                    and edge["left"].endswith("-methods")
                    and edge["right"].endswith("-reference")
                    and atol < edge["max_abs_error"] <= bound
                ):
                    edge.update(status="warning", reason=note)
    if "external-stock" in arms:
        left, right = "out-n4a-external-stock", "in-n4a-external-stock"
        agreement = compare(
            outputs[left],
            outputs[right],
            "Stock Astropy across modes",
            scope["tolerance"],
            record_failure=True,
        )
        comparisons.append({"left": left, "right": right, **agreement})
        for mode in ("out-n4a", "in-n4a"):
            left, right = f"{mode}-external-stock", f"{mode}-reference"
            difference = compare(
                outputs[left],
                outputs[right],
                "Stock and floored Astropy",
                0.0,
                record_failure=True,
            )
            comparisons.append(
                {
                    "left": left,
                    "right": right,
                    **difference,
                    "status": "measured",
                    "atol": None,
                }
            )
    return {"id": scenario, "inputs": inputs, "runs": runs, "comparisons": comparisons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "out", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--augmentation-only", action="store_true")
    parser.add_argument("--beads-library", action="store_true")
    parser.add_argument("--direct-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    source = json.loads((args.fixtures / "manifest.json").read_bytes())
    scopes = [
        scope
        for scope in source["scenarios"]
        if scope["operation"] == "spectra"
        and (
            not args.beads_library or scope["method"] == "preprocessing.baselines.beads"
        )
        and (not args.augmentation_only or scope["method"].startswith("augmentation."))
        and (not args.method or scope["method"] in args.method)
    ]
    if args.direct_worker:
        results = []
        for scope in scopes:
            try:
                inputs, arms = operands(
                    scope, args.fixtures, beads_library=args.beads_library
                )
                if arms["methods"]["pipeline"][-1]["operator"] == AUGMENTED_CALIBRATION:
                    results.append(
                        {
                            role: direct_augmentation(scope["scenario"], inputs, recipe)
                            for role, recipe in arms.items()
                        }
                    )
                else:
                    results.append(
                        {
                            role: direct_transform(inputs, recipe)
                            for role, recipe in arms.items()
                        }
                    )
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
                results.append({"error": f"{type(error).__name__}: {error}"})
        write_json(args.out, results)
        return 0
    args.out.mkdir(parents=True)
    direct_path = args.out / "cli-observations.json"
    command = [
        sys.executable,
        "-m",
        "benchmarks.cross_binding.run_reference_transform_fixtures",
        "--fixtures",
        str(args.fixtures),
        "--out",
        str(direct_path),
        "--core-sdk",
        str(args.core_sdk),
        "--direct-worker",
    ]
    for method in args.method or ():
        command.extend(("--method", method))
    if args.augmentation_only:
        command.append("--augmentation-only")
    if args.beads_library:
        command.append("--beads-library")
    subprocess.run(command, check=True)
    direct_results = json.loads(direct_path.read_bytes())
    native, sdk = runtime_versions(Path(os.environ["N4M_LIB_PATH"]))
    runtime = {**native, **sdk, "timing_host": execution_host()}
    groups = defaultdict(list)
    observations = []
    for scope, direct in zip(scopes, direct_results, strict=True):
        method, scenario = scope["method"], scope["scenario"]
        outcome = {
            "method": method,
            "scenario": scenario,
            "fixture_sha256": scope["routes"][0]["dataset"]["sha256"],
        }
        try:
            case = measure(
                scope, args.fixtures, runtime, direct, beads_library=args.beads_library
            )
            groups[method].append(case)
            outcomes = case["comparisons"]
            statuses = {row["status"] for row in outcomes}
            status = next(
                (name for name in ("fail", "warning", "measured") if name in statuses),
                "pass",
            )
            outcome.update(
                status=status,
                comparisons=outcomes,
                elapsed_ms={r["id"]: r["runtime"]["elapsed_ms"] for r in case["runs"]},
            )
        except NotImplementedError as error:
            outcome.update(status="pending", reason=str(error))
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
            outcome.update(status="error", reason=f"{type(error).__name__}: {error}")
        observations.append(outcome)
        print(
            method, scenario, outcome["status"], outcome.get("reason", ""), flush=True
        )
    failures = []
    for method, cases in groups.items():
        try:
            node = "augmenter" if method.startswith("augmentation.") else "transform"
            collect(
                {"method_id": method, "cases": cases},
                node,
                args.out / method,
                args.core_sdk,
                args.node,
            )
        except (OSError, RuntimeError, ValueError) as error:
            failures.append({"method": method, "reason": str(error)})
    counts = dict(Counter(record["status"] for record in observations))
    write_json(
        args.out / "summary.json",
        {"counts": counts, "observations": observations, "archive_errors": failures},
    )
    return int(bool(failures) or bool(set(counts) - {"pass", "measured", "warning"}))


if __name__ == "__main__":
    raise SystemExit(main())
