# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Re-time same-SDK Python comparisons on the sealed campaign fixtures."""

import argparse
import gzip
import json
from copy import deepcopy
from pathlib import Path
from statistics import median

from benchmarks.cross_binding.pair_reference_sdk_timings import (
    SDK_ENTRY_POINTS,
    json_bytes,
    sha256,
    substitutions,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record


def fixtures(manifests):
    for manifest in manifests:
        for case in json.loads(manifest.read_bytes())["scenarios"]:
            routes = {route["route"]: route for route in case["routes"]}
            if {"methods", "reference"} <= routes.keys():
                digest = routes["methods"]["dataset"]["sha256"]
                if routes["reference"]["dataset"]["sha256"] == digest:
                    yield (
                        (case["method"], case["scenario"], digest),
                        (manifest.parent, case),
                    )


def replay(scenario, method, operation, inputs, recipe):
    """Dispatch to the original public SDK fixture driver."""
    if operation in (None, "prediction"):
        from benchmarks.cross_binding.run_prediction_qualification import (
            sdk_predictions,
        )

        if not recipe.get("fit_influence"):
            recipe["engine"] = "dag-ml"
        result = sdk_predictions(
            scenario,
            inputs,
            recipe,
            record_refit_inputs=True,
            require_recipe_file=True,
        )
        field = result["outputs"][0]
        payload = {key: field[key] for key in ("sample_ids", "values")}
        return payload, result, result["elapsed_ms"]
    if operation == "diagnostics":
        from benchmarks.cross_binding.run_diagnostic_qualification import sdk_run

        return sdk_run(inputs, recipe)
    if method.startswith("filters."):
        from benchmarks.cross_binding.run_filter_qualification import sdk_filter

        return sdk_filter(scenario, inputs, recipe)
    if operation == "classification":
        from benchmarks.cross_binding.run_classification_qualification import (
            sdk_classify,
        )

        return sdk_classify(scenario, inputs, recipe)
    if operation == "folds":
        from benchmarks.cross_binding.run_splitter_qualification import sdk_split

        return sdk_split(scenario, inputs, recipe)
    if operation == "multiblock":
        from benchmarks.cross_binding.run_multiblock_observation_sdk import sdk_observe

        return sdk_observe(scenario, inputs, recipe)[:3]
    if method.startswith("augmentation.mixup."):
        from benchmarks.cross_binding.run_mixup_qualification import sdk_mixture

        return sdk_mixture(scenario, inputs, recipe)
    if method.startswith("augmentation."):
        from benchmarks.cross_binding.run_augmentation_qualification import (
            sdk_augmentation,
        )

        return sdk_augmentation(scenario, inputs, recipe)
    if method.startswith("selection.") and "operand" in recipe["pipeline"][0]:
        from benchmarks.cross_binding.run_selector_qualification import sdk_select

        return sdk_select(scenario, inputs, recipe)

    from benchmarks.cross_binding.run_transform_qualification import sdk_transform

    return sdk_transform(scenario, inputs, recipe)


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
        raise ValueError("Both method recipes must run in Python")
    timings = {arm: [] for arm in recipes}
    executions, effective_inputs = {}, {}
    for trial in range(repetitions + 1):
        order = ("binding", "reference") if trial % 2 else ("reference", "binding")
        for arm in order:
            output, result, elapsed = replay(
                scenario,
                method,
                manifest.get("operation"),
                inputs,
                deepcopy(recipes[arm]),
            )
            execution = result["sdk_execution"]
            payload = execution["recipe"]
            if (
                execution["entry_point"] != SDK_ENTRY_POINTS["python"]
                or execution["recipe_format"] != "json"
                or execution["recipe_sha256"] != sha256(payload.encode())
                or sha256(json.dumps(output, sort_keys=True).encode())
                != runs[pair[arm]]["output_sha256"]
            ):
                raise ValueError(
                    f"{arm}: the SDK replay differs from the observed output"
                )
            if executions.setdefault(arm, payload) != payload:
                raise ValueError(f"{arm}: the executed pipeline changed between trials")
            signature = result.get("effective_input_sha256")
            if effective_inputs.setdefault(arm, signature) != signature:
                raise ValueError(
                    f"{arm}: the estimator received different inputs between trials"
                )
            if trial:
                timings[arm].append(elapsed)
    if effective_inputs["binding"] != effective_inputs["reference"]:
        raise ValueError("The pair used different effective estimator inputs")
    digests = {
        f"{arm}_recipe": sha256(source.encode()) for arm, source in executions.items()
    }
    if (
        not all(pair[key] == value for key, value in digests.items())
        and substitutions(
            json.loads(executions["binding"]),
            json.loads(executions["reference"]),
            method,
        )
        != 1
    ):
        raise ValueError("The executed SDK recipes differ outside the tested operator")
    return {
        **pair,
        **digests,
        "sdk": "Python",
        "samples": repetitions,
        "timing_scope": "Public nirs4all JSON recipe with paired warm runs",
        "entry_point": SDK_ENTRY_POINTS["python"],
        **{f"{arm}_ms": median(times) for arm, times in timings.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "previous", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 3:
        parser.error("Use at least three measured pairs after warming both operators")
    raw = args.campaign.read_bytes()
    bundle = json.loads(gzip.decompress(args.previous.read_bytes()))
    if bundle["campaign_sha256"] != sha256(raw):
        raise ValueError("The previous timing pairs name another campaign")
    scopes = {
        (case["method"], case["scenario"], case["fixture_sha256"]): {
            run["id"]: run for run in case["runs"]
        }
        for case in json.loads(gzip.decompress(raw))["scopes"]
    }
    inputs = dict(fixtures(args.manifest))
    for case in bundle["cases"]:
        key = case["method"], case["fixture"], case["fixture_sha256"]
        if args.method and key[0] not in args.method:
            continue
        runs = scopes[key]
        for index, pair in enumerate(case["pairs"]):
            if runs[pair["reference"]]["language"].casefold() != "python":
                continue
            try:
                case["pairs"][index] = measure(
                    key, inputs[key], pair, runs, args.repetitions
                )
            except (
                ArithmeticError,
                ImportError,
                KeyError,
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as error:
                print(f"{key[0]}/{key[1]}: {error}", flush=True)
    args.out.write_bytes(gzip.compress(json_bytes(bundle) + b"\n", mtime=0))


if __name__ == "__main__":
    main()
