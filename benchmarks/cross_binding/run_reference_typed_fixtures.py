# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure typed retention, diagnostics, and partition fixtures through CLI and SDK."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks.cross_binding import r_typed_reference
from benchmarks.cross_binding import run_classification_qualification as classification
from benchmarks.cross_binding import run_diagnostic_qualification as diagnostic
from benchmarks.cross_binding import run_filter_qualification as retention
from benchmarks.cross_binding import run_selector_qualification as selection
from benchmarks.cross_binding import run_splitter_qualification as splitter
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import (
    classification_check,
    compare_diagnostic_outputs,
    compare_fold_outputs,
    compare_retention,
    compare_selection,
    diagnostic_fields,
    write_json,
)
from benchmarks.cross_binding.qualification_fixture_inventory import (
    matched_model_recipe,
    read_record,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

OPERATIONS = {
    "diagnostics": lambda case, inputs, recipe: diagnostic.sdk_run(inputs, recipe),
    "retention": retention.sdk_filter,
    "folds": splitter.sdk_split,
    "classification": classification.sdk_classify,
    "selection": selection.sdk_select,
}
EDGES = (
    ("cli-methods", "cli-reference"),
    ("sdk-methods", "sdk-reference"),
    ("cli-methods", "sdk-methods"),
    ("cli-reference", "sdk-reference"),
)


def direct_retention(inputs: dict, recipe: dict, *, native_runner=None) -> dict:
    fit = inputs["fit"]
    x, y = (np.asarray(fit[key], dtype=np.float32) for key in ("x", "y"))
    step = recipe["pipeline"][0]
    method, params = step["method"], step["params"]
    if native_runner:
        operator = retention.CppSampleFilter(
            method, params, native_runner, len(x), retention.calibration_sha256(x),
            retention.calibration_sha256(y) if method == "filters.y_outlier" else None,
        )
    elif step["operand"] == "reference":
        operator = retention.IndependentSampleFilter(method, params)
    elif method == "filters.composite":
        operator = retention.CompositeSampleFilter(params)
    else:
        operator = retention.ROLES[method](**params)
    values = operator.fit(x, y).get_mask(x, y)
    ids = fit["sample_ids"]
    return {
        "name": "calibration-keep-mask",
        "input_partition": "fit",
        "sample_ids": ids,
        "values": values.tolist(),
        "retained_ids": [i for i, keep in zip(ids, values, strict=True) if keep],
    }


def direct_folds(inputs: dict, recipe: dict, *, native_runner=None) -> list[dict]:
    fit = inputs["fit"]
    x, y = (np.asarray(fit[key], dtype=np.float32) for key in ("x", "y"))
    operator = splitter.splitter_operator(inputs, recipe, native_runner=native_runner)
    ids = fit["sample_ids"]
    if isinstance(operator, splitter.XOnlyMethodsSplitter):
        splits = operator.split(x)
    else:
        groups = np.asarray(fit["groups"]) if "groups" in fit else None
        splits = operator.split(x, y, groups)
    result = []
    for index, (train, validation) in enumerate(splits):
        if sorted([*train, *validation]) != list(range(len(ids))):
            raise ValueError(
                "The direct splitter did not partition the declared fit samples"
            )
        ranks = np.empty(len(ids), dtype=np.int64)
        ranks[train] = 1 + np.arange(len(train))
        ranks[validation] = -1 - np.arange(len(validation))
        result.append(
            {
                "name": f"fold-{index}",
                "input_partition": "fit",
                "sample_ids": ids,
                "values": ranks.tolist(),
            }
        )
    return result


def direct_diagnostic(inputs: dict, recipe: dict, *, native_runner=None) -> dict:
    [step] = recipe["pipeline"]
    arrays = {
        name: diagnostic.decode_tensor(value)
        for name, value in inputs["auxiliary"].items()
    }
    roles = diagnostic.primary_roles(step["entry"], step["label"])
    for role, (x_name, y_name) in roles.items():
        arrays[x_name] = diagnostic.decode_tensor(inputs[role]["x"])
        if y_name is not None:
            arrays[y_name] = diagnostic.decode_tensor(inputs[role]["y"])
    return diagnostic.evaluate_diagnostic(
        step, arrays, {role: inputs[role] for role in roles}, native=native_runner,
    )


def class_output(
    inputs: dict, field: str, values: np.ndarray | None, labels: np.ndarray
) -> list[dict]:
    classes = inputs["classes"]
    metadata = {"sample_ids": inputs["evaluate"]["sample_ids"], "classes": classes}
    outputs = [
        {
            "name": "prediction_labels",
            **metadata,
            "values": [classes[int(i)] for i in labels],
        }
    ]
    if field != "prediction_labels":
        outputs.append({"name": field, **metadata, "values": values.tolist()})
    return outputs


def direct_classification(inputs: dict, recipe: dict, *, native_runner=None) -> list[dict]:
    cal, holdout = (inputs[role] for role in ("fit", "evaluate"))
    x, query = (
        np.asarray(block["x"], dtype=np.float32).astype(np.float64)
        for block in (cal, holdout)
    )
    y = np.asarray(cal["y"], dtype=np.int64)
    classes = np.eye(len(inputs["classes"]))
    split, step = recipe["pipeline"]
    field = step["observation"]

    def run(train, target, test):
        if step["operand"] == "binding":
            if native_runner:
                roles = () if field == "prediction_labels" else (classification.FIELD_TO_ROLE[field],)
                model = classification.CppRoleClassifier(step["method"], step["params"], native_runner, roles)
            else:
                model = classification.CLASSIFIERS[step["method"]](**step["params"])
            model.fit(train, target)
            labels = model.predict(test)
            values = (
                getattr(model, classification.FIELD_TO_ROLE[field])(test)
                if field != "prediction_labels"
                else None
            )
        else:
            model = classification.REFERENCES[step["method"]](
                n_classes=len(classes), **step["params"]
            )
            model.fit(train, classes[target], y_labels=target)
            values = model.predict(test)
            labels = np.argmax(values, axis=1)
        return values, labels

    for training, validation in StratifiedKFold(**split["params"]).split(x, y):
        run(x[training], y[training], x[validation])
    values, labels = run(x, y, query)
    return class_output(inputs, field, values, labels)


def direct_selection(inputs: dict, recipe: dict, *, native_runner=None) -> dict:
    cal, holdout = (inputs[role] for role in ("fit", "evaluate"))
    x, query = (np.asarray(block["x"], dtype=np.float32) for block in (cal, holdout))
    y = np.asarray(cal["y"], dtype=np.float32).reshape(len(x), -1)
    step = recipe["pipeline"][0]
    selection.MeasuredSelector.fit_rows = None
    model = selection.MeasuredSelector(
        step["method"],
        step["registry_id"],
        step["params"],
        step["operand"],
        cal.get("fold_ids"),
        step.get("alternative"),
        native_probe=native_runner,
    )
    model.fit(x, y)
    return {
        "name": "selected-spectra",
        "sample_ids": holdout["sample_ids"],
        "values": model.transform(query).tolist(),
        "selected_columns": model.columns_.tolist(),
    }


DIRECT = {
    "diagnostics": direct_diagnostic,
    "retention": direct_retention,
    "folds": direct_folds,
    "classification": direct_classification,
    "selection": direct_selection,
}


def compare_fields(left: dict, right: dict, *, parity: bool) -> list[dict]:
    if parity:
        return compare_diagnostic_outputs(left, right)
    a, b = diagnostic_fields(left), diagnostic_fields(right)
    if a.keys() != b.keys() or left.get("field_sample_ids") != right.get(
        "field_sample_ids"
    ):
        raise ValueError(
            "The CLI and SDK returned different diagnostic fields or sample IDs"
        )
    return [
        {
            "metric": "array_equality",
            "field": name,
            "max_absolute_error": float(
                np.max(np.abs(a[name][mask] - b[name][mask]), initial=0)
            ),
            "status": "pass"
            if np.array_equal(a[name], b[name], equal_nan=True)
            else "fail",
        }
        for name in a
        for mask in [np.isfinite(a[name]) & np.isfinite(b[name])]
    ]


def compare(
    operation: str, measurements: dict, *, exploratory: bool, tolerance: float
) -> list[dict]:
    rows = []
    for left, right in EDGES:
        a, b = (measurements[arm]["output"] for arm in (left, right))
        parity = left.rsplit("-", 1)[-1] != right.rsplit("-", 1)[-1]
        if operation == "diagnostics":
            edges = compare_fields(a, b, parity=parity)
        elif operation == "classification":
            edges = [
                classification_check(
                    {"outputs": a}, {"outputs": b}, tolerance, left, right
                )
            ]
        elif operation == "selection":
            outcome = compare_selection(a, b)
            passed = outcome.pop("passed")
            if passed:
                delta = float(
                    np.max(np.abs(np.asarray(a["values"]) - b["values"]), initial=0)
                )
            else:
                delta = None
            edges = [
                {
                    "metric": "membership_differences",
                    "max_absolute_error": delta,
                    "status": "pass" if passed and delta == 0 else "fail",
                    **outcome,
                }
            ]
        else:
            outcome = (
                compare_fold_outputs(a, b)
                if operation == "folds"
                else compare_retention(a, b)
            )
            passed = outcome.pop("passed") and (
                parity or outcome.get("order_differences", 0) == 0
            )
            edges = [
                {
                    "metric": "membership_differences",
                    "status": "pass" if passed else "fail",
                    **outcome,
                }
            ]
        for edge in edges:
            rows.append(
                {
                    **edge,
                    "left": left,
                    "right": right,
                    "status": "measured" if exploratory and parity else edge["status"],
                }
            )
    return rows


def operands(scope: dict, fixtures: Path) -> tuple[dict, dict]:
    if not scope["shared_primary_fixture"]:
        raise ValueError("The two modes require one shared fixture")
    routes = {route["route"]: route for route in scope["routes"]}
    inputs = read_record(fixtures, routes["methods"]["dataset"])
    recipes = {
        "methods": matched_model_recipe(fixtures, scope),
        "reference": read_record(fixtures, routes["reference"]["recipe"]),
    }
    if scope["method"] in {"model_selection.ranking", "model_selection.relative_gain"}:
        recipes["reference"]["pipeline"][0]["reference_runtime"] = "current-sdk"
    return inputs, recipes


def cli_rows(scopes: list, fixtures: Path) -> list[dict]:
    results = []
    for scope in scopes:
        try:
            inputs, arms = operands(scope, fixtures)
            runs = {}
            for arm, recipe in arms.items():
                if (
                    recipe["pipeline"][0].get("operator")
                    in r_typed_reference.R_SPLITTERS
                    or recipe["pipeline"][-1]["operator"]
                    in r_typed_reference.R_CLASSIFIERS
                    or (
                        scope["operation"] == "selection"
                        and arm == "reference"
                        and recipe["pipeline"][0]["method"].startswith("selection.")
                    )
                ):
                    continue
                started = perf_counter()
                output = DIRECT[scope["operation"]](inputs, recipe)
                runs[f"cli-{arm}"] = {
                    "output": output,
                    "elapsed_ms": (perf_counter() - started) * 1000,
                }
            results.append(runs)
        except (
            ArithmeticError,
            AssertionError,
            AttributeError,
            ImportError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            results.append({"error": f"{type(error).__name__}: {error}"})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--operation", choices=OPERATIONS, required=True)
    parser.add_argument("--method", action="append", default=[])
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--direct-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    scopes = [
        scope
        for scope in manifest["scenarios"]
        if scope["operation"] == args.operation
        and (not args.method or scope["method"] in args.method)
    ]
    if args.direct_worker:
        write_json(args.out, cli_rows(scopes, args.fixtures))
        return 0
    args.out.mkdir(parents=True)
    direct = args.out / "cli.json"
    command = [
        sys.executable,
        "-m",
        __spec__.name,
        "--fixtures",
        str(args.fixtures),
        "--out",
        str(direct),
        "--operation",
        args.operation,
        "--direct-worker",
    ]
    for method in args.method:
        command.extend(("--method", method))
    subprocess.run(command, check=True)
    r_dir = args.out / "r-recipes"
    r_dir.mkdir()
    r_jobs = {}
    if args.operation in {"folds", "classification", "selection"}:
        for scope in scopes:
            inputs, arms = operands(scope, args.fixtures)
            job = r_typed_reference.plan(
                scope["scenario"], inputs, arms["reference"], r_dir
            )
            if job:
                r_jobs[scope["method"], scope["scenario"]] = job
    r_records = r_typed_reference.run(list(r_jobs.values()), r_dir, args.rscript)
    native, sdk = runtime_versions(Path(os.environ["N4M_LIB_PATH"]))
    observations = []
    for scope, runs in zip(scopes, json.loads(direct.read_bytes()), strict=True):
        row = {k: scope[k] for k in ("method", "scenario", "operation")}
        row["fixture_sha256"] = scope["routes"][0]["dataset"]["sha256"]
        if row["method"] == "model_selection.ranking":
            row["reference_packages"] = {
                key: version(key) for key in ("numpy", "scipy")
            }
        if row["method"] == "model_selection.relative_gain":
            row["reference_packages"] = {
                key: version(key) for key in ("numpy", "statsmodels")
            }
        try:
            if "error" in runs:
                raise ValueError(runs["error"])
            inputs, arms = operands(scope, args.fixtures)
            for arm, recipe in arms.items():
                if f"cli-{arm}" not in runs:
                    continue
                output, receipt, elapsed = OPERATIONS[args.operation](
                    scope["scenario"], inputs, recipe
                )
                if receipt["sdk_execution"]["recipe_format"] != "json":
                    raise ValueError("The public SDK did not attest a JSON recipe")
                runs[f"sdk-{arm}"] = {
                    "output": output,
                    "receipt": receipt,
                    "elapsed_ms": elapsed,
                }
            if scope["method"] == "diagnostics.explain.model_agnostic":
                reference = arms["reference"]["pipeline"][0]["implementation"]
                if reference.startswith("SHAP "):
                    for mode in ("cli", "sdk"):
                        runs[f"{mode}-reference"]["version"] = version("shap")
                    row["reference_packages"] = {"shap": version("shap")}
            if job := r_jobs.get((scope["method"], scope["scenario"])):
                measured = r_records[job["recipe"]]
                if "error" in measured:
                    raise ValueError(f"R reference: {measured['error']}")
                for mode, record in measured.items():
                    values = record["values"]
                    if args.operation == "folds":
                        output = [
                            {
                                "name": "fold-0",
                                "input_partition": "fit",
                                "sample_ids": record["sample_ids"],
                                "values": values,
                            }
                        ]
                    elif args.operation == "selection":
                        output = {
                            "name": "selected-spectra",
                            "sample_ids": record["sample_ids"],
                            **values,
                        }
                    else:
                        field = arms["reference"]["pipeline"][-1]["observation"]
                        value_matrix = np.asarray(values)
                        output = class_output(
                            inputs, field, value_matrix, np.argmax(value_matrix, axis=1)
                        )
                    runs[f"{mode}-reference"] = {**record, "output": output}
                    row["reference_packages"] = record["runtime"]["packages"]
            if "sdk-reference" not in runs:
                row.update(status="pending", reason="The reference requires the R SDK")
            else:
                edges = compare(
                    args.operation,
                    runs,
                    tolerance=scope["tolerance"],
                    exploratory=arms["reference"].get("comparison_scope")
                    == "exploratory_default_quantile",
                )
                states = {edge["status"] for edge in edges}
                row.update(
                    status="fail"
                    if states - {"pass", "measured"}
                    else ("measured" if "measured" in states else "pass"),
                    comparisons=edges,
                )
            row["elapsed_ms"] = {name: run["elapsed_ms"] for name, run in runs.items()}
            row["sdk_recipes"] = {
                key: run["receipt"]["sdk_execution"]["recipe_sha256"]
                for key, run in runs.items()
                if "receipt" in run
            }
        except (
            ArithmeticError,
            AssertionError,
            AttributeError,
            ImportError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            row.update(status="error", reason=f"{type(error).__name__}: {error}")
        print(
            row["method"],
            row["scenario"],
            row["status"],
            row.get("reason", ""),
            flush=True,
        )
        observations.append(row)
        write_json(
            args.out
            / f"{scope['routes'][0]['dataset']['sha256'][:12]}-{scope['method']}-{scope['scenario']}.json",
            runs,
        )
    counts = dict(Counter(row["status"] for row in observations))
    write_json(
        args.out / "summary.json",
        {
            "counts": counts,
            "observations": observations,
            "runtime": {**native, **sdk, "timing_host": execution_host()},
        },
    )
    return int(bool(set(counts) - {"pass", "measured"}))


if __name__ == "__main__":
    raise SystemExit(main())
