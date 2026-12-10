# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure AOM and stack recipes through separate Python CLI and public SDK runs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

from benchmarks.cross_binding import run_aom_sdk_qualification as aom
from benchmarks.cross_binding import run_stack_sdk_qualification as stack
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_prediction_qualification import sdk_predictions

EDGES = (
    ("cli-methods", "cli-reference"),
    ("sdk-methods", "sdk-reference"),
    ("cli-methods", "sdk-methods"),
    ("cli-reference", "sdk-reference"),
)


class AnalyticAomReference(RegressorMixin, BaseEstimator):
    """Expose the existing independent NumPy equation as an SDK learner."""

    def __init__(self, step):
        self.step = step

    def fit(self, X, y):
        self.x_ = np.asarray(X, dtype=np.float64)
        self.y_ = np.asarray(y, dtype=np.float64).reshape(len(X), -1)
        return self

    def predict(self, X):
        query = np.asarray(X, dtype=np.float64)
        data = {
            "fit": {"x": self.x_, "y": self.y_},
            "evaluate": {
                "x": query,
                "y": np.zeros((len(query), self.y_.shape[1])),
                "sample_ids": list(range(len(query))),
            },
        }
        result = aom.predict_analytically(data, self.step)
        values = np.asarray(result["outputs"][0]["values"])
        return values.ravel() if values.shape[1] == 1 else values


def estimator(step: dict):
    if step["operator"].startswith("numpy."):
        return AnalyticAomReference(step)
    return aom.model_factory(step)


def direct_predictions(inputs: dict, recipe: dict) -> dict:
    fit, test = (inputs[role] for role in ("fit", "evaluate"))
    data = lambda block, key: np.asarray(block[key], dtype=np.float32).astype(
        np.float64
    )
    x, y = data(fit, "x"), data(fit, "y")
    q = data(test, "x")
    split, step = recipe["pipeline"]
    fit_options = {
        key: step["params"][key] for key in ("blocks",) if key in step["params"]
    }
    started = perf_counter()
    for train, validation in KFold(**split["params"]).split(x):
        estimator(step).fit(x[train], y[train].ravel(), **fit_options).predict(
            x[validation]
        )
    values = estimator(step).fit(x, y.ravel(), **fit_options).predict(q)
    result = aom.prediction(np.asarray(values).reshape(q.shape[0], -1), test)
    return {**result, "elapsed_ms": (perf_counter() - started) * 1000}


def operands(fixtures, scope):
    roles = {route["route"]: route for route in scope["routes"]}
    inputs = read_record(fixtures, roles["methods"]["dataset"])
    recipes = {
        arm: read_record(fixtures, roles[arm]["recipe"])
        for arm in ("methods", "reference")
    }
    if recipes["methods"]["pipeline"][0] != recipes["reference"]["pipeline"][0]:
        raise ValueError(f"{scope['scenario']}: AOM recipe changed the declared folds")
    return inputs, recipes


def run_scope(scope, inputs, recipes, *, sdk) -> dict:
    runs = {}
    for arm, recipe in recipes.items():
        if scope["operation"] == "stack":
            recipe["pipeline"][-1]["qualification_route"] = (
                "dag-ml" if sdk else "standalone"
            )
            result = stack.measure(inputs, recipe, stack.METHODS[scope["method"]])
            result.update(result.pop("measurement"))
        elif sdk:
            recipe = {**recipe, "engine": "dag-ml"}
            result = sdk_predictions(
                scope["scenario"], inputs, recipe, model_factory=estimator
            )
        else:
            result = direct_predictions(inputs, recipe)
        runs[arm] = result
    return runs


def compare(runs, tolerance) -> list:
    edges = []
    for left, right in EDGES:
        a, b = [runs[key]["outputs"] for key in (left, right)]
        for actual, expected in zip(a, b, strict=True):
            if (
                actual["name"] != expected["name"]
                or actual["sample_ids"] != expected["sample_ids"]
            ):
                raise ValueError(
                    "The AOM/stack routes changed the output field or row identities"
                )
            delta = float(
                np.max(np.abs(np.asarray(actual["values"]) - expected["values"]))
            )
            edges.append(
                {
                    "left": left,
                    "right": right,
                    "field": actual["name"],
                    "metric": "max_abs_error",
                    "max_abs_error": delta,
                    "atol": tolerance,
                    "status": "pass" if delta <= tolerance else "fail",
                }
            )
    return edges


def project_composition(row, recipes, measurements, revision):
    runs = {}
    for mode in ("cli", "sdk"):
        observations = []
        for arm, recipe in recipes.items():
            identifier = f"{mode}-{arm}"
            result = measurements[identifier]
            operator = recipe["pipeline"][-1]["operator"]
            if (
                arm == "reference"
                and operator == recipes["methods"]["pipeline"][-1]["operator"]
            ):
                continue
            observation = {
                "id": identifier,
                "mode": mode,
                "implementation": operator,
                "language": recipe["language"],
                "role": "control" if arm == "reference" else "binding",
                "output": result["outputs"],
                "elapsed_ms": result["elapsed_ms"],
                "timing_scope": "Declared calibration folds, full refit and prediction",
            }
            if mode == "sdk":
                observation["sdk_execution"] = result["sdk_execution"]
            observations.append(observation)
        runs[mode] = observations
    return {
        **{k: row[k] for k in ("method", "scenario", "fixture_sha256")},
        "host": execution_host(),
        "revision": revision,
        "runs": runs,
        "comparisons": [],
        "gaps": [
            {
                "reason": "This composed workflow has no standalone portable C++ entry point for the complete recipe."
            }
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--method")
    parser.add_argument("--scenario", action="append", default=[])
    parser.add_argument("--project-composition", metavar="REVISION")
    parser.add_argument("--direct-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    manifest = json.loads((args.fixtures / "manifest.json").read_bytes())
    scopes = [
        scope
        for scope in manifest["scenarios"]
        if scope["operation"] == "stack"
        or (
            scope["operation"] in (None, "prediction")
            and (
                scope["method"].startswith("aom_pop.")
                or scope["method"] == aom.MULTIBRANCH
            )
        )
    ]
    scopes = [
        scope
        for scope in scopes
        if (args.method is None or scope["method"] == args.method)
        and (not args.scenario or scope["scenario"] in args.scenario)
    ]
    if args.direct_worker:
        observations = []
        for scope in scopes:
            try:
                observations.append(
                    run_scope(scope, *operands(args.fixtures, scope), sdk=False)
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
                observations.append({"error": f"{type(error).__name__}: {error}"})
        write_json(args.out, observations)
        return 0
    args.out.mkdir(parents=True)
    cli_path = args.out / "cli.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            __spec__.name,
            "--fixtures",
            str(args.fixtures),
            "--out",
            str(cli_path),
            "--direct-worker",
            *(["--method", args.method] if args.method is not None else []),
            *(
                option
                for scenario in args.scenario
                for option in ("--scenario", scenario)
            ),
        ],
        check=True,
    )
    cli_records = json.loads(cli_path.read_bytes())
    rows = []
    for scope, cli in zip(scopes, cli_records, strict=True):
        row = {key: scope[key] for key in ("method", "scenario", "operation")}
        row["fixture_sha256"] = scope["routes"][0]["dataset"]["sha256"]
        try:
            if "error" in cli:
                raise ValueError(cli["error"])
            inputs, recipes = operands(args.fixtures, scope)
            sdk = run_scope(scope, inputs, recipes, sdk=True)
            if any(
                run["sdk_execution"]["recipe_format"] != "json" for run in sdk.values()
            ):
                raise ValueError("SDK execution must use an exact JSON recipe")
            runs = {
                f"{mode}-{arm}": run
                for mode, source in (("cli", cli), ("sdk", sdk))
                for arm, run in source.items()
            }
            comparisons = compare(runs, scope["tolerance"])
            same_operator = (
                recipes["methods"]["pipeline"][-1]["operator"]
                == recipes["reference"]["pipeline"][-1]["operator"]
            )
            row.update(
                status="pass"
                if all(c["status"] == "pass" for c in comparisons)
                else "fail",
                reference_kind="same Methods implementation"
                if same_operator
                else "independent NumPy control",
                comparisons=comparisons,
                elapsed_ms={key: run["elapsed_ms"] for key, run in runs.items()},
            )
            write_json(args.out / f"{row['method']}-{row['scenario']}.json", runs)
            if args.project_composition:
                projected = project_composition(
                    row, recipes, runs, args.project_composition
                )
                write_json(args.out / f"{len(rows):04}.json", projected)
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
            row.update(status="error", reason=f"{type(error).__name__}: {error}")
        print(
            row["method"],
            row["scenario"],
            row["status"],
            row.get("reason", ""),
            flush=True,
        )
        rows.append(row)
    counts = dict(Counter(row["status"] for row in rows))
    write_json(args.out / "summary.json", {"counts": counts, "observations": rows})
    return int(bool(set(counts) - {"pass"}))


if __name__ == "__main__":
    raise SystemExit(main())
