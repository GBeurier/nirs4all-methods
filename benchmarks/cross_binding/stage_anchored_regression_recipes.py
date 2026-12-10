# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Prepare matched public regression recipes from the measured fixture inventory."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record


def main():
    from n4m.roles import manifest

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "anchors", "io-sdk", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--archived",
        action="store_true",
        help="Stage archived ordinary regression fixtures",
    )
    parser.add_argument("--exclude-cases", action="append", type=Path, default=[])
    args = parser.parse_args()
    excluded = {
        case["id"]
        for path in args.exclude_cases
        for case in json.loads(path.read_bytes())
    }
    methods = {row["method_id"]: row for row in manifest()["methods"]}
    anchors = {
        (scope["method"], scope["scenario"], scope["fixture_sha256"])
        for scope in json.loads(args.anchors.read_bytes())["scopes"]
        if {run["mode"] for run in scope["runs"] if run["role"] == "native"}
        == {"cli", "sdk"}
    }
    jobs = []
    for scope in json.loads((args.fixtures / "manifest.json").read_bytes())[
        "scenarios"
    ]:
        method, scenario = scope["method"], scope["scenario"]
        info = methods.get(method, {})
        if (
            scope["operation"] != (None if args.archived else "prediction")
            or "regressor" not in info.get("roles", ())
            or f"{method}/{scenario}" in excluded
        ):
            continue
        route = next(route for route in scope["routes"] if route["route"] == "methods")
        if (method, scenario, route["dataset"]["sha256"]) not in anchors:
            continue
        data = read_record(args.fixtures, route["dataset"])
        fit, query = data["fit"], data["evaluate"]
        recipe = read_record(args.fixtures, route["recipe"])
        if (
            set(data) != {"fit", "evaluate"}
            or recipe.get("fit_influence")
            or recipe.get("na_policy") == "ignore"
        ):
            continue
        fold, learner = recipe["pipeline"]
        if fold["operator"] != "sklearn.model_selection.KFold":
            raise ValueError(f"{method}/{scenario}: unsupported calibration splitter")
        fit["y"] = np.asarray(fit["y"]).reshape(len(fit["sample_ids"]), -1).tolist()
        partitions = [None] * len(fit["sample_ids"])
        for i, (_, validation) in enumerate(KFold(**fold["params"]).split(fit["x"])):
            for row in validation:
                partitions[row] = f"fold:{i}"
        params = dict(learner["params"])
        if "retains_training_rows" in info["capabilities"]:
            params["unsafe_flags"] = ["allow_training_rows_in_artifact"]
        jobs.append(
            {
                "id": f"{method}/{scenario}",
                "method": method,
                "params": params,
                "fit": fit,
                "evaluate": query,
                "folds": partitions,
            }
        )
    args.out.mkdir(parents=True)
    plan = args.out / "fixture-plan.json"
    write_json(plan, jobs)
    driver = (
        Path(__file__).with_name("qualification_drivers")
        / "anchored_regression_datasets.mjs"
    )
    subprocess.run([args.node, driver, args.io_sdk, plan, args.out], check=True)


if __name__ == "__main__":
    main()
