# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run the R regression references directly and through the R SDK JSON recipe."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from benchmarks.cross_binding.pipeline_qualification import collect, write_json
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.qualify_predict import reference_parity
from benchmarks.cross_binding.run_prediction_qualification import (
    R_LATENT_PACKAGES,
    sdk_model,
)
from benchmarks.parity_timing.ensemble_draws import ensemble_draws

AFFINE = {
    "r_reference.MIRPLS",
    "r_reference.GroupSparsePLS",
    "r_reference.FusedSparsePLS",
    "r_reference.BoostingPLS",
}
ENSEMBLE = {"r_reference.BaggingPLS", "r_reference.RandomSubspacePLS"}
KERNEL = "kernlab_pls_reference.KernelPLS"
STOCK = {
    "pls::pcr": "pls",
    "pls::plsr": "pls",
    "mixOmics::pls": "mixOmics",
    "r_reference.PairedPLS": "pls",
    "r_reference.PairedPCR": "pls",
    "r_reference.MixOmicsPLS": "mixOmics",
}
DRIVER = Path(__file__).with_name("qualification_drivers") / "r_regression_reference.R"


def plan(
    fixtures: Path, scope: dict, directory: Path, library_route: dict | None = None
) -> dict | None:
    if not scope["shared_primary_fixture"]:
        return None
    arms = {
        r["route"]: r for r in scope["routes"] if r["route"] in {"methods", "reference"}
    }
    if library_route:
        if library_route["dataset"]["sha256"] != arms["methods"]["dataset"]["sha256"]:
            return None
        arms["reference"] = library_route
    native, reference = (
        read_record(fixtures, arms[role]["recipe"]) for role in ("methods", "reference")
    )
    if any(len(recipe.get("pipeline", ())) != 2 for recipe in (native, reference)):
        return None
    splitter, native_step = native["pipeline"]
    reference_splitter, learner = reference["pipeline"]
    symbol, params = learner.get("operator", learner.get("call")), learner.get("params")
    if library_route and reference_splitter.get("kind") == "input":
        reference_splitter = splitter
    packages = {**R_LATENT_PACKAGES, KERNEL: "kernlab", **STOCK}
    if symbol not in packages or splitter != reference_splitter:
        return None
    if splitter["operator"] != "sklearn.model_selection.KFold" or native.get(
        "fit_influence"
    ):
        return None
    if not native_step["operator"].startswith("n4m.roles."):
        return None
    dataset = read_record(fixtures, arms["methods"]["dataset"])
    fit, test = (dataset[key] for key in ("fit", "evaluate"))
    x = np.asarray(fit["x"], dtype=np.float32).astype(np.float64)
    y = np.asarray(fit["y"], dtype=np.float32).astype(np.float64).reshape(len(x), -1)
    query = np.asarray(test["x"], dtype=np.float32).astype(np.float64)

    def rows(values: np.ndarray) -> list:
        return np.where(np.isnan(values), None, values).tolist()

    folds = []
    for training, validation in KFold(**splitter["params"]).split(x):
        fold = {
            "train": (training + 1).tolist(),
            "validation": (validation + 1).tolist(),
        }
        if symbol in ENSEMBLE:
            fold["draws"] = draws_for(x[training], params)
        folds.append(fold)
    variant = library_route["route"] if library_route else ""
    label = hashlib.sha256(
        f"{scope['method']}/{scope['scenario']}/{variant}".encode()
    ).hexdigest()[:20]
    reference_options = {
        "symbol": symbol,
        "parameters": params,
        "package": packages[symbol],
    }
    if symbol in AFFINE:
        estimator = sdk_model(learner).fit(x, y).estimator_
        source = directory / f"{label}-affine.R"
        source.write_text(
            "fit_reference <- function(X, Y) {\n"
            + estimator._r_coefficients()
            + "\nlist(B = B, Xmean = Xmean, Ymean = Ymean)\n}\n",
            encoding="utf-8",
        )
        reference_options["affine_source"] = str(source)
        reference_options["source_sha256"] = hashlib.sha256(
            source.read_bytes()
        ).hexdigest()
    if symbol in ENSEMBLE:
        reference_options["draws"] = draws_for(x, params)
    recipes = {}
    native_options = {"method": scope["method"], "parameters": native_step["params"]}
    for arm, options in (("methods", native_options), ("reference", params)):
        recipe = directory / f"{label}-{arm}.pipeline.json"
        write_json(
            recipe,
            {
                "pipeline": [
                    {"model": {"class": f"r.qualification.{arm}", "params": options}}
                ]
            },
        )
        recipes[arm] = str(recipe)
    return {
        "id": label,
        "method": scope["method"],
        "scenario": scope["scenario"],
        "fixture_sha256": arms["methods"]["dataset"]["sha256"],
        "fit_ids": fit["sample_ids"],
        "query_ids": test["sample_ids"],
        "x": rows(x),
        "y": rows(y),
        "query": rows(query),
        "folds": folds,
        "recipes": recipes,
        "method_options": native_options,
        "reference_options": reference_options,
        "variant": variant,
        "tolerance": scope["tolerance"] if scope["tolerance"] is not None else 1e-8,
        "fixture": dataset,
    }


def draws_for(x: np.ndarray, params: dict) -> list[list[int]]:
    features = params.get("features_per_subspace")
    extent = x.shape[1] if features is not None else len(x)
    width = min(extent, features) if features is not None else extent
    return (
        np.asarray(
            list(
                ensemble_draws(
                    extent,
                    width,
                    params["n_estimators"],
                    params["seed"],
                    subspace=features is not None,
                )
            )
        )
        + 1
    ).tolist()


def run_pair(job: dict, cli: dict, sdk: dict) -> tuple[dict, str]:
    if "error" in cli or "error" in sdk:
        return {
            "error": {
                mode: record.get("error")
                for mode, record in (("cli", cli), ("sdk", sdk))
            }
        }, "error"
    parts = {"fit_ids": job["fit_ids"], "query_ids": job["query_ids"]}
    for record in (cli, sdk):
        if record["fixture_sha256"] != job["fixture_sha256"] or any(
            record[key] != value for key, value in parts.items()
        ):
            raise ValueError(
                f"{job['scenario']}: R used different fixture bytes or row identities"
            )
    if (
        cli["inputs"] != sdk["inputs"]
        or cli["runtime"]["methods_revision"] != sdk["runtime"]["methods_revision"]
    ):
        raise ValueError(
            f"{job['scenario']}: R CLI and SDK used different operands or Methods revisions"
        )
    rows = []
    comparisons = []
    values, folds = {}, {}
    for mode, record in (("out-n4a", cli), ("in-n4a", sdk)):
        for arm, run in record["arms"].items():
            path = Path(job["recipes"][arm])
            recipe = json.loads(path.read_bytes())
            identifier = f"{mode}-{arm}"
            values[identifier] = np.asarray(run["values"])
            folds[identifier] = run["folds"]
            runtime = {
                "operation": "All declared calibration folds, full calibration refit and held-out prediction",
                "elapsed_ms": run["elapsed_ms"],
                "folds": run["folds"],
                **record["runtime"],
                "fixture_dataset_sha256": job["fixture_sha256"],
                "effective_input_raw_f64le_sha256": record["inputs"],
            }
            if mode == "in-n4a":
                if (
                    run["recipe_sha256"]
                    != hashlib.sha256(path.read_bytes()).hexdigest()
                ):
                    raise ValueError("The R SDK used different recipe bytes")
                runtime["sdk_execution"] = {
                    "entry_point": "nirs4all::nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
                    "recipe_format": "json",
                    "recipe": path.read_text(),
                    "recipe_sha256": run["recipe_sha256"],
                }
            rows.append(
                {
                    "id": identifier,
                    "mode": mode,
                    "role": "binding" if arm == "methods" else "reference",
                    "outputs": [
                        {
                            "name": "prediction",
                            "sample_ids": job["query_ids"],
                            "values": run["values"],
                        }
                    ],
                    "recipe": {
                        "language": "R",
                        "pipeline": [{"id": "learner", **recipe["pipeline"][0]}],
                    },
                    "runtime": runtime,
                }
            )
    for left, right in (
        ("out-n4a-methods", "out-n4a-reference"),
        ("in-n4a-methods", "in-n4a-reference"),
        ("out-n4a-methods", "in-n4a-methods"),
        ("out-n4a-reference", "in-n4a-reference"),
    ):
        check = reference_parity(values[left], values[right], job["tolerance"])
        fold_checks = []
        for expected, first, second in zip(
            job["folds"], folds[left], folds[right], strict=True
        ):
            ids = [job["fit_ids"][row - 1] for row in expected["validation"]]
            if first["sample_ids"] != ids or second["sample_ids"] != ids:
                raise ValueError(
                    f"{job['scenario']}: R ran different calibration folds"
                )
            fold_checks.append(
                reference_parity(
                    np.asarray(first["values"]),
                    np.asarray(second["values"]),
                    job["tolerance"],
                )
            )
        passed = check.ok and all(comparison.ok for comparison in fold_checks)
        status = "pass" if passed else "fail"
        if job["variant"] and left.split("-")[-1] != right.split("-")[-1]:
            status = "measured"
        comparisons.append(
            {
                "left": left,
                "right": right,
                "tolerance": job["tolerance"],
                "relative_rmse": check.rmse_rel,
                "fold_relative_rmse": [
                    comparison.rmse_rel for comparison in fold_checks
                ],
                "status": status,
            }
        )
    states = {row["status"] for row in comparisons}
    status = next((name for name in ("fail", "measured") if name in states), "pass")
    return {
        "id": job["scenario"],
        "inputs": job["fixture"],
        "runs": rows,
        "comparisons": comparisons,
    }, status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixtures", "out", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    parser.add_argument("--library-variants", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    recipes = args.out / "recipes"
    recipes.mkdir()
    source = json.loads((args.fixtures / "manifest.json").read_bytes())
    jobs = {}
    for scope in source["scenarios"]:
        if scope["operation"] not in (None, "prediction"):
            continue
        if args.library_variants:
            alternatives = [
                route
                for route in scope["routes"]
                if route["route"]
                in {"pls SDK archive", "mixOmics SDK archive", "multiblock SDK archive"}
            ]
        else:
            alternatives = [None]
        for route in alternatives:
            job = plan(args.fixtures, scope, recipes, route)
            if job is not None:
                jobs[job["id"]] = job
    request = args.out / "request.json"
    write_json(
        request,
        [{k: v for k, v in job.items() if k != "fixture"} for job in jobs.values()],
    )
    records = {}
    for mode in ("cli", "sdk"):
        output = args.out / f"{mode}.json"
        with (args.out / f"{mode}.log").open("w") as log:
            subprocess.run(
                [
                    args.rscript,
                    "--vanilla",
                    str(DRIVER),
                    mode,
                    str(request),
                    str(output),
                ],
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        records[mode] = json.loads(output.read_bytes())
    observations, groups = [], defaultdict(list)
    for label, job in jobs.items():
        case, status = run_pair(job, records["cli"][label], records["sdk"][label])
        row = {
            "method": job["method"],
            "scenario": job["scenario"],
            "status": status,
            "fixture_sha256": job["fixture_sha256"],
            "variant": job["variant"],
        }
        if status != "error":
            groups[(job["method"], job["variant"])].append(case)
            row["comparisons"] = case["comparisons"]
            row["elapsed_ms"] = {
                r["id"]: r["runtime"]["elapsed_ms"] for r in case["runs"]
            }
        else:
            row["reason"] = case["error"]
        observations.append(row)
        print(
            row["method"],
            row["scenario"],
            row["status"],
            row.get("reason", ""),
            flush=True,
        )
    for (method, variant), cases in groups.items():
        destination = args.out / method / variant if variant else args.out / method
        destination.parent.mkdir(exist_ok=True, parents=True)
        collect(
            {"method_id": method, "cases": cases},
            "learner",
            destination,
            args.core_sdk,
            args.node,
        )
    counts = dict(Counter(row["status"] for row in observations))
    write_json(
        args.out / "summary.json", {"counts": counts, "observations": observations}
    )
    return int(bool(set(counts) - {"pass", "measured"}))


if __name__ == "__main__":
    raise SystemExit(main())
