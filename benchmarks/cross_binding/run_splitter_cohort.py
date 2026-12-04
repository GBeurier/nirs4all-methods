# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Match Methods splitter pipelines across SDK hosts on one materialized cohort.

Every case materializes one fit cohort (sample IDs, targets, optional groups)
from the deterministic splitter fixtures and runs these routes on it:

* ``python-sdk-methods`` (binding): the nirs4all Python SDK runs the portable
  ``n4m.roles`` splitter step and captures its folds.
* ``python-sdk-reference`` (reference): the same SDK pipeline with the
  independent splitter from ``run_splitter_qualification``. A third-party
  package (scikit-learn, prospectr or twinning) or a repo-authored control.
* ``r-sdk-native-split`` (binding): the nirs4all R SDK runs the Methods
  splitter through the n4m R binding, fold by fold.
* ``r-sdk-dag-cv`` (binding, fold splitters): the R SDK runs
  ``nirs4all_dag_cv_refit_predict`` with the Methods fold splitter. The R SDK
  computes the folds with Methods in that call and DAG-ML runs CV, OOF and
  refit on them. Membership is read from the DAG fold contract.
* ``r-sdk-portable`` and ``python-core-portable`` (binding, Kennard-Stone):
  the portable ``KennardStoneSplitter -> SNV -> PLS`` pipeline in the R SDK
  and in nirs4all-core Python, both of which split with Methods.

The R SDK native SPXY split accepts the full target matrix. The DAG CV learner
fixture uses a single target. Each run is audited
for sample and group leakage and compared with the owner Python SDK run.
Core seals every run in a results-only archive; ``--replay`` reruns each
archived route in a fresh process and requires the exact recorded order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.matched_typed_evidence import (
    fold_comparison as comparison,
    project_fold_case,
    verify_fold_case,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_fold_outputs,
    path_key,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualify_registry_splitters import Case
from benchmarks.cross_binding.run_splitter_qualification import (
    CAPTURE,
    GROUPED_METHODS,
    METHODS,
    REFERENCES,
    X_ONLY_METHODS,
    case_inputs,
    sdk_split,
    split_cases,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

PROFILE = "sdk-fold-membership-v1"
FOLD_METHODS = {"spxy_fold", "spxy_g_fold", "binned_strat_group_kfold"}
R_KINDS = {
    "kennard_stone": "kennard_stone",
    "spxy": "spxy",
    "spxy_fold": "spxy_fold",
    "spxy_g_fold": "spxy_group_fold",
    "kmeans": "kmeans",
    "kbins_stratified": "kbins_stratified",
    "binned_strat_group_kfold": "binned_strat_group_fold",
    "systematic_circular": "systematic_circular",
    "split_splitter": "data_twinning",
}
MULTIRESPONSE_METHODS = {"spxy", "spxy_fold", "spxy_g_fold"}
# The R binding takes the native enum codes (catalog choice order).
R_CODES = {
    "y_metric": {"x_only": 0, "euclidean": 1, "hamming": 2},
    "strategy": {"uniform": 0, "quantile": 1},
    "aggregation": {"mean": 0, "median": 1},
}
REFERENCE_KINDS = {
    "kbins_stratified": "third_party",
    "kennard_stone": "third_party",
    "kmeans": "third_party_shared_initialization",
    "split_splitter": "third_party_shared_start",
}
DAG_LEARNER = {"learner": "nirs4all_pls", "n_components": 1, "root_seed": 1}
DRIVER = Path(__file__).with_name("run_splitter_cohort.R")


def holdout_fraction(rows: int, n_train: int) -> float:
    """Test fraction for which Methods' ceil(test_size * n) rule keeps n_train rows."""
    return (rows - n_train - 0.5) / rows


def cohort_cases(method: str):
    """Fixture cases plus first-target variants of two-target fixtures."""
    for case in split_cases(method):
        if method == "kennard_stone":
            n_train = case.params["n_train"]
            case = replace(
                case, params={"test_size": holdout_fraction(len(case.x), n_train)}
            )
        yield case
        if case.y is not None and case.y.shape[1] > 1:
            yield replace(case, label=f"{case.label}-target0", y=case.y[:, :1])


def portable_definition(test_size: float) -> dict:
    return {
        "name": "splitter-cohort-kennard-stone",
        "description": "Kennard-Stone holdout, SNV and one-component PLS.",
        "pipeline": [
            {
                "class": "nirs4all.operators.splitters.KennardStoneSplitter",
                "params": {"test_size": test_size},
            },
            {"class": "nirs4all.operators.transforms.StandardNormalVariate"},
            {
                "model": {
                    "class": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": 1},
                },
                "name": "PLS-1",
            },
        ],
    }


def recipe(node: dict) -> dict:
    return {
        "language": "r" if node["host"] == "nirs4all-r-sdk" else "python",
        "profile": PROFILE,
        "comparison_scope": "matched",
        "pipeline": [
            {"id": "test", "kind": "splitter", **node},
            {"id": "observe", "kind": "fold_observer", "operator": CAPTURE},
        ],
    }


def r_params(params: dict) -> dict:
    return {
        key: R_CODES[key][value] if key in R_CODES else value
        for key, value in params.items()
    }


def r_native_route(method: str, params: dict) -> dict:
    node = {"host": "nirs4all-r-sdk", "method": method, "params": params,
            "r_kind": R_KINDS[method], "r_params": r_params(params),
            "r_uses_y": method not in X_ONLY_METHODS,
            "workflow": "native_split", "operator": "nirs4all::nirs4all_native_split"}
    return {"id": "r-sdk-native-split", "role": "binding", "node": node, "recipe": recipe(node)}


def plan_routes(method: str, case: Case) -> list[dict]:
    """Return every route eligible for this case, owner Python SDK run first."""
    native = METHODS[method]
    python = {"host": "nirs4all-python-sdk", "method": method, "params": case.params}
    if method in GROUPED_METHODS:
        python["group_by"] = "cv_group"
    routes = [
        {
            "id": "python-sdk-methods",
            "role": "binding",
            "node": {
                **python,
                "operator": f"n4m.roles.{native.__name__}",
                "adapter": "x-only" if method in X_ONLY_METHODS else "y",
            },
        },
        {
            "id": "python-sdk-reference",
            "role": "reference",
            "node": {
                **python,
                "operator": REFERENCES[method][0],
                "adapter": "y",
                **(
                    {"quantile_method": "linear"}
                    if method == "kbins_stratified"
                    and case.params["strategy"] == "quantile"
                    else {}
                ),
            },
        },
    ]
    multiresponse = case.y is not None and case.y.shape[1] > 1
    r_route = r_native_route(method, case.params)
    if multiresponse:
        return [*routes, r_route] if method in MULTIRESPONSE_METHODS else routes
    r_node = r_route["node"]
    routes.append(r_route)
    if method in FOLD_METHODS:
        routes.append(
            {
                "id": "r-sdk-dag-cv",
                "role": "binding",
                "node": {
                    **r_node,
                    "workflow": "dag_cv_refit_predict",
                    "operator": "nirs4all::nirs4all_dag_cv_refit_predict",
                    "learner": DAG_LEARNER,
                },
            }
        )
    if method == "kennard_stone":
        definition = portable_definition(case.params["test_size"])
        for route, host, operator in (
            (
                "r-sdk-portable",
                "nirs4all-r-sdk",
                "nirs4all::nirs4all_run_portable_pipeline",
            ),
            (
                "python-core-portable",
                "nirs4all-core-python",
                "nirs4all_core.run_portable_pipeline",
            ),
        ):
            node = (
                r_node if host == "nirs4all-r-sdk" else {"host": host, "method": method}
            )
            routes.append(
                {
                    "id": route,
                    "role": "binding",
                    "node": {
                        **node,
                        "params": case.params,
                        "workflow": "portable_pipeline",
                        "operator": operator,
                        "pipeline_definition": definition,
                    },
                }
            )
    return routes


def ranks(ids: list[str], train: list[str], test: list[str]) -> list[int]:
    """Signed host-order ranks: positive training, negative validation."""
    if len(train) + len(test) != len(ids) or set(train) | set(test) != set(ids):
        raise ValueError("The host did not partition the fit cohort")
    order = {sample: rank for rank, sample in enumerate(train, start=1)}
    order.update({sample: -rank for rank, sample in enumerate(test, start=1)})
    return [order[sample] for sample in ids]


def core_portable(inputs: dict, node: dict) -> tuple[list[dict], dict]:
    from nirs4all_core import run_portable_pipeline

    fit = inputs["fit"]
    ids = fit["sample_ids"]
    result = run_portable_pipeline(
        node["pipeline_definition"],
        {
            "X": np.asarray(fit["x"], dtype=np.float64),
            "y": np.asarray(fit["y"], dtype=np.float64)[:, 0],
        },
    )
    if result["split"]["kind"] != "KennardStone":
        raise RuntimeError("The Core portable pipeline did not run its splitter")
    train = [ids[row] for row in result["split"]["trainIndices"]]
    test = [ids[row] for row in result["split"]["testIndices"]]
    output = {
        "name": "fold-0",
        "input_partition": "fit",
        "sample_ids": ids,
        "values": ranks(ids, train, test),
    }
    observations = {
        "selected_n_components": result["selected"]["n_components"],
        "prediction_count": len(result["selected"]["predictions"]),
    }
    return [output], observations


def run_r(r: dict, inputs: dict, routes: list[dict]) -> dict:
    with TemporaryDirectory(prefix="splitter-cohort-r-") as directory:
        plan, dataset = Path(directory) / "plan.json", Path(directory) / "dataset.json"
        write_json(
            plan, [{"id": route["id"], "recipe": route["recipe"]} for route in routes]
        )
        write_json(dataset, inputs)
        output = subprocess.check_output(
            [r["rscript"], "--vanilla", str(DRIVER), str(plan), str(dataset)],
            text=True,
            env=r["env"],
        )
    result = json.loads(output)
    if [run["id"] for run in result["runs"]] != [route["id"] for route in routes]:
        raise ValueError("The R driver returned different routes")
    return result


def leakage_audit(method: str, inputs: dict, outputs: list[dict]) -> dict:
    """Check that every fold partitions the cohort and no group crosses it."""
    fit = inputs["fit"]
    ids = fit["sample_ids"]
    group_of = dict(zip(ids, fit.get("groups", ids), strict=True))
    validated = dict.fromkeys(ids, 0)
    sample_leaks = group_leaks = 0
    for output in outputs:
        if output["sample_ids"] != ids or len(output["values"]) != len(ids):
            raise ValueError("A fold does not report the ordered fit cohort")
        train = {s for s, rank in zip(ids, output["values"], strict=True) if rank > 0}
        test = {s for s, rank in zip(ids, output["values"], strict=True) if rank < 0}
        sample_leaks += len(ids) - len(train) - len(test) + len(train & test)
        group_leaks += len({group_of[s] for s in train} & {group_of[s] for s in test})
        for sample in test:
            validated[sample] += 1
    coverage = (
        all(count == 1 for count in validated.values())
        if method in FOLD_METHODS
        else len(outputs) == 1 and all(count <= 1 for count in validated.values())
    )
    return {
        "folds": len(outputs),
        "sample_leaks": sample_leaks,
        "group_leaks": group_leaks,
        "grouped": "groups" in fit,
        "validation_coverage": coverage,
        "passed": sample_leaks == 0 and group_leaks == 0 and coverage,
    }


def execute(route: dict, scenario: str, inputs: dict) -> tuple[list[dict], dict, float]:
    """Run one Python-hosted route; return fold outputs, observations and time."""
    node = route["recipe"]["pipeline"][0]
    if node["host"] == "nirs4all-python-sdk":
        outputs, receipt, elapsed_ms = sdk_split(scenario, inputs, route["recipe"])
        return outputs, {"engine_receipt": receipt}, elapsed_ms
    started = perf_counter()
    outputs, observations = core_portable(inputs, node)
    return outputs, observations, (perf_counter() - started) * 1000


def experiment(method: str, settings: dict) -> dict:
    native_runtime, sdk_runtime = runtime_versions(settings["library"])
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    _, package, profile = REFERENCES[method]
    if package in {"prospectr", "twinning"}:
        from benchmarks.parity_timing.registry import _r_package_versions

        installed = _r_package_versions()
        reference_versions = {"R": installed["base"], package: installed[package]}
    else:
        dependencies = {
            "scikit-learn": ("numpy", "scipy", "scikit-learn"),
            "scipy": ("numpy", "scipy"),
            "numpy": ("numpy",),
        }
        reference_versions = {dep: version(dep) for dep in dependencies[package]}
    rows = []
    for case in cohort_cases(method):
        scenario = case.label.replace("/", "-")
        inputs = case_inputs(case)
        routes = [
            {**route, "recipe": recipe(route["node"])}
            for route in plan_routes(method, case)
        ]
        runs = {}
        for route in routes:
            host = route["recipe"]["pipeline"][0]["host"]
            if host == "nirs4all-r-sdk":
                continue
            outputs, observations, elapsed_ms = execute(route, scenario, inputs)
            runtime = {**sdk_runtime, **native_runtime, **observations}
            if route["role"] == "reference":
                runtime = {
                    **sdk_runtime,
                    **observations,
                    "reference_versions": reference_versions,
                    "reference_kind": REFERENCE_KINDS.get(
                        method, "repo_authored_control"
                    ),
                }
            elif host == "nirs4all-core-python":
                runtime = {
                    **native_runtime,
                    **observations,
                    "sdk": "nirs4all-core",
                    "sdk_version": version("nirs4all-core"),
                }
            runtime |= {"reference_profile": profile, "elapsed_ms": elapsed_ms}
            runs[route["id"]] = {"outputs": outputs, "runtime": runtime}
        r_routes = [r for r in routes if r["recipe"]["language"] == "r"]
        if r_routes:
            result = run_r(settings["r"], inputs, r_routes)
            for route, run in zip(r_routes, result["runs"], strict=True):
                runs[route["id"]] = {
                    "outputs": run["outputs"],
                    "runtime": {
                        **run["runtime"],
                        **settings["r"]["provenance"],
                        "observations": run["observations"],
                    },
                }
        records, comparisons = [], []
        owner = runs["python-sdk-methods"]
        for route in routes:
            run = runs[route["id"]]
            audit = leakage_audit(method, inputs, run["outputs"])
            observations = run["runtime"].get("observations", {})
            if route["id"] == "r-sdk-dag-cv":
                oof = observations["oof_sample_ids"]
                audit["dag_oof_covers_cohort"] = (
                    sorted(oof) == sorted(inputs["fit"]["sample_ids"])
                    and observations["oof_finite"]
                    and observations["fit_cv_result_count"] == len(run["outputs"])
                )
                audit["passed"] = audit["passed"] and audit["dag_oof_covers_cohort"]
            run["runtime"]["leakage_audit"] = audit
            records.append(
                {
                    "id": route["id"],
                    "mode": "in-n4a",
                    "role": route["role"],
                    "recipe": route["recipe"],
                    "outputs": run["outputs"],
                    "runtime": run["runtime"],
                    "metrics": {"elapsed_ms": run["runtime"].get("elapsed_ms")},
                }
            )
            if route["id"] != "python-sdk-methods":
                comparisons.append(comparison(route, owner, run))
        rows.append(
            {
                "id": scenario,
                "inputs": inputs,
                "runs": records,
                "comparisons": comparisons,
            }
        )
    return {"method_id": f"splitters.{method}", "cases": rows}


def r_settings(args: argparse.Namespace) -> dict:
    env = os.environ | {
        "LD_PRELOAD": str(args.native_library),
        "R_LIBS": args.r_libs,
        "N4M_QUALIFICATION_R_NATIVE_LIBRARY": str(args.native_library),
    }
    provenance = {
        "r_sdk_revision": args.r_sdk_revision,
        "r_libs": args.r_libs,
        "r_driver_sha256": hashlib.sha256(DRIVER.read_bytes()).hexdigest(),
    }
    if args.dag_cli:
        env["N4M_QUALIFICATION_DAG_CLI"] = str(args.dag_cli)
        provenance.update(
            dag_ml_cli_version=subprocess.check_output([str(args.dag_cli), "--version"], text=True).strip(),
            dag_ml_cli_sha256=hashlib.sha256(args.dag_cli.read_bytes()).hexdigest(),
        )
    return {
        "rscript": args.rscript,
        "env": env,
        "provenance": provenance,
    }


def measure_multiresponse(record, method, settings):
    """Reexecute the archived fold design through the R SDK native splitter."""
    inputs = record["dataset"]
    route = r_native_route(method, record["recipe"]["pipeline"][0]["params"])
    (run,) = run_r(settings, inputs, [route])["runs"]
    runtime = run["runtime"]
    if runtime["native_sha256"] != record["run"]["runtime"]["native_library_sha256"]:
        raise ValueError(f"{method}: R SDK and Python archive used different native libraries")
    audit = leakage_audit(method, inputs, run["outputs"])
    if not audit["passed"]:
        raise ValueError(f"{method}: R split failed the sample and group leakage audit")
    row = comparison(route, record["result"], run)
    observed = {"id": route["id"], "role": route["role"], "mode": "in-n4a", "recipe": route["recipe"],
                "runtime": {**runtime, **settings["provenance"], "leakage_audit": audit,
                            "input_archive_sha256": record["sha256"]},
                "outputs": run["outputs"]}
    return observed, row


def extend_multiresponse(args):
    """Attach the new R routes while retaining the sealed Python operands and CPU receipts."""
    root = args.preview.resolve()
    if args.out.exists() or args.out.resolve().is_relative_to(root):
        raise ValueError("The output must be a new directory outside the source preview")
    index = json.loads((root / "index.json").read_bytes())
    settings = r_settings(args)
    count = failures = 0
    with TemporaryDirectory(prefix="r-multiresponse-splits-", dir=args.out.parent) as temp:
        work = Path(temp)
        stage = work / "preview"
        shutil.copytree(root, stage, copy_function=os.link if root.stat().st_dev == work.stat().st_dev else shutil.copy2)
        for method in sorted(MULTIRESPONSE_METHODS.intersection(args.method or MULTIRESPONSE_METHODS)):
            identifier = f"splitters.{method}"
            entry = index[identifier]
            scenarios = {scenario["id"]: scenario for scenario in entry["scenarios"]}
            for case in entry["cases"]:
                if any(row.get("bindingRoute") == "r" for row in scenarios[case["id"]]["variants"]):
                    continue
                portable = root / case["native"]
                record = read_archive(portable, args.core_sdk, args.node)
                with ZipFile(portable) as archive:
                    data = archive.read("dataset.json")
                if hashlib.sha256(data).hexdigest() != record["datasetSha256"]:
                    raise ValueError(f"{portable}: input bytes differ from the sealed dataset")
                record["dataset"] = json.loads(data)
                if len(record["dataset"]["fit"]["y"][0]) < 2:
                    continue
                run, check = measure_multiresponse(record, method, settings)
                case_id = path_key(case["id"])
                sealed = work / "r-case"
                collect({"method_id": identifier, "cases": [
                    {"id": case_id, "inputs": record["dataset"], "runs": [run]}
                ]}, "test", sealed, args.core_sdk, args.node)
                filename = f"{run['id']}.n4a"
                generated = sealed / case_id / filename
                receipt_path = stage / case["matchedReceipt"]
                receipt = json.loads(receipt_path.read_bytes())
                original = receipt["case"]
                if original["id"] != case_id or receipt["type"] != "folds":
                    raise ValueError(f"{identifier}/{case_id}: expected the matched fold receipt")
                shutil.copyfile(generated, receipt_path.parent / filename)
                original["runs"].append({"id": run["id"], "mode": run["mode"], "role": run["role"],
                                         "runtime": run["runtime"], "archive": f"{case_id}/{filename}"})
                original["comparisons"].append(check)
                verified = verify_fold_case(stage / identifier, identifier, original, args.core_sdk, args.node)
                scenario, projected = project_fold_case(verified, identifier, case_id)
                scenarios[case_id]["variants"] = scenario["variants"]
                case["variantArchives"] = projected["variantArchives"]
                temporary = receipt_path.with_suffix(".tmp")
                write_json(temporary, receipt)
                temporary.replace(receipt_path)
                shutil.rmtree(sealed)
                count += 1
                failures += not check["passed"]
        write_json(stage / "index.tmp", index)
        (stage / "index.tmp").replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"r_multiresponse_splits": count, "failed": failures}))
    return int(not count or failures > 0)


def replay(archives: list[Path], args: argparse.Namespace) -> int:
    settings = r_settings(args)
    report = []
    for archive in archives:
        archived = read_archive(archive, args.core_sdk, args.node)
        route = {"id": archive.stem, "recipe": archived["recipe"]}
        if route["recipe"].get("profile") != PROFILE:
            raise ValueError("Unsupported splitter cohort recipe")
        if route["recipe"]["language"] == "r":
            fresh = run_r(settings, archived["dataset"], [route])["runs"][0]["outputs"]
        else:
            fresh, _, _ = execute(
                route, archived["run"]["scenario"], archived["dataset"]
            )
        outcome = compare_fold_outputs(fresh, archived["result"]["outputs"])
        report.append(
            {
                "archive": str(archive),
                "exact_replay": outcome["order_differences"] == 0,
                **outcome,
            }
        )
    print(json.dumps(report, indent=2))
    return int(not all(item["exact_replay"] for item in report))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--rscript", required=True)
    parser.add_argument(
        "--r-libs", required=True, help="R library path with nirs4all, n4m, dagml"
    )
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--native-library", required=True, type=Path)
    parser.add_argument("--dag-cli", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", type=Path, help="Extend the sealed preview with native R multiresponse SPXY runs")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.preview:
        if args.out is None or args.replay:
            parser.error("--preview requires a new --out directory")
        return extend_multiresponse(args)
    if args.dag_cli is None:
        parser.error("--dag-cli is required for the full cohort and DAG replay")
    if args.replay:
        return replay(args.replay, args)
    if args.out is None:
        parser.error("--out is required for new experiments")
    library = Path(os.environ["N4M_LIB_PATH"]).resolve()
    if library != args.native_library.resolve():
        parser.error("N4M_LIB_PATH and --native-library must name the same library")
    settings = {"library": library, "r": r_settings(args)}
    args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for method in args.method or sorted(METHODS):
        results = experiment(method, settings)
        collect(results, "test", args.out / method, args.core_sdk, args.node)
        failed += sum(
            not comparison["passed"]
            for row in results["cases"]
            for comparison in row["comparisons"]
        ) + sum(
            not run["runtime"]["leakage_audit"]["passed"]
            for row in results["cases"]
            for run in row["runs"]
        )
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
