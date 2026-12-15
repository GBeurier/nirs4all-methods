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

``--host`` adds the direct Methods binding routes of ``splitter_host_routes`` (JS/WASM,
Octave, Rust linked and dynamic) on the same cohort. They call the binding's own splitter
entry point and run no SDK, so they are recorded with the execution mode ``out-n4a``
and keep their outputs inline in the comparison index, never as ``in-n4a`` archives.
``--no-r`` leaves out the R SDK routes, ``--replay-index`` reruns the direct routes of a
finished run in fresh processes from its sealed owner archives, and ``--negative-control``
moves one fold-defining parameter in the hosts' request only, which no host may survive.
The release staging (``verify_fold_case``) accepts only sealed SDK runs: it rejects an
index that carries direct routes with ``every fold route must be a sealed SDK run``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding import splitter_host_routes as direct
from benchmarks.cross_binding.fold_host_evidence import FOLD_METHODS, leakage_audit
from benchmarks.cross_binding.matched_typed_evidence import (
    fold_comparison as comparison,
)
from benchmarks.cross_binding.matched_typed_evidence import (
    project_fold_case,
    verify_fold_case,
)
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_fold_outputs,
    path_key,
    read_archive,
    read_archives,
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
    has_external_reference,
    sdk_split,
    split_cases,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

PROFILE = "sdk-fold-membership-v1"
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
    "strategy": {"uniform": 0, "quantile": 1, "kmeans": 2},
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
        "language": {"nirs4all-r-sdk": "r", **direct.LANGUAGES}.get(node["host"], "python"),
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


def plan_routes(
    method: str, case: Case, *, r: bool = True, direct_routes=()
) -> list[dict]:
    """Return every route eligible for this case, owner Python SDK run first.

    ``r=False`` leaves out the R SDK routes. ``direct_routes`` appends the Methods binding routes
    of ``splitter_host_routes``, which are direct binding calls and never SDK pipelines.
    """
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
    if not has_external_reference(method, case):
        # No external reference for this cell: the Methods routes only.
        routes = [route for route in routes if route["role"] != "reference"]
    hosts = [direct.plan_route(route, method, case.params) for route in direct_routes]
    multiresponse = case.y is not None and case.y.shape[1] > 1
    r_route = r_native_route(method, case.params)
    if multiresponse:
        extra = [r_route] if r and method in MULTIRESPONSE_METHODS else []
        return [*routes, *extra, *hosts]
    r_node = r_route["node"]
    if r:
        routes.append(r_route)
    if r and method in FOLD_METHODS:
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
            if host == "nirs4all-r-sdk" and not r:
                continue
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
    return [*routes, *hosts]


def ranks(ids: list[str], train: list[str], test: list[str]) -> list[int]:
    """Signed host-order ranks: positive training, negative validation."""
    if len(train) + len(test) != len(ids) or set(train) | set(test) != set(ids):
        raise ValueError("The host did not partition the fit cohort")
    order = {sample: rank for rank, sample in enumerate(train, start=1)}
    order.update({sample: -rank for rank, sample in enumerate(test, start=1)})
    return [order[sample] for sample in ids]


def host_output(ids: list[str], folds: list[dict]) -> list[dict]:
    """Fold outputs of a binding that reports row indices (a lone index is a JSON scalar)."""

    def rows(value) -> list[str]:
        values = [value] if isinstance(value, (int, float)) else (value or [])
        return [ids[int(row)] for row in values]

    return [
        {
            "name": f"fold-{index}",
            "input_partition": "fit",
            "sample_ids": ids,
            "values": ranks(ids, rows(fold["train"]), rows(fold["test"])),
        }
        for index, fold in enumerate(folds)
    ]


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
    rows, refusals = [], []
    hosts = settings.get("hosts")
    direct_routes = direct.routes_of(hosts["families"]) if hosts else []
    for case in cohort_cases(method):
        scenario = case.label.replace("/", "-")
        if settings.get("cases") and f"splitters.{method}/{scenario}" not in settings["cases"]:
            continue
        inputs = case_inputs(case)
        routes = [
            {**route, "recipe": recipe(route["node"])}
            for route in plan_routes(
                method, case, r=settings.get("r") is not None, direct_routes=direct_routes
            )
        ]
        runs = {}
        for route in routes:
            host = route["recipe"]["pipeline"][0]["host"]
            if host == "nirs4all-r-sdk" or host in direct.LANGUAGES:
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
        host_routes = [route["id"] for route in routes if route["id"] in direct.ROUTES]
        if host_routes:
            work = hosts["work"] / path_key(method) / path_key(scenario)
            outcomes = direct.run_case(
                hosts, work, scenario, method, inputs, case.params, host_routes
            )
            for route_id, outcome in outcomes.items():
                try:
                    if outcome["status"] == "ok":
                        runs[route_id] = {
                            "outputs": host_output(
                                inputs["fit"]["sample_ids"], outcome["folds"]
                            ),
                            "runtime": {
                                **outcome["runtime"],
                                "elapsed_ms": outcome["elapsed_ms"],
                            },
                        }
                        continue
                    kind, reason = outcome["kind"], outcome["reason"]
                except (ValueError, IndexError, KeyError, TypeError) as error:
                    kind, reason = "FoldContract", f"{type(error).__name__}: {error}"
                refusals.append(
                    {
                        "case": f"splitters.{method}/{scenario}",
                        "route": route_id,
                        "kind": kind,
                        "reason": " ".join(str(reason).split()),
                    }
                )
        records, comparisons = [], []
        owner = runs["python-sdk-methods"]
        for route in routes:
            if route["id"] not in runs:
                continue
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
                    "mode": route.get("mode", "in-n4a"),
                    "role": route["role"],
                    "recipe": route["recipe"],
                    "outputs": run["outputs"],
                    "runtime": run["runtime"],
                    "metrics": {"elapsed_ms": run["runtime"].get("elapsed_ms")},
                }
            )
            if route["id"] != "python-sdk-methods":
                control = bool(hosts and hosts.get("negative_control"))
                comparisons.append(compare_route(route, owner, run, tolerate=control))
        rows.append(
            {
                "id": scenario,
                "inputs": inputs,
                "runs": records,
                "comparisons": comparisons,
            }
        )
    return {"method_id": f"splitters.{method}", "cases": rows, "refusals": refusals}


def compare_route(route: dict, owner: dict, run: dict, *, tolerate: bool = False) -> dict:
    try:
        return comparison(route, owner, run)
    except ValueError as error:
        if not tolerate:
            raise
        # A negative control may change the fold count: its folds cannot be accepted.
        return {"name": None, "route": route["id"], "order_required": True,
                "passed": False, "error": str(error)}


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


def attach_fold_run(stage: Path, identifier: str, case: dict, scenario: dict, run: dict, check: dict,
                    inputs: dict, work: Path, sdk: Path, node: str) -> None:
    """Seal one more SDK route of a staged fold case and project the case again from its archives.

    ``run`` is a sealed-run record (``id``, ``mode``, ``role``, ``recipe``, ``outputs``, ``runtime``) on the
    case's own inputs and ``check`` its recorded comparison with the owner. The staged owner, reference and
    earlier routes stay byte for byte; the receipt, the scenario's variants and the case's archive links are
    the only things that change, and ``verify_fold_case`` recomputes every comparison from the archives first.
    """
    case_id = path_key(case["id"])
    sealed = work / "sealed-run"
    collect({"method_id": identifier, "cases": [{"id": case_id, "inputs": inputs, "runs": [run]}]},
            "test", sealed, sdk, node)
    filename = f"{run['id']}.n4a"
    row = {"id": run["id"], "mode": run["mode"], "role": run["role"], "runtime": run["runtime"],
           "archive": f"{case_id}/{filename}"}
    attach_fold_rows(stage, identifier, case, scenario, [(row, check, sealed / case_id / filename)], sdk, node)
    shutil.rmtree(sealed)


def attach_fold_rows(stage: Path, identifier: str, case: dict, scenario: dict,
                     additions: list[tuple[dict, dict, Path]], sdk: Path, node: str) -> None:
    """Attach sealed SDK routes to a staged fold case, keeping each archive byte for byte.

    Each addition is the receipt's run row of the route, its recorded comparison with the owner and the sealed
    archive. Only the receipt, the scenario's variants and the case's archive links change; ``verify_fold_case``
    reopens every archive of the case and recomputes every comparison and host audit before the receipt is written.
    """
    case_id = path_key(case["id"])
    receipt_path = stage / case["matchedReceipt"]
    receipt = json.loads(receipt_path.read_bytes())
    original = receipt["case"]
    if original["id"] != case_id or receipt["type"] != "folds":
        raise ValueError(f"{identifier}/{case_id}: expected the matched fold receipt")
    attached = {row["id"] for row in original["runs"]}
    for row, _, _ in additions:
        if row["id"] in attached:
            raise ValueError(f"{identifier}/{case_id}: route {row['id']} is already attached")
        if row["archive"] != f"{case_id}/{row['id']}.n4a":
            raise ValueError(f"{identifier}/{case_id}: {row['id']} must be sealed as <case>/<route>.n4a")
        attached.add(row["id"])
    with ExitStack() as rollback:
        for row, check, archive in additions:
            target = receipt_path.parent / f"{row['id']}.n4a"
            with archive.open("rb") as source, target.open("xb") as destination:
                rollback.callback(target.unlink, missing_ok=True)
                shutil.copyfileobj(source, destination)
            original["runs"].append(row)
            original["comparisons"].append(check)
        verified = verify_fold_case(stage / identifier, identifier, original, sdk, node)
        projected_scenario, projected = project_fold_case(verified, identifier, case_id)
        temporary = receipt_path.with_suffix(".tmp")
        rollback.callback(temporary.unlink, missing_ok=True)
        write_json(temporary, receipt)
        temporary.replace(receipt_path)
        rollback.pop_all()
    scenario["variants"] = projected_scenario["variants"]
    case["variantArchives"] = projected["variantArchives"]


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
                attach_fold_run(stage, identifier, case, scenarios[case["id"]], run, check,
                                record["dataset"], work, args.core_sdk, args.node)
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


def host_settings(args: argparse.Namespace, library: Path) -> dict | None:
    """Settings of the direct Methods binding hosts selected with ``--host``; None when none is."""
    if not args.host:
        return None
    families = list(direct.FAMILIES) if "all" in args.host else args.host
    needed = {
        "js-wasm": ("wasm_package",),
        "octave": ("octave_home", "octave_package"),
        "rust-linked": ("rust_linked",),
        "rust-dynamic": ("rust_dynamic",),
    }
    missing = [
        "--" + name.replace("_", "-")
        for family in families
        for name in needed[family]
        if getattr(args, name) is None
    ]
    if missing:
        raise SystemExit(f"The selected hosts need {', '.join(missing)}")
    sha = hashlib.sha256(library.read_bytes()).hexdigest()
    return {
        "families": families,
        "library": library,
        "library_sha256": sha,
        "revision": runtime_versions(library)[0]["library_revision"],
        "node": args.node,
        "wasm_package": args.wasm_package,
        "octave_home": args.octave_home,
        "octave_package": args.octave_package,
        "rust_linked": args.rust_linked,
        "rust_dynamic": args.rust_dynamic,
        "timeout": args.host_timeout,
        "expect_wasm_sha256": args.expect_wasm_sha256,
        "negative_control": args.negative_control,
        "work": args.out / "work",
    }


def replay_direct(indexes: list[Path], args: argparse.Namespace, hosts: dict) -> int:
    """Rerun the direct routes of finished runs in fresh host processes.

    The fit cohort and parameters come from the Core-sealed owner archive of each case, not from
    the earlier run's memory. Every fresh fold must equal the sealed owner result and, value for
    value, the outputs the earlier run recorded for that route.
    """
    cases = []
    for path in indexes:
        index = json.loads(path.read_bytes())
        method = index["method_id"].removeprefix("splitters.")
        cases += [(path, method, case["id"], {row["id"]: row for row in case["runs"]})
                  for case in index["cases"]]
    owners = read_archives(
        [path.parent / rows["python-sdk-methods"]["archive"] for path, _, _, rows in cases],
        args.core_sdk,
        args.node,
    )
    report = []
    for (path, method, scenario, rows), owner in zip(cases, owners, strict=True):
        recorded = {
            route: row
            for route, row in rows.items()
            if route in direct.ROUTES and direct.ROUTES[route][0] in hosts["families"]
        }
        for route, row in recorded.items():
            if row["mode"] != direct.MODE:
                raise ValueError(f"{scenario}/{route}: a direct binding route is not {direct.MODE}")
            if row["runtime"]["native_library_sha256"] != hosts["library_sha256"]:
                raise ValueError(f"{scenario}/{route}: recorded on another libn4m than this one")
        if not recorded:
            continue
        step = owner["recipe"]["pipeline"][0]
        fresh = direct.run_case(
            hosts, hosts["work"] / method / scenario, scenario, method, owner["dataset"],
            step["params"], list(recorded),
        )
        ids = owner["dataset"]["fit"]["sample_ids"]
        for route, row in recorded.items():
            entry = {"index": str(path), "case": f"splitters.{method}/{scenario}", "route": route}
            if fresh[route]["status"] != "ok":
                report.append({**entry, "exact_replay": False, "reason": fresh[route]["reason"]})
                continue
            outputs = host_output(ids, fresh[route]["folds"])
            outcome = compare_fold_outputs(outputs, owner["result"]["outputs"])
            identical = [o["values"] for o in outputs] == [o["values"] for o in row["outputs"]]
            report.append({**entry, **outcome,
                           "exact_replay": outcome["order_differences"] == 0 and identical,
                           "recorded_identical": identical})
    print(json.dumps(report, indent=2))
    return int(not report or not all(item["exact_replay"] for item in report))


def write_tsv(path: Path, tag: str, columns: tuple, rows: list[dict]) -> None:
    """Grep-able rows: every line starts with ``tag``."""
    lines = ["\t".join(("tag", *columns))]
    lines += ["\t".join((tag, *(str(row[name]) for name in columns))) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize(results: list[dict], probes: list[dict]) -> dict:
    totals = Counter()
    for result in results:
        for row in result["cases"]:
            for run in row["runs"]:
                audit = "pass" if run["runtime"]["leakage_audit"]["passed"] else "fail"
                totals[f"{run['id']}:leakage-audit-{audit}"] += 1
            for check in row["comparisons"]:
                totals[f"{check['route']}:{'pass' if check['passed'] else 'fail'}"] += 1
                totals[f"{check['route']}:order_differences"] += check.get("order_differences") or 0
        for refusal in result["refusals"]:
            totals[f"{refusal['route']}:refused"] += 1
    return {
        "totals": dict(sorted(totals.items())),
        "refusals": sum(len(result["refusals"]) for result in results),
        "probes": {"total": len(probes),
                   "unexpected_acceptance": sum(row["outcome"] != "refused" for row in probes)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--rscript")
    parser.add_argument(
        "--r-libs", help="R library path with nirs4all, n4m, dagml"
    )
    parser.add_argument("--r-sdk-revision")
    parser.add_argument("--no-r", action="store_true", help="Leave out every R SDK route")
    parser.add_argument("--native-library", required=True, type=Path)
    parser.add_argument("--dag-cli", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preview", type=Path, help="Extend the sealed preview with native R multiresponse SPXY runs")
    parser.add_argument("--method", choices=METHODS, action="append")
    parser.add_argument("--case", action="append", help="Only this splitters.<method>/<scenario>")
    parser.add_argument("--replay", type=Path, action="append")
    direct_group = parser.add_argument_group("direct Methods binding routes (mode out-n4a)")
    direct_group.add_argument(
        "--host", action="append", choices=[*direct.FAMILIES, "all"]
    )
    direct_group.add_argument("--wasm-package", type=Path, help="Methods npm dist directory")
    direct_group.add_argument("--octave-home", type=Path)
    direct_group.add_argument("--octave-package", type=Path)
    direct_group.add_argument("--rust-linked", type=Path)
    direct_group.add_argument("--rust-dynamic", type=Path)
    direct_group.add_argument("--host-timeout", type=int, default=3600)
    direct_group.add_argument("--expect-library-sha256")
    direct_group.add_argument("--expect-wasm-sha256")
    direct_group.add_argument(
        "--replay-index", type=Path, action="append",
        help="comparison-index.json of a finished run: rerun its direct routes from the sealed archives",
    )
    direct_group.add_argument(
        "--negative-control", action="store_true",
        help="Move one fold-defining parameter in the hosts' request only: no host may then match",
    )
    args = parser.parse_args()
    uses_r = not args.no_r
    if uses_r and not (args.rscript and args.r_libs and args.r_sdk_revision):
        parser.error("--rscript, --r-libs and --r-sdk-revision are required unless --no-r")
    if args.preview:
        if args.out is None or args.replay or not uses_r:
            parser.error("--preview requires R and a new --out directory")
        return extend_multiresponse(args)
    if uses_r and args.dag_cli is None:
        parser.error("--dag-cli is required for the full cohort and DAG replay")
    if args.replay:
        if not uses_r:
            parser.error("--replay reruns archived SDK routes and needs R")
        return replay(args.replay, args)
    if args.out is None:
        parser.error("--out is required for new experiments")
    library = Path(os.environ["N4M_LIB_PATH"]).resolve()
    if library != args.native_library.resolve():
        parser.error("N4M_LIB_PATH and --native-library must name the same library")
    if args.expect_library_sha256 and (
        hashlib.sha256(library.read_bytes()).hexdigest() != args.expect_library_sha256
    ):
        parser.error("N4M_LIB_PATH is not the expected candidate library")
    hosts = host_settings(args, library)
    if args.replay_index:
        if hosts is None or args.out.exists():
            parser.error("--replay-index needs --host and a new --out directory")
        return replay_direct(args.replay_index, args, hosts)
    settings = {
        "library": library,
        "r": r_settings(args) if uses_r else None,
        "hosts": hosts,
        "cases": set(args.case) if args.case else None,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for method in args.method or sorted(METHODS):
        result = experiment(method, settings)
        if result["cases"]:
            collect(result, "test", args.out / method, args.core_sdk, args.node)
            results.append(result)
    probes = direct.probe(hosts, hosts["work"], hosts["families"]) if hosts else []
    summary = summarize(results, probes)
    if hosts:
        refusals = [row for result in results for row in result["refusals"]]
        write_tsv(args.out / "refusals.tsv", "REFUSAL", ("route", "case", "kind", "reason"), refusals)
        write_tsv(args.out / "probes.tsv", "PROBE", ("outcome", "route", "probe", "kind", "reason"), probes)
        runtimes = {}
        for result in results:
            for row in result["cases"]:
                for run in row["runs"]:
                    if run["mode"] == direct.MODE:
                        runtimes.setdefault(direct.ROUTES[run["id"]][0], run["runtime"])
        write_json(args.out / "summary.json", {
            "profile": PROFILE, "native_library": str(library),
            "native_library_sha256": hosts["library_sha256"], "negative_control": args.negative_control,
            "host_runtimes": runtimes, **summary,
        })
    print(json.dumps(summary, indent=2))
    checks = [c for result in results for row in result["cases"] for c in row["comparisons"]]
    if args.negative_control:
        # The control worked only if no perturbed host fold was accepted as matching the owner.
        return int(any(c["passed"] for c in checks if c["route"] in direct.ROUTES))
    failed = sum(not check["passed"] for check in checks) + sum(
        not run["runtime"]["leakage_audit"]["passed"]
        for result in results for row in result["cases"] for run in row["runs"]
    )
    return int(failed > 0 or summary["probes"]["unexpected_acceptance"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
