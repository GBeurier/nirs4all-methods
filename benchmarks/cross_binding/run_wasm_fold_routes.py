# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Attach the Core JS/WASM SDK fold routes to the staged splitter cohort.

The staged ``splitters.*`` cases hold the owner Python SDK run, its independent reference and the R SDK
routes. Core's JS/WASM SDK runs the same Methods splitter inside its own pipelines on the owner's sealed
inputs (``qualification_drivers/core_wasm_folds.mjs``, one fresh process per execution profile):

* ``core-wasm-dag-cv`` (owner folds > 1): ``runBrowserPipeline`` signs the Methods folds in DAG-ML, runs CV,
  out-of-fold selection and refit, and replays the exported package without a fit.
* ``core-wasm-dag-holdout`` (one owner fold): DAG-ML cannot cross-validate one fold, so ``runBrowserHoldout``
  scores one fixed candidate on the held-out rows through its single resampled holdout bank, refits on the
  training rows only and replays the package on the held-out rows without a fit.

The recorded outputs are the folds the execution itself signed, not the owner's. They are compared with the
owner in order by the cohort's own ``fold_comparison``, audited by its ``leakage_audit``, sealed by
``collect`` in a results-only ``.n4a`` and attached with ``attach_fold_run``, which recomputes every staged
comparison from the archives. A refused case is reported with the owner's words and attaches nothing.

``attach`` writes a new staged slice of the selected ``splitters.*`` methods, ``replay`` reruns every attached
route in a fresh process from its sealed archive alone, and ``control`` moves one fold-defining parameter in
the Core request only, which no route may survive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_typed_evidence import fold_comparison
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_fold_outputs,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualification_fixture_inventory import read_record
from benchmarks.cross_binding.run_splitter_cohort import (
    PROFILE,
    attach_fold_run,
    leakage_audit,
    ranks,
    write_tsv,
)
from benchmarks.cross_binding.run_splitter_cohort import (
    recipe as cohort_recipe,
)
from benchmarks.cross_binding.run_splitter_qualification import (
    GROUPED_METHODS,
    METHODS,
    X_ONLY_METHODS,
)
from benchmarks.cross_binding.stage_spectral_sdk_preview import verify_staged_matched

DRIVER = Path(__file__).with_name("qualification_drivers") / "core_wasm_folds.mjs"
REQUEST_SCHEMA = "n4m.core-wasm-folds-request.v1"
SEED = 91
STEPS = [
    {"method_id": "preprocessing.scaling.standard_scale", "role": "transformer", "params": {}},
    {"method_id": "models.regularized.ridge", "role": "regressor", "params": {}},
]
# CV ranks two ridge penalties; the one-fold holdout bank scores exactly one fixed candidate.
PIPELINES = {
    "cv": {"steps": STEPS, "candidates": [{"alpha": 0.1}, {"alpha": 1}]},
    "holdout": {"steps": STEPS, "candidates": [{"alpha": 1}]},
}
ROUTES = {
    "cv": {"id": "core-wasm-dag-cv", "workflow": "browser_cv_refit_replay", "entrypoint": "runBrowserPipeline"},
    "holdout": {"id": "core-wasm-dag-holdout", "workflow": "browser_holdout_refit_replay",
                "entrypoint": "runBrowserHoldout"},
}
ROUTE_IDS = {route["id"] for route in ROUTES.values()}
# The module identities every sealed route records; a replay must load the same bytes.
IDENTITY_KEYS = (
    "coreSdkModuleSha256", "coreWasmModuleSha256", "coreWasmSha256", "methodsModuleSha256", "methodsWasmSha256",
    "dagWasmSha256", "dagControllerSha256", "dagEstimatorControllerSha256", "ioModuleSha256",
)
RUNTIME_PATHS = ("core", "methods_dist", "io", "dag", "estimator_adapter", "pipeline_steps_adapter")
ARCHIVE_CHUNK = 16


def harness_revision() -> dict:
    """The revision of this harness and whether its checkout was clean when the route ran."""
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(Path(__file__).parent), *args], text=True).strip()

    return {"qualification_git_commit": git("rev-parse", "HEAD"),
            "qualification_source_dirty": bool(git("status", "--porcelain", "--", "."))}


def profile_of(outputs: list[dict]) -> str:
    """The execution profile follows the owner's fold design: DAG-ML cross-validates two folds or more."""
    return "cv" if len(outputs) > 1 else "holdout"


# Data Twinning (`split_splitter`) quantizes `test_size` through the integer r = round(1 / test_size): 0.4 and 0.5 both
# give r = 2, so a +0.1 move there is an inert request that no comparator could tell from the original.
QUANTIZED_TEST_SIZE = frozenset({"splitters.split_splitter"})


def perturbed(params: dict, method_id: str = "") -> dict:
    """Negative control: move one fold-defining parameter of the Core request only."""
    if "n_splits" in params:
        return {**params, "n_splits": params["n_splits"] + 1}
    if "test_size" in params:
        size = params["test_size"]
        if method_id in QUANTIZED_TEST_SIZE:
            return {**params, "test_size": size / 2}
        return {**params, "test_size": size - 0.1 if size > 0.5 else size + 0.1}
    raise ValueError("no fold-defining parameter to perturb")


def read_cases(preview: Path, index: dict, methods: list[str], wanted: set[str] | None, core_sdk: Path, node: str):
    """Owner archive records of the selected staged cases, with the inputs read from the sealed bytes."""
    cases = []
    for identifier in methods:
        entry = index[identifier]
        chosen = [case for case in entry["cases"] if not wanted or f"{identifier}/{case['id']}" in wanted]
        for start in range(0, len(chosen), ARCHIVE_CHUNK):
            part = chosen[start:start + ARCHIVE_CHUNK]
            records = read_archives([preview / case["native"] for case in part], core_sdk, node)
            for case, record in zip(part, records, strict=True):
                with ZipFile(preview / case["native"]) as archive:
                    data = archive.read("dataset.json")
                if hashlib.sha256(data).hexdigest() != record["datasetSha256"]:
                    raise ValueError(f"{case['native']}: input bytes differ from the sealed dataset")
                cases.append((identifier, case, {**record, "dataset": json.loads(data)}))
    return cases


def driver_case(identifier: str, profile: str, dataset: dict, method: str, params: dict) -> dict:
    return {"id": identifier, "profile": profile, "dataset": dataset,
            "splitter": {"method_id": f"splitters.{method}", "params": params}}


def run_driver(settings: dict, work: Path, name: str, cases: list[dict], pipelines: dict) -> dict:
    """One fresh Core process over the cases; its module identity must be the pinned one."""
    work.mkdir(parents=True, exist_ok=True)
    request, out = work / f"{name}.request.json", work / f"{name}.result.json"
    write_json(request, {"schema": REQUEST_SCHEMA, "seed": SEED, "runtime": settings["runtime"],
                         "pipelines": pipelines, "cases": cases})
    started = perf_counter()
    done = subprocess.run([settings["wasm_node"], str(DRIVER), str(request), str(out)], capture_output=True,
                          text=True, timeout=settings["timeout"], check=False)
    (work / f"{name}.log").write_text(f"--- stdout ---\n{done.stdout}\n--- stderr ---\n{done.stderr}\n"
                                      f"--- exit {done.returncode} after {perf_counter() - started:.1f} s ---\n")
    if done.returncode or not out.exists():
        raise RuntimeError(f"Core driver {name} failed: {' '.join(done.stderr.split())[-400:]}")
    payload = json.loads(out.read_text())
    wrong = {key: payload["runtime"].get(key) for key, expected in settings["expect"].items()
             if payload["runtime"].get(key) != expected}
    if wrong:
        raise ValueError(f"The Core runtime is not the pinned one: {wrong}")
    if [row["id"] for row in payload["cases"]] != [row["id"] for row in cases]:
        raise ValueError("The Core driver returned different cases")
    return payload


def route_node(profile: str, method: str, owner_step: dict) -> dict:
    return {"host": "nirs4all-core-wasm", "method": method, "params": owner_step["params"],
            **({"group_by": owner_step["group_by"]} if "group_by" in owner_step else {}),
            "adapter": owner_step["adapter"], "operator": f"nirs4all.{ROUTES[profile]['entrypoint']}",
            "workflow": ROUTES[profile]["workflow"],
            "learner": {"pipeline": PIPELINES[profile], "seed": SEED}}


def sealed_run(settings: dict, profile: str, method: str, owner: dict, measured: dict, identity: dict) -> dict:
    """The record of one measured route: the folds it signed, its recipe, runtime and held-out statistics."""
    inputs, ids = owner["dataset"], owner["dataset"]["fit"]["sample_ids"]
    outputs = [{"name": f"fold-{index}", "input_partition": "fit", "sample_ids": ids,
                "values": ranks(ids, fold["train"], fold["test"])}
               for index, fold in enumerate(measured["folds"])]
    route = ROUTES[profile]
    recipe = {**cohort_recipe(route_node(profile, method, owner["recipe"]["pipeline"][0])), "language": "JavaScript"}
    runtime = {
        "sdk": "nirs4all-core-wasm", "sdk_version": identity["sdk_version"], "sdk_git_commit": settings["core_revision"],
        "entrypoint": route["entrypoint"], "node": identity["node"], "seed": SEED,
        "methods_version": identity["methods_version"], "methods_revision": settings["methods_revision"],
        "abi_version": identity["abi_version"], "dag_ml_version": identity["dag_ml_version"],
        **{key: identity[key] for key in IDENTITY_KEYS},
        **harness_revision(),
        "qualification_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "qualification_driver_sha256": hashlib.sha256(DRIVER.read_bytes()).hexdigest(),
        "observations": measured["observations"], "elapsed_ms": measured["elapsed_ms"],
        **({"sdk_execution": measured["sdk_execution"]} if "sdk_execution" in measured else {}),
    }
    runtime["leakage_audit"] = leakage_audit(method, inputs, outputs)
    return {"id": route["id"], "mode": "in-n4a", "role": "binding", "recipe": recipe, "outputs": outputs,
            "runtime": runtime, "metrics": {"elapsed_ms": measured["elapsed_ms"], "held_out": measured["held_out"]}}


def stage_slice(preview: Path, index: dict, cases: list, out: Path) -> tuple[Path, dict]:
    """Copy the selected cases of a staged preview into a new slice and return it with its index."""
    stage = out / "preview"
    stage.mkdir(parents=True)
    kept: dict[str, set[str]] = {}
    for identifier, case, _ in cases:
        kept.setdefault(identifier, set()).add(case["id"])
        folder = Path(case["native"]).parent
        shutil.copytree(preview / folder, stage / folder)
    sliced = {identifier: {**index[identifier],
                           "scenarios": [row for row in index[identifier]["scenarios"] if row["id"] in ids],
                           "cases": [row for row in index[identifier]["cases"] if row["id"] in ids]}
              for identifier, ids in kept.items()}
    return stage, json.loads(json.dumps(sliced))


def selected_methods(index: dict, args: argparse.Namespace) -> list[str]:
    chosen = sorted(identifier for identifier in index if identifier.startswith("splitters."))
    if args.method:
        chosen = [identifier for identifier in chosen if identifier.removeprefix("splitters.") in args.method]
    if not chosen:
        raise SystemExit("The preview holds no selected splitters.* method")
    return chosen


def measure(settings: dict, work: Path, name: str, cases: list, *, control: bool = False) -> tuple[dict, dict]:
    """Run the cases by execution profile: ({case id: (profile, driver row)}, the Core runtime identity)."""
    measured, identity = {}, None
    for profile in ROUTES:
        batch = [driver_case(f"{identifier}/{case['id']}", profile, record["dataset"], identifier.removeprefix("splitters."),
                             perturbed(step["params"], identifier) if control else step["params"])
                 for identifier, case, record in cases
                 if profile_of(record["result"]["outputs"]) == profile
                 for step in [record["recipe"]["pipeline"][0]]]
        if not batch:
            continue
        payload = run_driver(settings, work, f"{name}-{profile}", batch, PIPELINES)
        identity = identity or payload["runtime"]
        if payload["runtime"] != identity:
            raise ValueError("The two Core processes loaded different modules")
        measured |= {row["id"]: (profile, row) for row in payload["cases"]}
    return measured, identity


def attach(args: argparse.Namespace, settings: dict) -> int:
    preview = args.preview.resolve()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists")
    index = json.loads((preview / "index.json").read_bytes())
    methods = selected_methods(index, args)
    cases = read_cases(preview, index, methods, set(args.case) if args.case else None, args.core_sdk, args.node)
    for identifier, case, record in cases:
        if record["run"]["runtime"]["library_revision"] != settings["methods_revision"]:
            raise ValueError(f"{identifier}/{case['id']}: the owner run used another Methods revision")
    args.out.mkdir(parents=True)
    work = args.out / "work"
    stage, sliced = stage_slice(preview, index, cases, args.out)
    measured, identity = measure(settings, work / "core", "attach", cases)
    scenarios = {identifier: {row["id"]: row for row in entry["scenarios"]} for identifier, entry in sliced.items()}
    staged = {identifier: {row["id"]: row for row in entry["cases"]} for identifier, entry in sliced.items()}
    rows, refusals = [], []
    with TemporaryDirectory(prefix="wasm-fold-seal-", dir=args.out) as temp:
        for identifier, case, record in cases:
            method, label = identifier.removeprefix("splitters."), f"{identifier}/{case['id']}"
            profile, result = measured[label]
            route = ROUTES[profile]["id"]
            if result["status"] != "ok":
                refusals.append({"case": label, "route": route, "kind": "CoreRefusal",
                                 "reason": " ".join(result["reason"].split())})
                continue
            owner = {"outputs": record["result"]["outputs"]}
            try:
                run = sealed_run(settings, profile, method, record, result, identity)
                check = fold_comparison({"id": route, "role": "binding"}, owner, run)
            except ValueError as error:
                refusals.append({"case": label, "route": route, "kind": "FoldContract", "reason": str(error)})
                continue
            attach_fold_run(stage, identifier, staged[identifier][case["id"]], scenarios[identifier][case["id"]],
                            run, check, record["dataset"], Path(temp), args.core_sdk, args.node)
            first = record["dataset"]["fit"]["y"][0]
            rows.append({"case": label, "route": route, "profile": profile,
                         "targets": len(first) if isinstance(first, list) else 1, "folds": len(run["outputs"]), "membership_differences": check["membership_differences"],
                         "order_differences": check["order_differences"], "passed": check["passed"],
                         "leakage_audit": run["runtime"]["leakage_audit"]["passed"]})
    write_json(stage / "index.json", sliced)
    # Every staged case is projected again from its stored receipt and sealed archives.
    for identifier, entry in sliced.items():
        for case in entry["cases"]:
            verify_staged_matched(stage, identifier, case, scenarios[identifier][case["id"]], args.core_sdk, args.node)
    write_tsv(args.out / "refusals.tsv", "REFUSAL", ("route", "case", "kind", "reason"), refusals)
    write_tsv(args.out / "routes.tsv", "ROUTE", ("route", "case", "profile", "targets", "folds",
                                                 "membership_differences", "order_differences", "passed", "leakage_audit"), rows)
    summary = {"profile": PROFILE, "preview": str(preview), "selected_cases": len(cases), "attached": len(rows),
               "refused": len(refusals), "identity": identity,
               "totals": dict(sorted(Counter(f"{row['route']}:{'pass' if row['passed'] else 'fail'}" for row in rows).items())),
               "multi_target": sum(row["targets"] > 1 for row in rows),
               "order_differences": sum(row["order_differences"] for row in rows),
               "membership_differences": sum(row["membership_differences"] for row in rows),
               "leakage_audit_failed": sum(not row["leakage_audit"] for row in rows)}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(bool(refusals) or any(not row["passed"] or not row["leakage_audit"] for row in rows))


def run_fixtures(args: argparse.Namespace, settings: dict) -> int:
    """Compare fresh Core WASM and direct Methods folds on shared fixture inputs."""
    from n4m._ffi import library_path

    from benchmarks.cross_binding.run_transform_qualification import runtime_versions

    library = Path(library_path()).resolve(strict=True)
    native, _ = runtime_versions(library)
    if native["library_revision"] != settings["methods_revision"]:
        raise ValueError("The direct comparator must use the named Methods revision")
    if "methodsWasmSha256" not in settings["expect"]:
        raise ValueError("Pin methodsWasmSha256 when using fixtures from a different build")
    wanted = set(args.case) if args.case else None
    if args.fixtures:
        inventory = json.loads((args.fixtures / "manifest.json").read_bytes())
        originals = []
        methods = selected_methods({case["method"]: None for case in inventory["scenarios"]
                                    if case["operation"] == "folds"}, args)
        for case in inventory["scenarios"]:
            identifier, scenario = case["method"], case["scenario"]
            if case["operation"] != "folds" or identifier not in methods or (
                wanted and f"{identifier}/{scenario}" not in wanted
            ):
                continue
            operand = next(r for r in case["routes"] if r["route"] == "methods")
            originals.append((identifier, {"id": scenario}, {
                "dataset": read_record(args.fixtures, operand["dataset"]), "datasetSha256": operand["dataset"]["sha256"],
                "recipe": read_record(args.fixtures, operand["recipe"]),
            }))
    else:
        preview = args.preview.resolve()
        index = json.loads((preview / "index.json").read_bytes())
        methods = selected_methods(index, args)
        originals = read_cases(preview, index, methods, wanted, args.core_sdk, args.node)
    if not originals:
        raise ValueError("No matching splitter fixtures")
    args.out.mkdir(parents=True)
    records, refusals, outcomes = defaultdict(list), [], []
    host = execution_host()
    standalone = {}
    for identifier, case, record in originals:
        method = identifier.removeprefix("splitters.")
        label = f"{identifier}/{case['id']}"
        data = record["dataset"]
        step = record["recipe"]["pipeline"][0]
        fit = data["fit"]
        ids = fit["sample_ids"]
        groups = np.asarray(fit["groups"]) if method in GROUPED_METHODS else None
        splitter = METHODS[method](**step["params"])
        features = np.asarray(fit["x"])
        targets = None if method in X_ONLY_METHODS else np.asarray(fit["y"])
        started = perf_counter()
        folds = list(splitter.split(features, targets, groups))
        direct_ms = (perf_counter() - started) * 1000
        direct_outputs = [
            {"name": f"fold-{i}", "input_partition": "fit", "sample_ids": ids,
             "values": ranks(ids, [ids[row] for row in train], [ids[row] for row in validation])}
            for i, (train, validation) in enumerate(folds)
        ]
        record["result"] = {"outputs": direct_outputs}
        standalone[label] = {
            "id": "methods-python-direct", "mode": "out-n4a", "role": "binding",
            "recipe": {**record["recipe"], "language": "Python"}, "outputs": direct_outputs,
            "runtime": {**native, "elapsed_ms": direct_ms, "timing_host": host,
                        "timing_scope": "Methods Python splitter call only"},
        }
    measured, identity = measure(settings, args.out / "work", "fixtures", originals)
    for identifier, case, record in originals:
        method = identifier.removeprefix("splitters.")
        label = f"{identifier}/{case['id']}"
        profile, result = measured[label]
        route = ROUTES[profile]["id"]
        if result["status"] != "ok":
            refusals.append({"case": label, "route": route, "reason": result["reason"]})
            continue
        run = sealed_run(settings, profile, method, record, result, identity)
        run["runtime"].update(timing_host=host, fixture_dataset_sha256=record["datasetSha256"],
                              timing_scope="Core WASM pipeline through refit, including fold generation")
        if "sha256" in record:
            run["runtime"]["fixture_archive_sha256"] = record["sha256"]
        direct = standalone[label]
        check = fold_comparison({"id": route, "role": "binding"}, direct, run)
        audit = run["runtime"]["leakage_audit"]
        outcomes.append({"case": label, "route": route, "leakage_audit": audit["passed"], **check})
        records[identifier].append({"id": case["id"], "inputs": record["dataset"], "runs": [run, direct],
                                    "comparisons": [check]})
    for identifier, cases in records.items():
        collect({"method_id": identifier, "cases": cases}, "test",
                args.out / identifier, args.core_sdk, args.node)
    write_json(args.out / "summary.json", {"runtime": identity, "outcomes": outcomes, "refusals": refusals})
    print(f"{len(outcomes)} compared, {len(refusals)} refused")
    return int(bool(refusals) or any(not row["passed"] or not row["leakage_audit"] for row in outcomes))


def attached_archives(preview: Path, index: dict, methods: list[str], wanted: set[str] | None):
    """(method id, case, route id, archive path) of every attached Core route in a staged slice."""
    for identifier in methods:
        for case in index[identifier]["cases"]:
            if wanted and f"{identifier}/{case['id']}" not in wanted:
                continue
            receipt = json.loads((preview / case["matchedReceipt"]).read_bytes())
            for run in receipt["case"]["runs"]:
                if run["id"] in ROUTE_IDS:
                    yield identifier, case, run["id"], preview / identifier / run["archive"]


def replay(args: argparse.Namespace, settings: dict) -> int:
    """Rerun every attached route in a fresh process from its sealed archive alone."""
    preview = args.replay.resolve()
    index = json.loads((preview / "index.json").read_bytes())
    sealed = list(attached_archives(preview, index, selected_methods(index, args), set(args.case) if args.case else None))
    archives = []
    for start in range(0, len(sealed), ARCHIVE_CHUNK):
        archives += read_archives([path for *_, path in sealed[start:start + ARCHIVE_CHUNK]], args.core_sdk, args.node)
    args.out.mkdir(parents=True)
    by_profile = {profile: [] for profile in ROUTES}
    for (identifier, case, route, _), archive in zip(sealed, archives, strict=True):
        step = archive["recipe"]["pipeline"][0]
        profile = next(name for name, spec in ROUTES.items() if spec["id"] == route)
        if step["workflow"] != ROUTES[profile]["workflow"] or step["learner"] != {"pipeline": PIPELINES[profile], "seed": SEED}:
            raise ValueError(f"{identifier}/{case['id']}: archived recipe is not the {route} profile")
        by_profile[profile].append((driver_case(f"{identifier}/{case['id']}", profile, archive["dataset"],
                                                step["method"], step["params"]), archive))
    report = []
    for profile, items in by_profile.items():
        if not items:
            continue
        payload = run_driver(settings, args.out / "core", f"replay-{profile}", [item for item, _ in items], PIPELINES)
        for fresh, (item, archive) in zip(payload["cases"], items, strict=True):
            runtime = archive["run"]["runtime"]
            entry = {"case": item["id"], "route": ROUTES[profile]["id"]}
            if fresh["status"] != "ok":
                report.append({**entry, "exact_replay": False, "reason": fresh["reason"]})
                continue
            ids = archive["dataset"]["fit"]["sample_ids"]
            outputs = [{"name": f"fold-{i}", "input_partition": "fit", "sample_ids": ids,
                        "values": ranks(ids, fold["train"], fold["test"])} for i, fold in enumerate(fresh["folds"])]
            outcome = compare_fold_outputs(outputs, archive["result"]["outputs"])
            checks = {"folds_identical": outputs == archive["result"]["outputs"],
                      "held_out_identical": fresh["held_out"] == archive["result"]["metrics"]["held_out"],
                      "observations_identical": fresh["observations"] == runtime["observations"],
                      "modules_identical": all(payload["runtime"][key] == runtime[key] for key in IDENTITY_KEYS)}
            report.append({**entry, **outcome, **checks,
                           "exact_replay": outcome["order_differences"] == 0 and all(checks.values())})
    write_json(args.out / "replay.json", report)
    print(json.dumps({"replayed": len(report), "exact": sum(row["exact_replay"] for row in report)}, indent=2))
    return int(not report or not all(row["exact_replay"] for row in report))


def control(args: argparse.Namespace, settings: dict) -> int:
    """No Core route may reproduce the owner's folds once a fold-defining parameter moved in its request."""
    preview = args.preview.resolve()
    index = json.loads((preview / "index.json").read_bytes())
    methods = selected_methods(index, args)
    cases = read_cases(preview, index, methods, set(args.case) if args.case else None, args.core_sdk, args.node)
    args.out.mkdir(parents=True)
    measured, _ = measure(settings, args.out / "core", "control", cases, control=True)
    report = []
    for identifier, case, record in cases:
        label = f"{identifier}/{case['id']}"
        profile, result = measured[label]
        entry = {"case": label, "route": ROUTES[profile]["id"], "moved": perturbed(record["recipe"]["pipeline"][0]["params"], identifier)}
        if result["status"] != "ok":
            report.append({**entry, "outcome": "refused", "reason": " ".join(result["reason"].split())[:200]})
            continue
        ids = record["dataset"]["fit"]["sample_ids"]
        try:
            outputs = [{"name": f"fold-{i}", "input_partition": "fit", "sample_ids": ids,
                        "values": ranks(ids, fold["train"], fold["test"])} for i, fold in enumerate(result["folds"])]
            outcome = compare_fold_outputs(outputs, record["result"]["outputs"])
            report.append({**entry, "outcome": "accepted" if outcome["order_differences"] == 0 else "rejected", **outcome})
        except ValueError as error:
            report.append({**entry, "outcome": "rejected", "reason": str(error)})
    write_json(args.out / "control.json", report)
    totals = Counter(row["outcome"] for row in report)
    print(json.dumps(dict(totals), indent=2))
    return int(totals["accepted"] > 0 or not report)


def runtime_settings(args: argparse.Namespace) -> dict:
    expect = {}
    for item in args.expect or ():
        key, separator, value = item.partition("=")
        if not separator or key not in IDENTITY_KEYS:
            raise SystemExit(f"--expect needs KEY=SHA256 with KEY in {', '.join(IDENTITY_KEYS)}")
        expect[key] = value
    return {"wasm_node": args.wasm_node or args.node, "timeout": args.timeout, "expect": expect,
            "core_revision": args.core_revision, "methods_revision": args.methods_revision,
            "runtime": {name: str(getattr(args, name if name != "core" else "wasm_core").resolve())
                        for name in RUNTIME_PATHS}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("attach", "replay", "control", "fixtures"))
    parser.add_argument("--core-sdk", required=True, type=Path, help="Core JS entry that reads and seals the .n4a archives")
    parser.add_argument("--node", default="node", help="Node.js for the Core archive reader and sealer")
    parser.add_argument("--wasm-node", help="Node.js that runs the Core WASM routes (default: --node)")
    parser.add_argument("--preview", type=Path, help="staged preview that holds the owner archives (attach, control)")
    parser.add_argument("--fixtures", type=Path, help="input-only fixture inventory for fresh measurements")
    parser.add_argument("--replay", type=Path, help="staged slice written by attach (replay)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--method", action="append", help="only splitters.<method>")
    parser.add_argument("--case", action="append", help="only splitters.<method>/<scenario>")
    parser.add_argument("--wasm-core", required=True, type=Path, help="measured Core src/index.js")
    parser.add_argument("--methods-dist", required=True, type=Path, help="Methods npm dist directory")
    parser.add_argument("--io", required=True, type=Path)
    parser.add_argument("--dag", required=True, type=Path, help="dag_ml_wasm.js")
    parser.add_argument("--estimator-adapter", required=True, type=Path)
    parser.add_argument("--pipeline-steps-adapter", required=True, type=Path, help="DAG-ML n4m_controller.mjs")
    parser.add_argument("--core-revision", required=True, help="Core git revision of --wasm-core")
    parser.add_argument("--methods-revision", required=True, help="Methods revision of the owner runs and of the WASM")
    parser.add_argument("--expect", action="append", metavar="KEY=SHA256", help="pinned module identity")
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    if ((args.mode == "replay") != (args.replay is not None) or
        (args.mode in {"attach", "control"} and args.preview is None) or
        (args.mode == "fixtures" and (args.fixtures is None) == (args.preview is None)) or
        (args.mode != "fixtures" and args.fixtures is not None)):
        parser.error("attach and control need --preview, replay needs --replay, fixtures needs --fixtures or --preview")
    settings = runtime_settings(args)
    return {"attach": attach, "replay": replay, "control": control, "fixtures": run_fixtures}[args.mode](args, settings)


if __name__ == "__main__":
    raise SystemExit(main())
