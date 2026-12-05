# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Plan and batch-run the full-host qualification of a staged Python SDK prediction cohort.

The staged SDK preview (``sdk-prediction-cohorts-staged``) holds one binding and one
reference archive per scenario. The host replays (R, Octave, Core WASM, Rust linked and
dynamic) and the C++ pipeline reference need a matched cohort: a ``python-dev-release``
archive that records its effective estimator inputs, produced by ``run_matched_pls_routes``
from the same dataset and recipes. This driver

* ``plan`` reads every archive through Core (or only the ``--case`` ones), assigns each scenario
  to a group of compatible parameters and records, per scenario, which routes the owner manifest
  and the recipe admit and the cause when one is not admitted;
* ``matched`` runs ``run_matched_pls_routes`` for every matched-cohort scenario of the
  selected groups with a worker pool, resumable, with one log and exit code per scenario;
* ``octave`` runs the Octave replay one method per process, resumable, retrying a worker stall;
* ``run-one`` runs that runner for one scenario with extra SDK profiles admitted (``--profile``);
* ``summary`` counts admitted and refused scenarios per route and cause from the plan and
  the run directories.

A CPU-build replay case (``<scenario>-builds-<revision>-device-<n>``) holds the SDK archives of
its scenario recorded again in another runtime. Its own archives, not the scenario's, are the matched
operands of its host replays, so the scenario table gets a derived scenario with the replay's id.

It changes no archive and calls only the existing runners.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from benchmarks.cross_binding.pipeline_qualification import (
    prediction_runtime_identity,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_matched_pls_routes import (
    METHODS,
    PREDICTION_SCENARIOS,
    SDK_SCENARIOS,
    core_role_limitation,
    standalone_route,
)
from benchmarks.cross_binding.run_prediction_qualification import METHOD_IDS

PLAN_SCHEMA = "n4m-prediction-full-host-plan-v1"
OWNER_REFUSAL = "owner role pipeline cannot take the recipe"
REPLAY_CASE = re.compile(r"^(?P<scenario>.+)-builds-[0-9a-f]{8}-device-\d+$")


def staged_scenarios(preview: Path, cases=None) -> list[tuple[str, dict]]:
    """Return the staged prediction cases in index order, optionally restricted to named cases."""
    index = json.loads((preview / "index.json").read_bytes())
    return [(method, case) for method, entry in index.items() for case in entry["cases"]
            if case.get("kind") in {None, "prediction"} and (not cases or case["id"] in cases)]


def open_scenarios(args, scenarios):
    """Verify bounded groups in one Core process, preserving index order."""
    batch_size = 12
    for start in range(0, len(scenarios), batch_size):
        batch = scenarios[start : start + batch_size]
        paths = [args.preview / case["native"] for _, case in batch]
        archives = read_archives(paths, args.core_sdk, args.node)
        yield from zip(batch, archives, strict=True)


def scenario_table(profiles=None, replays=()) -> dict:
    """Return the matched prediction scenarios, plus the SDK scenarios of the named extra profiles.

    ``run_matched_pls_routes`` admits only its prediction profiles. An extra profile is
    tried through the same runner: it keeps its own check that the archived recipes equal
    the matched learner and reference settings, so a scenario it cannot reproduce fails there.

    ``replays`` are case IDs; each CPU-build replay of a matched scenario adds that scenario
    under the replay's own ID, so the runner reads the replay's archives and its matched case
    is named after the replay.
    """
    table = dict(PREDICTION_SCENARIOS)
    wanted = set(profiles or ())
    if wanted:
        table.update({
            scenario.id: scenario for scenario in SDK_SCENARIOS
            if scenario.method in METHODS and not scenario.refusal and wanted & set(scenario.profiles)
        })
    for case_id in replays:
        found = REPLAY_CASE.match(case_id)
        if found and found["scenario"] in table:
            table[case_id] = replace(table[found["scenario"]], id=case_id, profiles=("cpu-replay",))
    return table


def group_key(method: str, recipe: dict, manifest_entry: dict, targets: int) -> str:
    """Name the parameter class that decides which host inputs a scenario needs."""
    required = sorted(
        name for name, level in manifest_entry["inputs"].items() if name != "y" and level == "required"
    )
    parts = [
        "fit=" + ("+".join(["X", "y", *required]) if required else "X,y"),
        "weights" if recipe.get("fit_influence") else "unweighted",
        "missing" if recipe.get("na_policy") else "finite",
        "multi-response" if targets > 1 else "single-response",
        "retains-rows" if "retains_training_rows" in manifest_entry["capabilities"] else "state-only",
    ]
    return "|".join(parts)


def plan(args) -> int:
    from n4m import roles

    if not re.fullmatch(r"[a-f0-9]{64}", args.library_sha256):
        raise ValueError("--library-sha256 requires the 64-character lowercase SHA-256 of libn4m")
    manifest = {entry["method_id"]: entry for entry in roles.manifest()["methods"]}
    scenarios = staged_scenarios(args.preview, set(args.case or ()))
    table = scenario_table(args.profile, [case["id"] for _, case in scenarios])
    rows = []
    for (method, case), source in open_scenarios(args, scenarios):
        recipe, run = source["recipe"], source["run"]
        fit = source["dataset"]["fit"]
        targets = len(fit["y"][0]) if fit["y"] and isinstance(fit["y"][0], list) else 1
        entry = manifest.get(method)
        causes = {}
        scenario = table.get(case["id"])
        matched = scenario is not None and METHOD_IDS.get(scenario.method) == method
        if not matched:
            causes["matched_cohort"] = (
                "no paired matched recipe: run_matched_pls_routes generates its binding and reference "
                "recipes only for the release, extended, kernel-continuum, r-latent and "
                "additional-models profiles" + (f" and the extra profiles {sorted(args.profile)}" if args.profile else "")
            )
        runtime = prediction_runtime_identity(run["runtime"])
        if runtime.get("library_revision") != args.revision or runtime.get("native_library_sha256") != args.library_sha256:
            causes["source_build"] = "the staged archive was produced by another Methods build"
        if entry is None:
            causes["manifest"] = "the loaded Methods library does not declare the method"
        else:
            limitation = core_role_limitation(method, recipe, manifest)
            if limitation:
                causes["core_role_hosts"] = limitation
        direct = scenario is not None and standalone_route(scenario)
        if not direct:
            causes["standalone_endpoint"] = (
                "n4m_qualify_predict serves only the default-solver pls and pcr scenarios"
            )
        rows.append({
            "method": method,
            "scenario": case["id"],
            "native": case["native"],
            "reference": case["reference"],
            "native_archive_sha256": source["sha256"],
            "dataset_sha256": source["datasetSha256"],
            "group": group_key(method, recipe, entry, targets) if entry else "no-manifest",
            "matched_cohort": matched,
            "replay": bool(matched and REPLAY_CASE.match(case["id"])),
            "standalone_endpoint": direct,
            "core_role_hosts": "core_role_hosts" not in causes,
            "causes": causes,
        })
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row["scenario"])
    document = {
        "schema": PLAN_SCHEMA,
        "revision": args.revision,
        "library_sha256": args.library_sha256,
        "preview": str(args.preview),
        "scenario_count": len(rows),
        "matched_cohort_count": sum(row["matched_cohort"] for row in rows),
        "groups": {key: sorted(value) for key, value in sorted(groups.items())},
        "scenarios": rows,
    }
    write_json(args.out, document)
    print(json.dumps({
        "scenarios": len(rows),
        "matched_cohort": document["matched_cohort_count"],
        "groups": {key: len(value) for key, value in document["groups"].items()},
        "causes": dict(Counter(cause for row in rows for cause in row["causes"])),
    }, indent=2))
    return 0


def run_scenario(args, row: dict) -> dict:
    out = args.out / "scenarios" / row["scenario"]
    log = args.out / "logs"
    exit_file = log / f"{row['scenario']}.exit"
    if (out / "routes.json").is_file() and exit_file.is_file() and exit_file.read_text().strip() == "0":
        return {"scenario": row["scenario"], "exit": 0, "resumed": True}
    if out.exists():
        subprocess.run(["rm", "-rf", str(out)], check=True)
    command = [
        sys.executable, "-m", "benchmarks.cross_binding.run_prediction_full_hosts", "run-one",
        *(f"--profile={profile}" for profile in getattr(args, "profile", None) or ()),
        *([f"--replay={row['scenario']}"] if row.get("replay") else []), "--",
        "--preview", str(args.preview), "--out", str(out), "--core-sdk", str(args.core_sdk),
        "--methods-sdk", str(args.methods_sdk), "--node", args.node, "--revision", args.revision,
        "--scenario", row["scenario"],
        "--build", "dev-release", str(args.probe), str(args.library),
    ]
    with (log / f"{row['scenario']}.log").open("w") as stream:
        code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
    exit_file.write_text(f"{code}\n")
    return {"scenario": row["scenario"], "exit": code, "resumed": False}


def matched(args) -> int:
    document = json.loads(args.plan.read_bytes())
    selected = [
        row for row in document["scenarios"]
        if row["matched_cohort"] and "source_build" not in row["causes"]
        and (not args.group or row["group"] in args.group)
        and (not args.scenario or row["scenario"] in args.scenario)
    ]
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda row: run_scenario(args, row), selected))
    failed = [result for result in results if result["exit"]]
    summary = {
        "selected": len(selected),
        "passed": len(results) - len(failed),
        "failed": failed,
        "resumed": sum(result["resumed"] for result in results),
    }
    write_json(args.out / "matched-summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if failed else 0


def octave(args) -> int:
    """Run the Octave matched replay one method per process, so a stalled worker loses one shard.

    ``run_octave_matched_predictions`` writes its receipts only after every case ran, and a
    worker that fails to boot raises out of it. A shard whose log shows that boot timeout is
    run again up to ``--retries`` times. Finished shards are resumed.
    """
    index = json.loads((args.preview / "index.json").read_bytes())
    methods = [method for method, entry in index.items()
               if any(case.get("kind") == "prediction" and case.get("matchedReceipt") for case in entry["cases"])]
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    runner = args.runner_args[1:] if args.runner_args[:1] == ["--"] else args.runner_args
    outcome = {}
    for method in methods:
        shard, exit_file = args.out / method, args.out / "logs" / f"{method}.exit"
        if (shard / "summary.json").is_file() and exit_file.is_file() and exit_file.read_text().strip() == "0":
            outcome[method] = "resumed"
            continue
        for attempt in range(1, args.retries + 2):
            if shard.exists():
                shutil.rmtree(shard)
            log = args.out / "logs" / f"{method}.attempt{attempt}.log"
            with log.open("w") as stream:
                code = subprocess.run(
                    [sys.executable, "-m", "benchmarks.cross_binding.run_octave_matched_predictions",
                     "--preview", str(args.preview), "--out", str(shard), "--method", method, *runner],
                    stdout=stream, stderr=subprocess.STDOUT, check=False).returncode
            exit_file.write_text(f"{code}\n")
            if code == 0 or "Octave frame timed out" not in log.read_text():
                break
        outcome[method] = code
    write_json(args.out / "octave-summary.json", outcome)
    print(json.dumps(outcome, indent=2))
    return 1 if any(value not in (0, "resumed") for value in outcome.values()) else 0


def run_one(args) -> int:
    """Run ``run_matched_pls_routes`` for one scenario with the extra profiles admitted."""
    from benchmarks.cross_binding import run_matched_pls_routes as routes

    routes.PREDICTION_SCENARIOS.update(scenario_table(args.profile, args.replay))
    sys.argv = ["run_matched_pls_routes", *(a for a in args.routes_args if a != "--")]
    return routes.main()


def summary(args) -> int:
    document = json.loads(args.plan.read_bytes())
    counts = {"scenarios": document["scenario_count"], "matched_cohort": document["matched_cohort_count"]}
    refusals = defaultdict(Counter)
    for row in document["scenarios"]:
        for cause in row["causes"]:
            refusals[cause][row["group"]] += 1
    done = args.matched / "logs"
    counts["matched_exit_0"] = sum(1 for path in done.glob("*.exit") if path.read_text().strip() == "0") if done.is_dir() else 0
    counts["matched_exit_nonzero"] = sum(1 for path in done.glob("*.exit") if path.read_text().strip() != "0") if done.is_dir() else 0
    print(json.dumps({"counts": counts, "refusals_by_cause": {k: dict(v) for k, v in refusals.items()}}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan_parser = commands.add_parser("plan")
    plan_parser.add_argument("--preview", type=Path, required=True)
    plan_parser.add_argument("--out", type=Path, required=True)
    plan_parser.add_argument("--core-sdk", type=Path, required=True)
    plan_parser.add_argument("--node", default="node")
    plan_parser.add_argument("--revision", required=True)
    plan_parser.add_argument("--library-sha256", required=True)
    plan_parser.add_argument("--profile", action="append", help="Also try the SDK scenarios of this extra profile")
    plan_parser.add_argument("--case", action="append", help="Plan only this case ID (repeatable)")
    run_parser = commands.add_parser("matched")
    run_parser.add_argument("--plan", type=Path, required=True)
    run_parser.add_argument("--preview", type=Path, required=True)
    run_parser.add_argument("--out", type=Path, required=True)
    run_parser.add_argument("--core-sdk", type=Path, required=True)
    run_parser.add_argument("--methods-sdk", type=Path, required=True)
    run_parser.add_argument("--node", default="node")
    run_parser.add_argument("--revision", required=True)
    run_parser.add_argument("--probe", type=Path, required=True, help="n4m_qualify_predict of the dev-release build")
    run_parser.add_argument("--library", type=Path, required=True)
    run_parser.add_argument("--jobs", type=int, default=6)
    run_parser.add_argument("--group", action="append", help="Restrict to these plan groups")
    run_parser.add_argument("--scenario", action="append", help="Restrict to these scenario IDs")
    run_parser.add_argument("--profile", action="append", help="Also try the SDK scenarios of this extra profile")
    octave_parser = commands.add_parser("octave")
    octave_parser.add_argument("--preview", type=Path, required=True)
    octave_parser.add_argument("--out", type=Path, required=True, help="Directory of the per-method shards")
    octave_parser.add_argument("--retries", type=int, default=1)
    octave_parser.add_argument("runner_args", nargs=argparse.REMAINDER,
                               help="After --: the other run_octave_matched_predictions arguments")
    one_parser = commands.add_parser("run-one")
    one_parser.add_argument("--profile", action="append")
    one_parser.add_argument("--replay", action="append", default=[], help="CPU-build replay case ID to derive from its scenario")
    one_parser.add_argument("routes_args", nargs=argparse.REMAINDER)
    summary_parser = commands.add_parser("summary")
    summary_parser.add_argument("--plan", type=Path, required=True)
    summary_parser.add_argument("--matched", type=Path, required=True)
    args = parser.parse_args()
    return {"plan": plan, "matched": matched, "summary": summary, "run-one": run_one, "octave": octave}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
