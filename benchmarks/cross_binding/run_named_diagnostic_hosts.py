# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Qualify missing named-role diagnostic cells in whole SDK host batches."""

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.cross_binding.paired_procedure_results import (
    CONTROLLERS,
    axis_fingerprint,
    project_output,
    raw_input_identities,
    regression_metric_projection,
    seal_comparisons,
    stage,
)
from benchmarks.cross_binding.pipeline_qualification import compare_diagnostic_outputs, read_archives, write_json
from benchmarks.cross_binding.procedure_chart_attestation import read_chart
from benchmarks.cross_binding.run_diagnostic_procedure_hosts import (
    read_members,
    sha256_file,
    wire_equal,
)
from benchmarks.cross_binding.run_diagnostic_refusal_hosts import (
    chart_recipe,
    external_reports,
)

SEALER = Path(__file__).with_name("qualification_drivers") / "seal_diagnostic_charts.mjs"


def plan(preview, matrix, methods, routes, owner):
    """Use the matrix's actual missing cells and the owner's admissible roles."""
    catalog = json.loads((preview / "index.json").read_bytes())
    report = json.loads(matrix.read_bytes())["methods"]
    pending = defaultdict(set)
    for method in methods:
        for gap in report[method]["gaps"]:
            if gap["kind"] == "binding" and gap["route"] in routes:
                pending[method, gap["scope"]].add(gap["route"])
    by_host, sources = defaultdict(list), {}
    for (method, identifier), requested in sorted(pending.items()):
        case = next(row for row in catalog[method]["cases"] if row["id"] == identifier)
        scope = owner.RoleScope(preview, case["native"])
        if scope.expected_refusal:
            continue
        if not scope.roles:
            raise ValueError(f"{method}/{identifier}: the archived procedure has no named roles")
        if identifier in sources:
            raise ValueError(f"{method}/{identifier}: select methods with distinct archived scenario IDs in each batch")
        sources[identifier] = (scope, case)
        for route in sorted(requested):
            by_host[route].append(scope)
    if not sources:
        raise ValueError("The matrix has no unmeasured named-role scopes for these hosts")
    return sources, by_host


def capture_process(owner, scopes, route, work):
    """Capture the original transport record from each R or Octave process."""
    baseline = owner.MethodsProcedureHost(owner.CONTROLLER, {}).runtime
    runner = owner.ProcessRunner(route, baseline)
    admitted, admitted_roles = owner.admitted_procedures(), owner.admitted_procedure_roles()
    cases, recipes = {}, {}
    for scope in scopes:
        recipe = chart_recipe(owner, scope, runner.controller_id)
        manifests = owner.role_manifests(recipe["dsl"], runner.controller_id, runner.version, admitted, admitted_roles)
        runner.manifest = manifests[0]
        outcome, phases = owner.capture(runner, scope, recipe["dsl"], manifests, recipe["training_envelope"], work / scope.case)
        package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
        if phases != ["REFIT"] or package["artifacts"] or package["raw_artifact_payloads"]:
            raise ValueError(f"{route}/{scope.case}: the diagnostic must execute in a results-only chart")
        cases[scope.case] = {"record_json": json.dumps(record, allow_nan=False), "package_json": json.dumps(package),
                             "controller_manifests_json": json.dumps(manifests)}
        recipes[scope.case] = recipe
    if any(item != runner.runtimes[0] for item in runner.runtimes):
        raise ValueError(f"{route}: the named diagnostic batch used different runtimes")
    return {"runtime": runner.runtimes[0], "cases": cases}, recipes


def runtime_identity(runtime, route):
    if route != "rust_dynamic":
        return runtime
    # Core opens a private copy for each process. Its source path, digest and linkage still must match.
    methods = {key: value for key, value in runtime["methods"].items() if key != "library_path"}
    return {**runtime, "methods": methods}


def measure_host(args, owner, scopes, route, sources, projection):
    """Run each recipe, seal its record and cold-reproduce it in a fresh host."""
    directory = args.out / route
    destination = directory / "archives"
    destination.mkdir(parents=True)
    external = route == "js_wasm" or route.startswith("rust_")
    capture = (lambda work, stored=None: external_reports(args, owner, scopes, route, work, stored)) if external else (
        lambda work, stored=None: capture_process(owner, scopes, route, work))
    measured, recipes = capture(directory / "run")
    archive_paths, requests = {}, []
    for scope in scopes:
        identifier = scope.case
        run = measured["cases"][identifier]
        recipe = recipes[identifier]
        record = json.loads(run["record_json"])
        result, = record["procedure_results"]
        owner.check_result(scope, result, scope.ids)
        if not wire_equal(result["outputs"], scope.direct(scope.ids)):
            if route != "js_wasm" or scope.method != "diagnostics.pca_reference_qc":
                raise ValueError(f"{route}/{identifier}: the chart differs from a direct Methods call")
            expected, = sources[identifier]["result"]["outputs"]
            actual, missing = project_output(expected, result, projection[identifier], scope.method)
            failing = [edge["field"] for edge in compare_diagnostic_outputs(actual, expected)
                       if edge["status"] != "pass"]
            if failing or missing:
                raise ValueError(f"{route}/{identifier}: PCA chart differs in fields {failing + missing}")
        owner.dag_ml.validate_initial_full_refit_procedure_record_json(run["record_json"], run["package_json"])
        path = destination / (identifier + ".n4a")
        archive_paths[identifier] = path
        requests.append({"path": str(path), "inputs": raw_input_identities(scope.path, sources[identifier]),
                         "run": {"recordJson": run["record_json"], "dslJson": json.dumps(recipe["dsl"]),
                                 "trainingEnvelopeJson": json.dumps(recipe["training_envelope"]),
                                 "controllerManifestsJson": run["controller_manifests_json"],
                                 "trainingSampleIdsJson": json.dumps(scope.ids)}})
    request_path = directory / "seal.json"
    write_json(request_path, requests)
    subprocess.run([args.node, str(SEALER), str(args.core_sdk.resolve()), str(request_path)], check=True)
    stored = {}
    for scope in scopes:
        identifier = scope.case
        archive = read_chart(archive_paths[identifier])
        recipe = recipes[identifier]
        if (archive["recipe"] != {name: recipe[name] for name in ("dsl", "training_envelope")}
                or archive["training_sample_ids"] != scope.ids):
            raise ValueError(f"{route}/{identifier}: the Core archive changed the planned recipe or rows")
        stored[identifier] = {"record_text": json.dumps(archive["record"]),
                              "package_text": measured["cases"][identifier]["package_json"]}
    fresh, _ = capture(directory / "cold", stored)
    if runtime_identity(fresh["runtime"], route) != runtime_identity(measured["runtime"], route):
        raise ValueError(f"{route}: cold replay used another signed host runtime")
    receipt = {"runtime": measured["runtime"], "archives": {}}
    for scope in scopes:
        identifier = scope.case
        path, retried = archive_paths[identifier], fresh["cases"][identifier]
        owner.dag_ml.validate_initial_full_refit_procedure_record_json(
            stored[identifier]["record_text"], stored[identifier]["package_text"], retried["record_json"])
        record = json.loads(stored[identifier]["record_text"])
        result, = record["procedure_results"]
        receipt["archives"][f"{identifier}--archived"] = {
            "archive": path.relative_to(directory).as_posix(), "archive_sha256": sha256_file(path),
            "source_archive_sha256": sources[identifier]["sha256"], "record_fingerprint": record["record_fingerprint"],
            "result_fingerprint": result["result_fingerprint"], "cold_reproduced": True,
            "axis_binary64_le_sha256": axis_fingerprint(sources[identifier]) if scope.axis is not None else None,
        }
    path = directory / "evidence.json"
    write_json(path, receipt)
    return route, path


def qualify(args, owner):
    selected, by_host = plan(args.preview, args.matrix, args.method, args.route, owner)
    primary = args.out / "primary"
    primary.mkdir(parents=True)
    records = read_archives([scope.path for scope, _ in selected.values()], args.core_sdk, args.node)
    sources, case_indexes, projection = {}, defaultdict(list), {}
    for (identifier, (scope, _)), record in zip(selected.items(), records, strict=True):
        raw = read_members(scope.path)
        if raw["dataset_member_sha256"] != record["datasetSha256"]:
            raise ValueError(f"{identifier}: dataset differs from the verified Core archive")
        record["dataset"] = json.loads(raw["dataset_bytes"])
        sources[identifier] = record
        direct = scope.direct(scope.ids)
        if scope.method == "diagnostics.regression_metrics":
            projection[identifier] = regression_metric_projection(scope.archived, direct)
        else:
            projection[identifier] = owner.compare_archived(direct, scope.archived)
        if any(field["status"] != "bit_equal" for field in projection[identifier].values()):
            raise ValueError(f"{identifier}: unmatched native fields {projection[identifier]}")
        target = primary / scope.method / identifier / "python-binding.n4a"
        target.parent.mkdir(parents=True)
        target.symlink_to(scope.path.resolve())
        case_indexes[scope.method].append({"id": identifier, "runs": [{"id": "python-binding"}]})
    for method, cases in case_indexes.items():
        write_json(primary / method / "comparison-index.json", {"method_id": method, "cases": cases})
    batches, failures = [], {}
    with ThreadPoolExecutor(max_workers=len(by_host)) as pool:
        tasks = {}
        for route, scopes in by_host.items():
            saved = args.reuse_hosts / route / "evidence.json" if args.reuse_hosts else None
            if saved is not None and saved.is_file():
                actual = set(json.loads(saved.read_bytes())["archives"])
                expected = {f"{scope.case}--archived" for scope in scopes}
                if actual != expected:
                    raise ValueError(f"{route}: saved host receipt does not cover the requested scenarios")
                batches.append((route, saved))
            else:
                tasks[route] = pool.submit(measure_host, args, owner, scopes, route, sources, projection)
        for route, task in tasks.items():
            try:
                batches.append(task.result())
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                failures[route] = str(error)
    count = 0
    if batches:
        receipts = args.out / "verified-results"
        stage(primary, receipts, batches, args.core_sdk, args.node, args.dag_wasm, args.preview, projection)
        count = seal_comparisons(args.preview, receipts, args.out / "comparison-receipts", args.core_sdk, args.node, projection)
    expected_count = sum(len(by_host[route]) for route, _ in batches)
    if count != expected_count:
        raise ValueError(f"Sealed {count} comparisons for {expected_count} completed cells")
    write_json(args.out / "summary.json", {"requested": sum(map(len, by_host.values())),
                                           "verified": count, "host_errors": failures})
    for route, message in failures.items():
        print(f"{route}: {message}", file=sys.stderr)
    print(f"Replayed and verified {count} named-role diagnostic comparisons")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("matrix", "preview", "core-sdk", "dag-root", "dag-wasm", "methods-dist", "methods-lib", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--method", action="append", required=True)
    parser.add_argument("--route", action="append", choices=tuple(CONTROLLERS), required=True)
    parser.add_argument("--rust-driver", nargs=2, action="append", default=[])
    parser.add_argument("--reuse-hosts", type=Path, help="Verify and reuse cold-replayed host receipts from a prior attempt")
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.reuse_hosts is not None and not args.reuse_hosts.is_dir():
        parser.error("--reuse-hosts must name an existing campaign output directory")
    args.rust_driver = dict(args.rust_driver)
    from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source

    use_dag_source(args.dag_root)
    from benchmarks.cross_binding import qualify_procedure_roles_hosts as owner

    return qualify(args, owner)


if __name__ == "__main__":
    raise SystemExit(main())
