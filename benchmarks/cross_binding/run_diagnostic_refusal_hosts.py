# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and archive the normalization refusal controls through live DAG-ML hosts."""

import argparse
import json
import subprocess
from pathlib import Path

from benchmarks.cross_binding.diagnostic_procedure_evidence import (
    host_archive,
    primary_dataset,
    refusal_measurement,
)
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    BY_BINDING,
    ENGINE,
    EXECUTION_API,
    RUST_LINKAGE,
)
from benchmarks.cross_binding.diagnostic_refusals import (
    REFUSAL_PROFILE,
    refusal_status,
    status_output,
    verify_refusal_recipe,
    verify_refusal_runtime,
)
from benchmarks.cross_binding.paired_procedure_results import CONTROLLERS
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.run_diagnostic_procedure_hosts import (
    sha256_file,
    wire_equal,
)
from benchmarks.cross_binding.run_r_diagnostic_cohort import comparison, member_sha256
from benchmarks.cross_binding.sdk_diagnostic_supplements import NORMALIZE


def chart_recipe(owner, scope, controller):
    return {
        "dsl": owner.host_recipe(scope.dsl(), controller),
        "training_envelope": scope.envelope(),
        "training_sample_ids": scope.ids,
    }


def process_charts(owner, scopes, route, work, python_runtime):
    runner = owner.ProcessRunner(route, python_runtime)
    operators, roles = owner.admitted_procedures(), owner.admitted_procedure_roles()
    observed = {}
    for scope in scopes:
        recipe = chart_recipe(owner, scope, runner.controller_id)
        manifests = owner.role_manifests(recipe["dsl"], runner.controller_id, runner.version, operators, roles)
        runner.manifest = manifests[0]
        recipe["controller_manifests"] = manifests
        try:
            result, _ = owner.capture(runner, scope, recipe["dsl"], manifests, recipe["training_envelope"],
                                      work / scope.case)
        except Exception as error:  # noqa: BLE001 - unrelated failures are refused by the exact status check.
            if not scope.expected_refusal:
                raise
            diagnostic = str(error).splitlines()[-1]
            refusal_status(route, diagnostic)
            observed[scope.case] = (recipe, diagnostic)
        else:
            if scope.expected_refusal:
                raise ValueError(f"{route}/{scope.case}: the chart accepted an invalid loss")
            output, = result["procedure_record"]["procedure_results"]
            if not wire_equal(output["outputs"], scope.direct(scope.ids)):
                raise ValueError(f"{route}: the valid control differs from direct Methods")
    runtime = runner.runtimes[0]
    if any(value != runtime for value in runner.runtimes):
        raise ValueError(f"{route}: the control and invalid cases used different runtimes")
    return runtime, observed


def external_reports(args, owner, scopes, route, work, stored=None):
    """Send the same typed DAG request to the Core Rust or WASM procedure host."""
    work.mkdir(parents=True, exist_ok=True)
    browser = route == "js_wasm"
    if browser:
        schema = "dag-ml.wasm-procedure-chart-roles-request.v1"
        command = [args.node, Path(__file__).with_name("qualification_drivers") / "wasm_procedure_chart_roles.mjs",
                   args.dag_wasm, args.methods_dist]
        runtime = {"expect": {"wasm_sha256": sha256_file(args.methods_dist / "n4m.wasm"),
                              "git_revision": scopes[0].archived_runtime["methods_revision"]}}
    else:
        schema = "n4m.core-rust-procedure-chart-roles-request.v1"
        command = [args.rust_driver[route]]
        runtime = {"methods_library": str(args.methods_lib.resolve()),
                   "expect": {"library_sha256": sha256_file(args.methods_lib)}}

    def sidecar(case, name, values):
        path = work / f"{case}-{name}.f64"
        path.write_bytes(owner.binary64(values))
        return {"f64le_file": path.name, "sha256": sha256_file(path)}

    recipes, cases = {}, []
    for scope in scopes:
        case = scope.case
        recipe = chart_recipe(owner, scope, CONTROLLERS[route])
        recipes[case] = recipe
        request = {
            "id": case, "dsl_text": json.dumps(recipe["dsl"]),
            "envelope_text": json.dumps(recipe["training_envelope"]),
            "training_sample_ids": scope.ids,
            "package_id": f"package:diagnostic.{route}.{owner.case_token(case)}",
            "procedure_references_text": json.dumps(scope.references() or {}), "paired": {},
            "x": {"sample_ids": scope.ids, "cols": scope.x.shape[1], **sidecar(case, "x", scope.x)},
        }
        if scope.target is not None:
            request["targets"] = {"sample_ids": scope.ids, "cols": scope.target.shape[1], **sidecar(case, "y", scope.target)}
        if scope.axis is not None:
            request["axis"] = sidecar(case, "axis", scope.axis)
        if scope.reference is not None:
            request["references"] = {owner.PORT: {"sample_ids": scope.reference_ids, "cols": scope.reference.shape[1],
                                                 **sidecar(case, "reference", scope.reference)}}
            request["reference_procedures"] = [f"n4m:{scope.method}"]
        if stored is not None:
            request["reproduce"] = stored[case]
        cases.append(request)
    request, response = work / "request.json", work / "response.json"
    write_json(request, {"schema": schema, "runtime": runtime, "cases": cases})
    subprocess.run([*command, "--request", request, "--out", response], check=True)
    report = json.loads(response.read_bytes())
    if report["cases"].keys() != recipes.keys():
        raise ValueError(f"{route}: the driver did not answer exactly the submitted scenarios")
    return report, recipes


def external_charts(args, owner, scopes, route, work):
    report, recipes = external_reports(args, owner, scopes, route, work)
    control, = [scope for scope in scopes if not scope.expected_refusal]
    output = report["cases"][control.case]
    record = json.loads(output["record_json"])
    result, = record["procedure_results"]
    if not wire_equal(result["outputs"], control.direct(control.ids)):
        raise ValueError(f"{route}: the valid control differs from direct Methods")
    # The driver constructs the manifest from the loaded runtime and the
    # compiled chart ports. Valid and invalid cases share those ports.
    manifests = json.loads(output["controller_manifests_json"])
    observed = {}
    for scope in scopes:
        if scope.expected_refusal:
            diagnostic = report["cases"][scope.case]["refused"]
            refusal_status(route, diagnostic)
            observed[scope.case] = ({**recipes[scope.case], "controller_manifests": manifests}, diagnostic)
    return report["runtime"], observed


def run_routes(args, owner, scopes, phases):
    from concurrent.futures import ThreadPoolExecutor

    python_runtime = owner.MethodsProcedureHost(owner.CONTROLLER, {}).runtime

    def execute(route, phase):
        work = args.work / route / phase
        if route in {"r", "octave"}:
            return process_charts(owner, scopes, route, work, python_runtime)
        return external_charts(args, owner, scopes, route, work)

    with ThreadPoolExecutor(max_workers=5) as executor:
        jobs = {route: [executor.submit(execute, route, phase) for phase in phases] for route in args.routes}
        return {route: [job.result() for job in group] for route, group in jobs.items()}


def build_case(scope, primary, reference, results, dag_version):
    anchor = primary["run"]["runtime"]
    dataset = primary["dataset"]
    if (member_sha256(dataset) != primary["datasetSha256"]
            or primary["datasetSha256"] != reference["datasetSha256"]):
        raise ValueError(f"{scope.case}: the archived comparison inputs differ")
    left, = primary["result"]["outputs"]
    right, = reference["result"]["outputs"]
    runs, edges = [], []
    for binding, ((host, first), (replay_host, replay)) in results.items():
        route = BY_BINDING[binding]
        if first[scope.case][0] != replay[scope.case][0]:
            raise ValueError(f"{binding}/{scope.case}: cold replay changed the signed chart")
        chart, observed = first[scope.case]
        _, replayed = replay[scope.case]
        status = refusal_status(binding, observed)
        if refusal_status(binding, replayed) != status:
            raise ValueError(f"{binding}/{scope.case}: cold replay changed the native status")
        binary_key = "methodsWasmSha256" if binding == "js_wasm" else "native_library_sha256"
        host_binary = "wasm_sha256" if binding == "js_wasm" else "library_sha256"
        runtime = {
            "route_id": route.run_id, "execution_api": EXECUTION_API, "dag_version": dag_version,
            "methods_version": anchor["methods_version"], "methods_revision": anchor["methods_revision"],
            "host_runtime": host, "native_refusal": {"observed": observed, "replayed": replayed},
            "field_projection": {"status": {"basis": "native invalid-argument error"}},
            "checks": {"measured_native_refusal": True, "cold_process_matched": True},
            binary_key: host.get("methods", host)[host_binary],
            "matched_python_sdk": {
                "binding_archive_sha256": primary["sha256"], "reference_archive_sha256": reference["sha256"],
                "methods_revision": anchor["methods_revision"],
                "methods_library_sha256": anchor["methods_library_sha256"], "python_sdk_version": anchor["sdk_version"],
            },
        }
        if binding in RUST_LINKAGE:
            runtime["methods_binding_linkage"] = RUST_LINKAGE[binding]
        if binding != "js_wasm":
            runtime["methods_library_sha256"] = runtime["native_library_sha256"]
        recipe = {
            "engine": ENGINE, "language": route.language, "profile": REFUSAL_PROFILE, "dag_recipe": chart,
            "pipeline": [{"id": "diagnostic", "kind": "chart", "operator": f"n4m:{NORMALIZE}",
                          "implementation": route.implementation, "entry": NORMALIZE,
                          "role": "binding", "parameters": {"invalid": True}}],
        }
        verify_refusal_recipe(recipe, primary, dataset)
        verify_refusal_runtime(binding, recipe, runtime, anchor)
        verify_refusal_runtime(binding, recipe, {**runtime, "host_runtime": replay_host}, anchor)
        output = status_output(left, status)
        runs.append({"id": route.run_id, "mode": "in-n4a", "role": "binding", "recipe": recipe,
                     "runtime": runtime, "outputs": [output]})
        edges.extend(dict(edge, right_archive_sha256=source["sha256"])
                     for label, payload, source in (("binding", left, primary), ("reference", right, reference))
                     for edge in comparison(output, payload, f"{route.kind}_vs_python_sdk_{label}",
                                            route.run_id, f"python-sdk-{label}"))
    return {"id": scope.case, "inputs": dataset, "runs": runs, "comparisons": edges}


def replay_archives(args, controls, sources, runs):
    root = args.replay / NORMALIZE
    index = json.loads((root / "comparison-index.json").read_bytes())
    receipts = {case["id"]: case for case in index["cases"]}
    if index["method_id"] != NORMALIZE or receipts.keys() != {scope.case for scope in controls}:
        raise ValueError("The archived refusal cohort does not match the source scenarios")
    total = 0
    for scope in controls:
        primary, reference = next(sources), next(sources)
        receipt = receipts[scope.case]
        indexed = receipt["runs"]
        if {run["id"] for run in indexed} != {BY_BINDING[route].run_id for route in args.routes}:
            raise ValueError(f"{scope.case}: the archive is missing a refusal route")
        route_by_id = {route.run_id: route for route in BY_BINDING.values()}
        paths = []
        for row in indexed:
            expected = f"{scope.case}/{row['id']}.n4a"
            if row["archive"] != expected:
                raise ValueError(f"{scope.case}: invalid refused chart archive path")
            paths.append(root / expected)
        edges = []
        for row, archive in zip(indexed, read_archives(paths, args.core_sdk, args.node), strict=True):
            route = route_by_id[row["id"]]
            host_archive(NORMALIZE, scope.case, row, primary, archive)
            _, matched = refusal_measurement(route, row, archive, primary, reference)
            edges.extend(matched)
            ((runtime, fresh),) = runs[route.binding]
            chart, diagnostic = fresh[scope.case]
            recipe = archive["recipe"]
            if chart != recipe["dag_recipe"]:
                raise ValueError(f"{row['archive']}: replay changed the signed chart")
            verify_refusal_runtime(route.binding, recipe, {**row["runtime"], "host_runtime": runtime},
                                   primary["run"]["runtime"])
            original = refusal_status(route.binding, row["runtime"]["native_refusal"]["observed"])
            if refusal_status(route.binding, diagnostic) != original:
                raise ValueError(f"{row['archive']}: replay returned a different native error")
            total += 1
        if edges != receipt["comparisons"]:
            raise ValueError(f"{scope.case}: archived field comparisons differ from their inputs")
    print(f"Reproduced {total} archived expected refusals")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "core-sdk", "dag-root", "dag-wasm", "methods-dist", "methods-lib", "work"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--replay", type=Path, help="Re-execute the saved refusals with their exact paired SDK source archives")
    parser.add_argument("--route", choices=tuple(BY_BINDING), action="append", dest="routes",
                        help="Run only this binding. Repeat to qualify several routes (default: all bindings).")
    parser.add_argument("--rust-driver", nargs=2, action="append", default=[], metavar=("ROUTE", "PATH"))
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    args.routes = tuple(dict.fromkeys(args.routes or BY_BINDING))
    args.rust_driver = dict(args.rust_driver)
    if args.rust_driver.keys() != (set(args.routes) & RUST_LINKAGE.keys()):
        parser.error("--rust-driver must specify each requested Rust linkage")
    from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source

    use_dag_source(args.dag_root)
    from benchmarks.cross_binding import qualify_procedure_roles_hosts as owner

    paths = sorted(args.primary.glob(f"{NORMALIZE}/*/python-binding.n4a"))
    scopes = [owner.RoleScope(args.primary, str(path.relative_to(args.primary))) for path in paths]
    if not any(scope.expected_refusal for scope in scopes) or sum(not scope.expected_refusal for scope in scopes) != 1:
        raise ValueError("The normalization campaign requires one valid control and the invalid scenarios")
    controls = [scope for scope in scopes if scope.expected_refusal]
    source_paths = [scope.path.with_name(f"python-{role}.n4a") for scope in controls for role in ("binding", "reference")]
    records = read_archives(source_paths, args.core_sdk, args.node)
    for path, record in zip(source_paths, records, strict=True):
        record["dataset"] = primary_dataset(path, record["datasetSha256"])
    sources = iter(records)
    if args.replay:
        replay_archives(args, controls, sources, run_routes(args, owner, scopes, ("replayed",)))
        return
    runs = run_routes(args, owner, scopes, ("observed", "cold"))
    results = [build_case(scope, next(sources), next(sources), runs, owner.dag_ml.__version__)
               for scope in controls]
    args.out.mkdir(parents=True, exist_ok=True)
    collect({"method_id": NORMALIZE, "cases": results}, "diagnostic", args.out / NORMALIZE, args.core_sdk, args.node)
    print(f"Sealed {sum(len(case['runs']) for case in results)} expected-refusal host receipts")


if __name__ == "__main__":
    main()
