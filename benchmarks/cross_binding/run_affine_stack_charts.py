# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce archived affine stack compression in the WASM, Rust or Octave pipeline."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.affine_stack_host_evidence import (
    CONTROLLER,
    METHOD,
    OCTAVE_CONTROLLER,
    OPERATOR,
    PROFILE,
    RUST_CONTROLLER,
    archived_dataset,
    archived_parameters,
    chart_prediction,
    owner_archive,
)
from benchmarks.cross_binding.collect_portable_aom import native_identity
from benchmarks.cross_binding.host_diagnostic_charts import matrix_identity, read_json
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.procedure_chart_attestation import read_chart
from benchmarks.cross_binding.run_octave_diagnostic_charts import (
    measure as octave_measure,
)

DRIVER = Path(__file__).with_name("qualification_drivers") / "core_wasm_affine_stack.mjs"
OCTAVE_DRIVER = DRIVER.with_name("octave_affine_stack_chart.m")


def workload(preview, core, node, dag_scripts, out, *, controller, native=None, wasm_digest=None):
    """Preserve the exact held-out rows and bind them and the recipe to the source dataset."""
    from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source

    use_dag_source(dag_scripts.parent)
    from benchmarks.cross_binding.qualify_raw_procedures_python import build_dsl, canonical, dag_ml, relations

    entries = read_json(preview / "index.json")[METHOD]["cases"]
    paths = [(preview / case["native"], preview / case["cppReference"]["archive"]) for case in entries]
    records = iter(read_archives([path for pair in paths for path in pair], core, node))
    jobs = []
    for (primary_path, _), case in zip(paths, entries, strict=True):
        primary, cpp = next(records), next(records)
        primary["dataset"] = archived_dataset(primary_path, primary["datasetSha256"])
        parameters = archived_parameters(primary, cpp)
        data = primary["dataset"]["evaluate"]
        values = np.asarray(data["x"], dtype="<f8")
        ids = data["sample_ids"]
        if values.ndim != 2 or values.shape[0] != len(ids):
            raise ValueError(f"{case['id']}: the held-out input must have a matrix row per sample ID")
        with ZipFile(primary_path) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
        dataset = next(artifact["identity"] for artifact in manifest["artifacts"] if artifact["id"] == "dataset")
        if dataset["fingerprint"] != primary["datasetSha256"]:
            raise ValueError(f"{case['id']}: the archived dataset identity differs")
        binary = f"{case['id']}.f64le"
        raw = values.tobytes()
        (out / binary).write_bytes(raw)
        sample_relations = relations(ids)
        envelope = {
            "schema_version": 1,
            "schema_fingerprint": canonical({"artifact_schema": dataset["schema"], "schema_version": dataset["schema_version"],
                                             "field": "evaluate.x", "dtype": "float64", "width": values.shape[1]}),
            "plan_fingerprint": canonical({"container_id": manifest["container_id"], "member": "dataset.json",
                                           "view": "evaluate.x"}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(sample_relations)),
            "coordinator_relations": sample_relations, "data_content_fingerprint": primary["datasetSha256"],
            "target_content_fingerprint": None,
        }
        dsl = build_dsl(envelope, METHOD, parameters)
        binding, = dsl["data_bindings"]
        binding["request_id"] = "n4a.dataset.evaluate.x"
        step, = dsl["steps"]
        step["operator"] = {"type": "MethodsAffineStackPrediction"}
        step["metadata"]["controller_id"] = controller
        step["terminal_procedures"] = [{"name": "prediction", "operator": OPERATOR, "input_port": "x", "params": parameters}]
        runtime = cpp["run"]["runtime"]
        if native is not None and (native["revision"], native["version"], native["sha256"]) != (
                runtime["methods_revision"], runtime["methods_version"], runtime["methods_library_sha256"]):
            raise ValueError(f"{case['id']}: the Rust SDK library differs from the native C++ archive")
        digest = hashlib.sha256(raw).hexdigest()
        job = {"id": case["id"], "input": binary, "dataset": dataset, "query": matrix_identity(digest),
               "width": values.shape[1], "ids": ids, "dsl": json.dumps(dsl, allow_nan=False),
               "envelope": json.dumps(envelope), "revision": runtime["methods_revision"], "version": runtime["methods_version"]}
        if native is None:
            job["methodsWasmSha256"] = wasm_digest
        else:
            job.update(method=METHOD, sha=digest, methods_version=runtime["methods_version"])
        jobs.append(job)
    return jobs, list(zip(entries, paths, strict=True))


def stage_results(out, core, node, jobs, cases, measured, archive_dir, route, language, host):
    """Archive the replayed comparison and retain its original Core results bundle."""
    sources = iter(read_archives([path for _, paths in cases for path in paths], core, node))
    checks, receipts, copies = [], [], []
    destination = out / "comparison-receipts" / METHOD
    destination.parent.mkdir()
    run_id = f"core-{route}-affine-stack"
    for (item, (primary_path, _)), job, report in zip(cases, jobs, measured, strict=True):
        primary, cpp = next(sources), next(sources)
        primary["dataset"] = archived_dataset(primary_path, primary["datasetSha256"])
        identifier = job["id"]
        archive = archive_dir / f"{identifier}.n4a"
        chart = read_chart(archive, report["archiveSha256"])
        result, = chart["record"]["procedure_results"]
        runtime = {**host,
                   "build_profile": "dev-release", "methods_revision": job["revision"], "methods_version": job["version"],
                   "host_chart_sha256": chart["sha256"], "result_fingerprint": result["result_fingerprint"],
                   "cpp_archive_sha256": cpp["sha256"], "input_archive_sha256": primary["sha256"],
                   "dataset_sha256": primary["datasetSha256"], "cold_replay": True}
        if language == "JavaScript":
            runtime.update(hostModuleSha256=report["hostModuleSha256"], methodsWasmSha256=report["methodsWasmSha256"])
        prediction, delta = chart_prediction(primary, cpp, chart, runtime)
        if result["outputs"] != report["outputs"] or chart["recipe"]["dsl"] != json.loads(job["dsl"]):
            raise ValueError(f"{identifier}: the {route} chart differs from the archived scenario")
        if not 0 <= delta <= item["tolerance"]:
            raise ValueError(f"{identifier}: {route} predictions differ from C++ by {delta:.17g}")
        checks.append({"scenario": identifier, "max_abs_vs_cpp": delta, "cppArchiveSha256": cpp["sha256"],
                       "ownerArchiveSha256": chart["sha256"], "coldReplayExact": True})
        source = primary["recipe"]
        step = {**source["pipeline"][-1], "operator": f"n4m:{METHOD}"}
        recipe = {**source, "profile": PROFILE, "language": language, "engine": runtime["engine"],
                  "pipeline": [*source["pipeline"][:-1], step], "dag_recipe": chart["recipe"]}
        run = {"id": run_id, "mode": "in-n4a", "role": "binding", "recipe": recipe, "runtime": runtime, "outputs": [prediction]}
        left = primary_path.stem
        rule = {"left": left, "right": run_id, "metric": "max_abs", "tolerance": item["tolerance"]}
        edge = recompute(rule, {left: primary["result"], run_id: {"outputs": [prediction]}})
        receipts.append({"id": identifier, "inputs": primary["dataset"], "runs": [run],
                         "comparisons": [{**edge, "comparison_kind": "host_vs_same_build_pipeline",
                                          "left_archive_sha256": primary["sha256"]}]})
        copies.append((archive, owner_archive(destination / identifier / f"{run_id}.n4a")))
    collect({"method_id": METHOD, "cases": receipts}, "learner", destination, core, node)
    for archive, target in copies:
        shutil.copyfile(archive, target)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preview", "core-root", "dag-scripts", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    for flag in ("methods-dist", "dag-chart", "rust-driver", "methods-library"):
        parser.add_argument(f"--{flag}", type=Path)
    parser.add_argument("--host", choices=("wasm", "rust-linked", "rust-dynamic", "octave"), default="wasm")
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    wasm = args.host == "wasm"
    octave = args.host == "octave"
    if wasm and (args.methods_dist is None or args.dag_chart is None):
        parser.error("The WASM host requires --methods-dist and --dag-chart")
    if octave and args.methods_library is None:
        parser.error("The Octave host requires --methods-library")
    if not (wasm or octave) and (args.rust_driver is None or args.methods_library is None):
        parser.error("The Rust host requires --rust-driver and --methods-library")
    output = args.out.resolve()
    output.mkdir(parents=True)
    core = args.core_root.resolve() / "src/index.js"
    if wasm:
        digest = hashlib.sha256((args.methods_dist / "n4m.wasm").read_bytes()).hexdigest()
        jobs, cases = workload(args.preview, core, args.node, args.dag_scripts, output, controller=CONTROLLER, wasm_digest=digest)
        write_json(output / "workload.json", jobs)
        command = [args.node, str(DRIVER), str(args.core_root.resolve()), str(args.methods_dist.resolve()),
                   str(args.dag_chart.resolve()), str(output)]
        host = {"engine": "core-wasm-procedure-chart", "entrypoint": "runProcedureCharts",
                "execution_api": "runProcedureCharts/reproduceProcedureChartResults"}
        report_prefix, archive_dir, language = "wasm", output / "wasm", "JavaScript"
    else:
        library = args.methods_library.resolve(strict=True)
        native = native_identity(library)
        controller = OCTAVE_CONTROLLER if octave else RUST_CONTROLLER
        jobs, cases = workload(args.preview, core, args.node, args.dag_scripts, output, controller=controller, native=native)
        write_json(output / "initial-workload.json", jobs)
        report_prefix, archive_dir = "initial", output / "initial-archives"
        if octave:
            language = "Octave"
            host = {"engine": "dag-ml-octave-procedure-chart", "entrypoint": "execute_phase_in_process",
                    "execution_api": "execute_phase_in_process/validate_initial_full_refit_procedure_record_json"}
            for mode in ("run", "replay"):
                host.update(octave_measure(output, args.dag_scripts.resolve().parent, args.core_root.resolve(),
                                            args.node, mode, library, entry=OCTAVE_DRIVER, operators=(OPERATOR,)))
        else:
            language = "Rust"
            driver = args.rust_driver.resolve(strict=True)
            command = [str(driver), str(output), str(library)]
            host = {"engine": "core-rust-procedure-chart", "entrypoint": "run_procedure_charts_with_host",
                    "execution_api": "run_procedure_charts_with_host/reproduce_procedure_chart_results_with_host",
                    "methods_binding_linkage": args.host.removeprefix("rust-"), "native_library_sha256": native["sha256"],
                    "hostModuleSha256": hashlib.sha256(driver.read_bytes()).hexdigest()}
    if not octave:
        for mode in ("run", "replay"):
            subprocess.run([*command, mode], check=True)
    measured = read_json(output / f"{report_prefix}-run.json")
    if measured != read_json(output / f"{report_prefix}-replay.json"):
        raise ValueError(f"An archived {args.host} execution differs from its cold replay")
    if not wasm:
        if not octave and any(result["linkage"] != host["methods_binding_linkage"] for result in measured):
            raise ValueError(f"Expected a {host['methods_binding_linkage']} Rust SDK build")
        measured = [{**result, "archiveSha256": result["archive_sha256"]} for result in measured]
    checks = stage_results(output, core, args.node, jobs, cases, measured, archive_dir, args.host, language, host)
    write_json(output / "verification.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
