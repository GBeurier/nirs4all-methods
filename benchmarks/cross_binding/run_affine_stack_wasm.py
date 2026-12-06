# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Reproduce affine stack compression from the archived C++ scenarios in Core WASM."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.affine_stack_host_evidence import (
    CONTROLLER,
    METHOD,
    OPERATOR,
    PROFILE,
    archived_dataset,
    archived_parameters,
    chart_prediction,
    owner_archive,
)
from benchmarks.cross_binding.host_diagnostic_charts import matrix_identity, read_json
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.procedure_chart_attestation import read_chart

DRIVER = Path(__file__).with_name("qualification_drivers") / "core_wasm_affine_stack.mjs"
RUN = "core-wasm-affine-stack"


def workload(preview, core, node, methods_dist, dag_scripts, out):
    """Preserve the exact held-out rows and bind them and the recipe to the source dataset."""
    sys.path.insert(0, str(dag_scripts))
    from qualify_raw_procedures_python import build_dsl, canonical, dag_ml, relations

    entries = read_json(preview / "index.json")[METHOD]["cases"]
    paths = [(preview / case["native"], preview / case["cppReference"]["archive"]) for case in entries]
    records = iter(read_archives([path for pair in paths for path in pair], core, node))
    wasm_digest = hashlib.sha256((methods_dist / "n4m.wasm").read_bytes()).hexdigest()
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
        step["metadata"]["controller_id"] = CONTROLLER
        step["terminal_procedures"] = [{"name": "prediction", "operator": OPERATOR, "input_port": "x", "params": parameters}]
        runtime = cpp["run"]["runtime"]
        jobs.append({"id": case["id"], "input": binary, "dataset": dataset,
                     "query": matrix_identity(hashlib.sha256(raw).hexdigest()), "width": values.shape[1], "ids": ids,
                     "dsl": json.dumps(dsl, allow_nan=False), "envelope": json.dumps(envelope),
                     "revision": runtime["methods_revision"], "version": runtime["methods_version"],
                     "methodsWasmSha256": wasm_digest})
    return jobs, list(zip(entries, paths, strict=True))


def stage_results(out, core, node, jobs, cases):
    """Archive the replayed comparison and retain its original Core results bundle."""
    measured = read_json(out / "wasm-run.json")
    if measured != read_json(out / "wasm-replay.json"):
        raise ValueError("An archived WASM execution differs from its cold replay")
    sources = iter(read_archives([path for _, paths in cases for path in paths], core, node))
    checks, receipts, copies = [], [], []
    destination = out / "comparison-receipts" / METHOD
    destination.parent.mkdir()
    for (item, (primary_path, _)), job, report in zip(cases, jobs, measured, strict=True):
        primary, cpp = next(sources), next(sources)
        primary["dataset"] = archived_dataset(primary_path, primary["datasetSha256"])
        identifier = job["id"]
        archive = out / "wasm" / f"{identifier}.n4a"
        chart = read_chart(archive, report["archiveSha256"])
        result, = chart["record"]["procedure_results"]
        runtime = {"engine": "core-wasm-procedure-chart", "entrypoint": "runProcedureCharts",
                   "execution_api": "runProcedureCharts/reproduceProcedureChartResults",
                   "build_profile": "dev-release", "methods_revision": job["revision"], "methods_version": job["version"],
                   "hostModuleSha256": report["hostModuleSha256"], "methodsWasmSha256": report["methodsWasmSha256"],
                   "host_chart_sha256": chart["sha256"], "result_fingerprint": result["result_fingerprint"],
                   "cpp_archive_sha256": cpp["sha256"], "input_archive_sha256": primary["sha256"],
                   "dataset_sha256": primary["datasetSha256"], "cold_replay": True}
        prediction, delta = chart_prediction(primary, cpp, chart, runtime)
        if result["outputs"] != report["outputs"] or chart["recipe"]["dsl"] != json.loads(job["dsl"]):
            raise ValueError(f"{identifier}: the WASM chart differs from the archived scenario")
        if not 0 <= delta <= item["tolerance"]:
            raise ValueError(f"{identifier}: WASM predictions differ from C++ by {delta:.17g}")
        checks.append({"scenario": identifier, "max_abs_vs_cpp": delta, "cppArchiveSha256": cpp["sha256"],
                       "wasmArchiveSha256": chart["sha256"], "coldReplayExact": True})
        source = primary["recipe"]
        step = {**source["pipeline"][-1], "operator": f"n4m:{METHOD}"}
        recipe = {**source, "profile": PROFILE, "language": "JavaScript", "engine": runtime["engine"],
                  "pipeline": [*source["pipeline"][:-1], step], "dag_recipe": chart["recipe"]}
        run = {"id": RUN, "mode": "in-n4a", "role": "binding", "recipe": recipe, "runtime": runtime, "outputs": [prediction]}
        left = primary_path.stem
        rule = {"left": left, "right": RUN, "metric": "max_abs", "tolerance": item["tolerance"]}
        edge = recompute(rule, {left: primary["result"], RUN: {"outputs": [prediction]}})
        receipts.append({"id": identifier, "inputs": primary["dataset"], "runs": [run],
                         "comparisons": [{**edge, "comparison_kind": "host_vs_same_build_pipeline",
                                          "left_archive_sha256": primary["sha256"]}]})
        copies.append((archive, owner_archive(destination / identifier / f"{RUN}.n4a")))
    collect({"method_id": METHOD, "cases": receipts}, "learner", destination, core, node)
    for archive, target in copies:
        shutil.copyfile(archive, target)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("preview", "core-root", "methods-dist", "dag-chart", "dag-scripts", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True)
    core = args.core_root.resolve() / "src/index.js"
    jobs, cases = workload(args.preview, core, args.node, args.methods_dist, args.dag_scripts, output)
    write_json(output / "workload.json", jobs)
    for mode in ("run", "replay"):
        subprocess.run([args.node, str(DRIVER), str(args.core_root.resolve()), str(args.methods_dist.resolve()),
                        str(args.dag_chart.resolve()), str(output), mode], check=True)
    checks = stage_results(output, core, args.node, jobs, cases)
    write_json(output / "verification.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
