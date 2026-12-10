# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and reproduce terminal diagnostic pipelines through the Octave binding."""

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

from benchmarks.cross_binding.host_diagnostic_charts import (
    CONTROLLER_IDS,
    DEFAULT_METHODS,
    METHODS,
    collect_receipts,
    independently_compare,
    matrix_identity,
    read_json,
    signed_controller_version,
    workload,
)
from benchmarks.cross_binding.pipeline_qualification import write_json
from benchmarks.cross_binding.procedure_chart_attestation import read_chart

DRIVERS = Path(__file__).with_name("qualification_drivers")
ENTRY = DRIVERS / "octave_diagnostic_charts.m"
BINDING = "octave"


def measure(out: Path, dag: Path, core: Path, node: str, mode: str, library: Path, *,
            entry: Path = ENTRY, operators: tuple[str, ...] = tuple(f"n4m:{method}" for method in METHODS)) -> dict:
    """Run the Octave operator in the DAG scheduler and seal or replay its original record."""
    from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source

    use_dag_source(dag)
    from benchmarks.cross_binding.qualify_procedure_hosts_r_octave import HostWorker, capture
    from benchmarks.cross_binding.qualify_raw_procedures_python import dag_ml, manifest

    dispatcher = dag / "examples/adapters/octave_methods_roles_adapter.m"
    jobs = read_json(out / "initial-workload.json")
    runtime = {"dag_version": version("dag-ml"), "native_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
               "hostModuleSha256": hashlib.sha256(entry.read_bytes() + dispatcher.read_bytes()).hexdigest()}
    archive_dir = out / "initial-archives"
    archive_dir.mkdir(exist_ok=True)
    pack, results = [], []
    for job in jobs:
        identifier, method = job["id"], job["method"]
        work = out / f"octave-{mode}" / identifier
        work.mkdir(parents=True)
        source = work / Path(job["input"]).name
        copyfile(out / job["input"], source)
        path = archive_dir / f"{identifier}.n4a"
        library_version = job["methods_version"]
        controller_version = signed_controller_version(BINDING, library_version, runtime)
        dsl, envelope = json.loads(job["dsl"]), json.loads(job["envelope"])
        ids = job["ids"]
        manifests = manifest(dsl, controller_version, list(operators))
        manifests[0]["controller_id"] = CONTROLLER_IDS[BINDING]
        package_id = f"package:n4m.initial.{identifier}"
        if mode == "replay":
            original = read_chart(path)
            if (original["recipe"] != {"dsl": dsl, "training_envelope": envelope}
                    or original["training_sample_ids"] != ids or original["controllers"] != manifests
                    or original["artifacts"]["input.procedure-x"]["identity"] != matrix_identity(job["sha"])):
                raise ValueError(f"{identifier}: the sealed recipe or input differs from the original protocol")
            dsl, envelope, manifests = original["recipe"]["dsl"], original["recipe"]["training_envelope"], original["controllers"]
        audit_path = work / "lifecycle.jsonl"
        config = {"manifest": manifests[0], "trusted_manifest": manifests[0], "audit_path": str(audit_path),
                  "source": {"source_id": "x", "sample_ids": ids, "rows": {"encoding": "binary64-le-row-major",
                             "file": source.name, "sha256": job["sha"], "shape": [len(ids), job["width"]]}}}
        with HostWorker(BINDING, config, work, octave_entry=entry) as worker:
            if (worker.runtime["library_sha256"] != runtime["native_library_sha256"]
                    or worker.runtime["controller_version"] != controller_version):
                raise ValueError(f"{identifier}: the Octave adapter loaded a different runtime")
            runtime["octave_version"] = worker.runtime["octave"]
            runtime["host_description"] = f"GNU Octave {worker.runtime['octave']} with the Methods diagnostic controller"
            outcome = capture(worker, dsl, envelope, manifests, ids, package_id)
            audited, = (json.loads(line) for line in audit_path.read_text().splitlines())
            if (worker.artifact_calls or outcome["initial_full_refit_package"]["artifacts"]
                    or audited["x_sha256"] != job["sha"] or audited["sample_ids"] != ids):
                raise ValueError(f"{identifier}: the Octave procedure loaded fitted artifacts or received different rows")
        record = outcome["procedure_record"]
        (result,) = record["procedure_results"]
        record_text = json.dumps(record, allow_nan=False)
        package_text = json.dumps(outcome["initial_full_refit_package"], allow_nan=False)
        dag_ml.validate_initial_full_refit_procedure_record_json(record_text, package_text)
        if mode == "run":
            pack.append({"path": str(path), "run": {"recordJson": record_text, "dslJson": job["dsl"],
                         "trainingEnvelopeJson": job["envelope"], "controllerManifestsJson": json.dumps(manifests),
                         "trainingSampleIdsJson": json.dumps(ids)}, "inputs": [{"id": "dataset", "identity": job["dataset"]},
                         {"id": "procedure-x", "identity": matrix_identity(job["sha"])}]})
        else:
            dag_ml.validate_initial_full_refit_procedure_record_json(json.dumps(original["record"]), package_text, record_text)
        results.append({"method": method, "id": identifier, "outputs": result["outputs"],
                        "controller_version": controller_version})
        print(f"{identifier}: pass", flush=True)
    if pack:
        requests = out / "octave-seal.json"
        write_json(requests, pack)
        subprocess.run([node, str(DRIVERS / "seal_diagnostic_charts.mjs"), str(core / "src/index.js"), str(requests)], check=True)
    for result in results:
        archive = archive_dir / f"{result['id']}.n4a"
        result["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    write_json(out / f"initial-{mode}.json", results)
    return runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("preview", "dag-source", "core-root", "methods-library", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", choices=METHODS, action="append", help="Diagnostic method ID, repeatable")
    parser.add_argument("--native-evidence", type=Path, help="Verified standalone Preflight and Tree SHAP results")
    parser.add_argument("--cold-replay", action="store_true", help=argparse.SUPPRESS)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    out, dag, core, library = (p.resolve() for p in (args.out, args.dag_source, args.core_root, args.methods_library))
    if args.cold_replay:
        measure(out, dag, core, args.node, "replay", library)
        return 0
    out.mkdir(parents=True)
    jobs = workload(args.preview, out, dag / "scripts", BINDING, tuple(args.method or DEFAULT_METHODS))
    write_json(out / "initial-workload.json", jobs)
    runtime = measure(out, dag, core, args.node, "run", library)
    with (out / "initial-replay.log").open("w") as log:
        subprocess.run([sys.executable, "-m", __spec__.name, *argv, "--cold-replay"], check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    rows = independently_compare(args.preview, args.native_evidence, out, jobs, core / "src/index.js", args.node)
    write_json(out / "initial-independent.json", rows)
    passing = sum(all(field["status"] == "pass" for fields in row["checks"].values() for field in fields) for row in rows)
    if passing == len(rows):
        collect_receipts(args.preview, out, core, args.node, jobs, BINDING, runtime)
    print(json.dumps({"executed": len(rows), "passing": passing}))
    return int(passing != len(rows))


if __name__ == "__main__":
    raise SystemExit(main())
