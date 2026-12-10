#!/usr/bin/env python3
"""Live qualification of DAG-ML terminal generic Methods procedures.

Runs a real nirs4all regression dataset through a DAG-ML initial full refit
whose model node (Methods SNV + PLS) declares terminal Methods diagnostics on
its transformed-feature port. Every numerical value comes from the loaded
Methods library through its C ABI; the script compares DAG-ML results bit for
bit with direct Methods calls that bypass DAG-ML.

It then checks the two archive paths separately:

- results-only: a downloadable archive holding the procedure record, the
  declared recipe (DSL, controller manifests, training envelope) and the input
  file digests, never fitted state. A fresh process re-fits the recipe from the
  stored inputs and DAG-ML requires its record to reproduce the archived one
  exactly;
- full package: the package holds the fitted Methods states; a fit-free PREDICT
  replay hydrates them.

It also checks explicit refusals: forged and re-fingerprinted records,
non-admitted or malformed procedure IDs, a different Methods runtime, and
misaligned results.

Required environment: ``N4M_LIB_PATH`` (pinned ``libn4m.so``), the Methods
Python binding and this worktree's ``dag_ml`` wheel on ``PYTHONPATH``.

Usage: qualify_terminal_procedures_python.py --dataset DIR --evidence DIR
       [--expect-lib-sha256 HEX] [--expect-revision PREFIX]
       [--alternate-runtime LIB]... [--incompatible-runtime LIB]...
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import dag_ml  # noqa: E402
from benchmarks.cross_binding.diagnostic_dag_source import dag_source  # noqa: E402

sys.path.insert(0, str(dag_source() / "examples" / "adapters"))
from methods_procedure_python_controller import (  # noqa: E402
    PROCEDURE_REPRESENTATION,
    MethodsProcedureHost,
    admitted_procedures,
    procedure_outputs,
)

CONTROLLER = "controller:methods.python.procedure-host"
NODE = "model:snv_pls"
PACKAGE_ID = "package:qualification.terminal-procedures"
PROCEDURES = [
    {"name": "hotelling_t2", "operator": "n4m:utilities.hotelling_t2",
     "input_port": "x_transformed", "params": {"n_components": 3, "alpha": 0.05}},
    {"name": "q_residuals", "operator": "n4m:utilities.q_residuals",
     "input_port": "x_transformed", "params": {"n_components": 3}},
    {"name": "local_density", "operator": "n4m:diagnostics.local_density",
     "input_port": "x_transformed", "params": {"n_neighbors": 10}},
    {"name": "noise_proxy", "operator": "n4m:diagnostics.spectral_noise_proxy",
     "input_port": "x_transformed", "params": {}},
]
LEAKAGE = {"split_unit": "sample", "forbid_origin_cross_fold": True,
           "allow_observation_split_with_shared_target": False,
           "require_group_ids": False, "unsafe_flags": []}
AGGREGATION = {"aggregation_level": "sample", "method": "mean", "weights": "none",
               "emit_parallel_metrics": True, "selection_metric_level": "sample",
               "store_raw_predictions": True, "store_aggregated_predictions": True}
DATA_FILES = ("Xcal", "Ycal", "Xval", "Yval")
ARCHIVE_MEMBERS = ["procedure_record.json", "recipe/dsl.json", "recipe/controller_manifests.json",
                   "recipe/training_envelope.json", "recipe/inputs.json"]
FITTED_KEYS = {"states", "artifacts", "artifact", "raw_artifact_payloads", "artifact_handles"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load(path: Path) -> np.ndarray:
    with gzip.open(path, "rt") as handle:
        return np.loadtxt(handle, delimiter=";", ndmin=2)


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def refused(call: Any, needle: str) -> str:
    try:
        call()
    except Exception as error:  # noqa: BLE001 - every refusal is asserted by message.
        text = f"{type(error).__name__}: {error}"
        check(needle in text, f"refusal lacks `{needle}`: {text[:2000]}")
        return text.splitlines()[0][:600] if "Traceback" not in text else text[-600:]
    raise AssertionError(f"expected a refusal containing `{needle}`")


def keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | set().union(*(keys(v) for v in value.values()))
    if isinstance(value, list):
        return set().union(*(keys(v) for v in value)) if value else set()
    return set()


# --- Independent re-implementation of the documented digests ----------------

def tcv1(value: Any) -> str:
    """DAG-ML TCV1 typed canonical fingerprint (independent implementation)."""
    def length(n: int) -> bytes:
        return struct.pack(">Q", n)

    def enc(item: Any) -> bytes:
        if item is None:
            return b"N"
        if type(item) is bool:
            return b"T" if item else b"F"
        if type(item) is int:
            raw = str(item).encode()
            return b"I" + length(len(raw)) + raw
        if type(item) is float:
            assert math.isfinite(item)
            return b"D" + struct.pack(">d", 0.0 if item == 0.0 else item)
        if type(item) is str:
            raw = unicodedata.normalize("NFC", item).encode()
            return b"S" + length(len(raw)) + raw
        if type(item) is list:
            return b"A" + length(len(item)) + b"".join(enc(v) for v in item)
        pairs = sorted(((unicodedata.normalize("NFC", k), v) for k, v in item.items()),
                       key=lambda pair: pair[0].encode())
        return b"O" + length(len(pairs)) + b"".join(enc(k) + enc(v) for k, v in pairs)
    return hashlib.sha256(b"DAGML-TCV1\0" + enc(value)).hexdigest()


def _f64_bits(value: Any) -> bytes:
    if value == "NaN":
        return struct.pack(">Q", 0x7FF8000000000000)
    number = {"Infinity": math.inf, "-Infinity": -math.inf}.get(value, value)
    return struct.pack(">d", float(number))


def result_fingerprint(result: dict[str, Any]) -> str:
    """Documented procedure result digest, recomputed without DAG-ML."""
    preimage = {key: result[key] for key in (
        "output_id", "node_id", "port_name", "phase", "operator", "input_port", "params", "sample_ids")}
    # Reference roles enter the identity only when bound, so X-only digests are unchanged.
    preimage.update({key: result[key] for key in ("role_inputs", "role_sample_ids") if result.get(key)})
    identity = tcv1(preimage)
    hasher = hashlib.sha256(b"DAGML-PROCEDURE-RESULT-V1\0" + identity.encode())
    tags = {"double_matrix": 0, "int_vector": 1, "int64_vector": 2, "scalar": 3, "string_vector": 4}
    hasher.update(struct.pack(">Q", len(result["outputs"])))
    for output in result["outputs"]:
        name = output["name"].encode()
        hasher.update(bytes([tags[output["kind"]]]) + struct.pack(">Q", len(name)) + name)
        kind = output["kind"]
        if kind == "scalar":
            hasher.update(_f64_bits(output["value"]))
        elif kind == "double_matrix":
            hasher.update(struct.pack(">QQ", output["rows"], output["cols"]))
            for row in output["values"]:
                for value in row:
                    hasher.update(_f64_bits(value))
        elif kind in ("int_vector", "int64_vector"):
            fmt = ">i" if kind == "int_vector" else ">q"
            hasher.update(struct.pack(">Q", len(output["values"])))
            for value in output["values"]:
                hasher.update(struct.pack(fmt, int(value)))
        else:
            hasher.update(struct.pack(">Q", len(output["values"])))
            for value in output["values"]:
                raw = value.encode()
                hasher.update(struct.pack(">Q", len(raw)) + raw)
    return hasher.hexdigest()


def refingerprint(record: dict[str, Any], results: bool) -> dict[str, Any]:
    if results:
        for result in record["procedure_results"]:
            result["result_fingerprint"] = result_fingerprint(result)
    record["record_fingerprint"] = tcv1({k: v for k, v in record.items() if k != "record_fingerprint"})
    return record


# --- Recipe -----------------------------------------------------------------

class Dataset:
    def __init__(self, directory: Path) -> None:
        self.files = {name: directory / f"{name}.csv.gz" for name in DATA_FILES}
        self.hashes = {name: sha256_file(path) for name, path in self.files.items()}
        self.x_cal, self.y_cal = load(self.files["Xcal"]), load(self.files["Ycal"])[:, 0]
        self.x_val = load(self.files["Xval"])
        check(len(self.y_cal) == len(self.x_cal) and self.x_cal.shape[1] == self.x_val.shape[1],
              "dataset shapes disagree")
        self.cal_ids = [f"cal:{i:04d}" for i in range(1, len(self.x_cal) + 1)]
        self.val_ids = [f"val:{i:04d}" for i in range(1, len(self.x_val) + 1)]
        self.rows = {**dict(zip(self.cal_ids, self.x_cal)), **dict(zip(self.val_ids, self.x_val))}
        self.y_rows = dict(zip(self.cal_ids, self.y_cal))


def relations(ids: list[str]) -> dict[str, Any]:
    return {"records": [{"observation_id": f"obs:{sample}", "sample_id": sample} for sample in ids]}


def training_envelope(data: Dataset) -> dict[str, Any]:
    training_relations = relations(data.cal_ids)
    return {
        "schema_version": 1,
        "schema_fingerprint": digest({"source": "nir", "dtype": "float64", "width": data.x_cal.shape[1]}),
        "plan_fingerprint": digest({"dataset": "nirs4all/examples/sample_data/regression",
                                    "files": data.hashes}),
        "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training_relations)),
        "coordinator_relations": training_relations,
        "data_content_fingerprint": data.hashes["Xcal"], "target_content_fingerprint": data.hashes["Ycal"],
    }


def envelope_with_cohort(base: dict[str, Any], ids: list[str], content: str) -> dict[str, Any]:
    return dag_ml.attach_predict_cohort_to_envelope(base, {
        "role": "inference", "relations": relations(ids), "target_names": ["y"],
        "data_content_fingerprint": content, "target_content_fingerprint": None,
    }).to_dict()


def build_dsl(envelope: dict[str, Any], procedures: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "dsl:qualification.terminal-procedures",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:qualification.terminal-procedures",
        "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
        "data_bindings": [{
            "node_id": NODE, "input_name": "x", "request_id": "nirs4all.regression.x",
            "schema_fingerprint": envelope["schema_fingerprint"],
            "plan_fingerprint": envelope["plan_fingerprint"],
            "relation_fingerprint": envelope["relation_fingerprint"],
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["nir"], "require_relations": True,
        }],
        "steps": [{
            "kind": "model", "id": NODE, "operator": {"type": "MethodsSnvPls"},
            "params": {"n_components": 5}, "metadata": {"controller_id": CONTROLLER},
            "data_output_ports": [{"name": "x_transformed", "representation": "tabular_numeric"}],
            "terminal_procedures": procedures,
        }],
    }


def manifest(dsl: dict[str, Any], controller_version: str, admitted: list[str], *,
             procedure_port: bool = True) -> list[dict[str, Any]]:
    node = dag_ml.compile_pipeline_dsl_artifact(dsl).graph.to_dict()["nodes"][0]
    outputs = [p for p in node["ports"]["outputs"] if p.get("representation") != PROCEDURE_REPRESENTATION]
    if procedure_port:
        # One `many` metric port implements every declared procedure port.
        outputs.append({"name": "procedures", "kind": "metric", "representation": PROCEDURE_REPRESENTATION,
                        "cardinality": "many", "unit_level": None, "alignment_key": None,
                        "target_level": None, "description": ""})
    return [{
        "controller_id": CONTROLLER, "controller_version": controller_version, "operator_kind": "model",
        "priority": 0, "supported_phases": ["REFIT", "PREDICT"],
        "input_ports": node["ports"]["inputs"], "output_ports": outputs, "data_requirements": None,
        "capabilities": ["deterministic", "thread_safe", "emits_predictions", "emits_artifacts", "stateful"],
        "fit_scope": "fold_train", "rng_policy": "uses_core_seed", "artifact_policy": "serializable",
        "terminal_procedures": admitted,
    }]


def refit(host: MethodsProcedureHost, dsl: dict[str, Any], envelope: dict[str, Any],
          manifests: Any, training_ids: list[str], package_id: str = PACKAGE_ID) -> dict[str, Any]:
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, envelope, manifests, host, "REFIT", training_sample_ids=training_ids,
        package_id=package_id, artifact_callback=host.artifact_callback))


# --- Subprocess modes: a fresh process with the runtime of N4M_LIB_PATH -------

def mode_refit_from_archive(args: argparse.Namespace, out: dict[str, Any]) -> None:
    """Cold re-fit of the archived recipe from the stored inputs."""
    with zipfile.ZipFile(args.archive) as archive:
        check(sorted(archive.namelist()) == sorted(ARCHIVE_MEMBERS), "unexpected archive members")
        read = lambda name: archive.read(name).decode()  # noqa: E731
        record_json, dsl = read("procedure_record.json"), json.loads(read("recipe/dsl.json"))
        manifests = json.loads(read("recipe/controller_manifests.json"))
        envelope, inputs = json.loads(read("recipe/training_envelope.json")), json.loads(read("recipe/inputs.json"))
    data = Dataset(args.dataset)
    check(data.hashes == inputs["sha256"], "stored inputs differ from the archived input digests")
    record = json.loads(record_json)
    dag_ml.validate_initial_full_refit_procedure_record_json(record_json)
    host = MethodsProcedureHost(CONTROLLER, data.rows, data.y_rows)
    out.update({"runtime": host.runtime, "archived_controller_version": manifests[0]["controller_version"]})
    if args.redeclare_runtime:
        # An honest host on another runtime declares its own identity.
        for entry in manifests:
            entry["controller_version"] = host.controller_version
    fresh = refit(host, dsl, envelope, manifests, record["training_sample_ids"],
                  package_id=f"{PACKAGE_ID}.refit")
    fresh_json = json.dumps(fresh["procedure_record"])
    Path(args.out).with_suffix(".record.json").write_text(fresh_json)
    out["fresh_record_fingerprint"] = fresh["procedure_record"]["record_fingerprint"]
    out["outputs_bitwise_equal"] = [
        a["outputs"] == b["outputs"]
        for a, b in zip(record["procedure_results"], fresh["procedure_record"]["procedure_results"], strict=True)]
    dag_ml.validate_initial_full_refit_procedure_record_json(record_json, None, fresh_json)
    out["reproduced"] = True


def mode_replay_package(args: argparse.Namespace, out: dict[str, Any]) -> None:
    """Cold fit-free replay of a full package on the holdout cohort."""
    data = Dataset(args.dataset)
    package_json = Path(args.package).read_text()
    package = json.loads(package_json)
    envelope = envelope_with_cohort(package["training_envelope"], data.val_ids, data.hashes["Xval"])
    host = MethodsProcedureHost(CONTROLLER, data.rows, allow_fit=False)
    out["runtime"] = host.runtime
    replay = dag_ml.replay_initial_full_refit_in_process(
        package_json, envelope, host, {}, [o["output_id"] for o in package["procedure_outputs"]],
        "run:qualification.terminal-procedures.cold", artifact_callback=host.artifact_callback)
    out["results"] = len(replay["replay_outcome"]["procedure_results"])


def mode_probe(args: argparse.Namespace, out: dict[str, Any]) -> None:
    """Report the Methods runtime identity a fresh host declares."""
    out["runtime"] = MethodsProcedureHost(CONTROLLER, {}).runtime


def run_mode(mode: str, library: Path, extra: list[str], dataset: Path, out: Path) -> dict[str, Any]:
    """Run a mode in a fresh interpreter with another libn4m; capture its outcome."""
    env = {**os.environ, "N4M_LIB_PATH": str(library)}
    command = [sys.executable, __file__, "--mode", mode, "--dataset", str(dataset), "--out", str(out), *extra]
    completed = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    report = json.loads(out.read_text()) if out.exists() else {}
    report.update({"command": " ".join(command), "N4M_LIB_PATH": str(library), "exit": completed.returncode})
    if completed.returncode != 0:
        report["stderr_tail"] = completed.stderr.strip()[-700:]
    return report


# --- Main qualification -----------------------------------------------------

def main_qualification(args: argparse.Namespace) -> int:
    from n4m.roles import RolePipeline, method_class

    data = Dataset(args.dataset)
    probe = MethodsProcedureHost(CONTROLLER, data.rows, data.y_rows)
    runtime = probe.runtime
    if args.expect_lib_sha256:
        check(runtime["library_sha256"] == args.expect_lib_sha256, f"library {runtime} differs from the pin")
    if args.expect_revision:
        check(runtime["revision"].startswith(args.expect_revision), f"revision {runtime} differs from the pin")
    admitted = admitted_procedures()
    check({p["operator"] for p in PROCEDURES} <= set(admitted), "declared procedures are not all admitted")
    base = training_envelope(data)
    # The cohort relations arrive in reversed physical order: alignment is by identity.
    envelope = envelope_with_cohort(base, list(reversed(data.val_ids)), data.hashes["Xval"])
    dsl = build_dsl(envelope, PROCEDURES)
    manifests = manifest(dsl, runtime["controller_version"], admitted)
    args.evidence.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "methods_runtime": runtime, "admitted_procedures": admitted,
        "dag_ml": {"module": dag_ml.__file__},
        "dataset": {"path": str(args.dataset), "sha256": data.hashes, "x_cal": list(data.x_cal.shape),
                    "x_val": list(data.x_val.shape)},
        "procedures": PROCEDURES, "checks": [], "refusals": {}, "runtime_swaps": {},
    }

    # 1. Live REFIT through the DAG-ML scheduler and the host controller.
    host = MethodsProcedureHost(CONTROLLER, data.rows, data.y_rows)
    outcome = refit(host, dsl, envelope, manifests, data.cal_ids)
    package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
    check(host.fit_calls == 1 and len(host.tasks) == 1, "REFIT must invoke the host once")
    ordered = sorted(PROCEDURES, key=lambda p: f"output:{NODE}:{p['name']}")
    check([r["port_name"] for r in host.tasks[0]["terminal_procedures"]] == [p["name"] for p in ordered],
          "REFIT must request every declared procedure in binding order")
    package_json, record_json = json.dumps(package), json.dumps(record)
    dag_ml.validate_initial_full_refit_procedure_record_json(record_json)
    dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
    check([o["result_fingerprint"] for o in package["procedure_outputs"]]
          == [r["result_fingerprint"] for r in record["procedure_results"]],
          "the package closes each REFIT result digest")
    check(record["effective_plan"]["controller_manifests"][CONTROLLER]["controller_version"]
          == runtime["controller_version"], "the recipe names the loaded Methods runtime")
    evidence["checks"].append("package binds each ordered typed REFIT result digest; record validates "
                              "alone and against the package")

    # 2. Independent recomputation of the documented digests.
    check(tcv1({k: v for k, v in record.items() if k != "record_fingerprint"}) == record["record_fingerprint"],
          "independent TCV1 differs from record_fingerprint")
    check(all(result_fingerprint(r) == r["result_fingerprint"] for r in record["procedure_results"]),
          "independent result digest differs from DAG-ML")
    evidence["checks"].append("record and result digests recomputed independently from their documented spec")

    # 3. Direct Methods reference without DAG-ML: same recipe, same rows.
    steps = [("preprocessing.scatter.snv", {}), ("models.pls.pls_regression", {"n_components": 5})]
    reference = RolePipeline(steps).fit(data.x_cal, data.y_cal)
    z_cal = np.asarray(reference.transform(data.x_cal), dtype=float)

    def direct(spec: dict[str, Any], z: np.ndarray) -> list[dict[str, Any]]:
        method = spec["operator"].removeprefix("n4m:")
        return procedure_outputs(method_class(method)(**spec["params"]).run(z))

    summary = {}
    for spec, result in zip(ordered, record["procedure_results"], strict=True):
        check(result["output_id"] == f"output:{NODE}:{spec['name']}" and result["phase"] == "REFIT", "binding")
        check(result["sample_ids"] == data.cal_ids, "REFIT results keep the training identities in order")
        check(result["outputs"] == direct(spec, z_cal), f"{spec['name']} REFIT differs from direct Methods")
        summary[spec["name"]] = [(o["name"], o["kind"], [o["rows"], o["cols"]] if "rows" in o
                                  else len(o.get("values", [0]))) for o in result["outputs"]]
    import jsonschema

    schema = json.loads((dag_source() / "docs/contracts/node_result.schema.json").read_text())
    result_schema = {key: schema[key] for key in ("$schema", "$id", "$defs")}
    result_schema["$ref"] = "#/$defs/terminal_procedure_result"
    for result in record["procedure_results"]:
        jsonschema.validate({k: result[k] for k in ("port_name", "sample_ids", "outputs")}, result_schema)
    evidence["refit_outputs"] = summary
    evidence["checks"].append("REFIT outputs equal direct Methods calls bit for bit and satisfy the "
                              "published node_result schema")

    # 4. Downloadable results-only archive, and the separate full package.
    archive_path = args.evidence / "results_archive.zip"
    inputs = {"files": {name: f"{name}.csv.gz" for name in DATA_FILES}, "sha256": data.hashes}
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, text in [("procedure_record.json", record_json), ("recipe/dsl.json", json.dumps(dsl)),
                           ("recipe/controller_manifests.json", json.dumps(manifests)),
                           ("recipe/training_envelope.json", json.dumps(base)),
                           ("recipe/inputs.json", json.dumps(inputs))]:
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 5, 0, 0, 0))
            archive.writestr(info, text, compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive_path) as archive:
        members = {name: json.loads(archive.read(name)) for name in archive.namelist()}
    found = set().union(*(keys(value) for value in members.values())) & FITTED_KEYS
    check(not found, f"results archive carries fitted content: {found}")
    states = [bytes(state) for state in json.loads(bytes(next(iter(package["raw_artifact_payloads"].values()))))["states"]]
    archive_bytes = b"".join(zipfile.ZipFile(archive_path).read(n) for n in ARCHIVE_MEMBERS)
    check(not any(json.dumps(list(state[:32]), separators=(",", ":"))[1:-1].encode() in archive_bytes
                  for state in states), "results archive carries fitted state bytes")
    (args.evidence / "package.json").write_text(package_json)
    (args.evidence / "procedure_record.json").write_text(record_json)
    evidence["archive"] = {
        "results_archive_bytes": archive_path.stat().st_size, "members": sorted(members),
        "full_package_bytes": len(package_json), "record_fingerprint": record["record_fingerprint"],
        "package_fingerprint": package["package_fingerprint"],
        "effective_plan_fingerprint": record["effective_plan_fingerprint"]}
    evidence["checks"].append("results archive holds the record, recipe and input digests only: no "
                              "fitted state, artifact or payload; the fitted package is a separate file")

    # 5. Cold re-fit of the archived recipe in a fresh process: exact reproduction.
    library = Path(os.environ["N4M_LIB_PATH"])
    refit_report = run_mode("refit-from-archive", library, ["--archive", str(archive_path)], args.dataset,
                            args.evidence / "refit_pinned.json")
    check(refit_report["exit"] == 0 and refit_report.get("reproduced"), f"cold re-fit failed: {refit_report}")
    evidence["cold_refit"] = refit_report
    evidence["checks"].append("cold re-fit of the archived recipe from stored inputs reproduces every "
                              "result digest exactly (DAG-ML validation with reproduction)")

    # 6. Full-package path: fit-free PREDICT replay hydrates the fitted states.
    cold = MethodsProcedureHost(CONTROLLER, data.rows, allow_fit=False)
    prediction_id = package["outputs"][0]["output_id"]
    output_ids = [o["output_id"] for o in package["procedure_outputs"]]
    replay = dag_ml.replay_initial_full_refit_in_process(
        package_json, envelope, cold, {}, [prediction_id, *output_ids],
        "run:qualification.terminal-procedures.predict", artifact_callback=cold.artifact_callback)
    replayed = replay["replay_outcome"]
    check(cold.fit_calls == 0 and cold.artifact_calls == ["hydrate", "release"], "replay is fit-free")
    hydrated = RolePipeline.from_states(steps, [state for _, state, _ in reference.export_states()])
    ids = replayed["procedure_results"][0]["sample_ids"]
    check(sorted(ids) == data.val_ids, "replay covers exactly the attested holdout cohort")
    z_val = np.asarray(hydrated.transform(np.vstack([data.rows[s] for s in ids])), dtype=float)
    for spec, result in zip(ordered, replayed["procedure_results"], strict=True):
        check(result["phase"] == "PREDICT" and result["sample_ids"] == ids, "replay identity")
        check(result["outputs"] == direct(spec, z_val), f"{spec['name']} replay differs from direct Methods")
        check(result_fingerprint(result) == result["result_fingerprint"], "replay digest")
    train_envelope = envelope_with_cohort(base, data.cal_ids, data.hashes["Xcal"])
    again = MethodsProcedureHost(CONTROLLER, data.rows, allow_fit=False)
    resubstitution = dag_ml.replay_initial_full_refit_in_process(
        package_json, train_envelope, again, {}, output_ids,
        "run:qualification.terminal-procedures.training", artifact_callback=again.artifact_callback)
    for stored, result in zip(record["procedure_results"],
                              resubstitution["replay_outcome"]["procedure_results"], strict=True):
        check((result["sample_ids"], result["outputs"]) == (stored["sample_ids"], stored["outputs"]),
              f"{stored['port_name']} replay on the training rows differs from REFIT")
    evidence["full_package_replay"] = {"cohort_rows": len(ids), "first_ids": ids[:3],
                                       "outcome_fingerprint": replayed["outcome_fingerprint"]}
    evidence["checks"].append("full-package PREDICT replay (hydrates fitted states) equals direct Methods; "
                              "on the training rows it equals the REFIT record")

    # 7. Other Methods runtimes, each in a fresh process.
    for library_path in args.alternate_runtime:
        tag = hashlib.sha256(str(library_path).encode()).hexdigest()[:8]
        swaps = {
            "replay_full_package": run_mode("replay-package", library_path,
                                            ["--package", str(args.evidence / "package.json")],
                                            args.dataset, args.evidence / f"swap_{tag}_replay.json"),
            "refit_archived_recipe": run_mode("refit-from-archive", library_path,
                                              ["--archive", str(archive_path)], args.dataset,
                                              args.evidence / f"swap_{tag}_refit.json"),
            "refit_redeclared_runtime": run_mode("refit-from-archive", library_path,
                                                 ["--archive", str(archive_path), "--redeclare-runtime"],
                                                 args.dataset, args.evidence / f"swap_{tag}_redeclared.json"),
        }
        check(swaps["replay_full_package"]["exit"] != 0
              and "differs from the runtime that fitted this state" in swaps["replay_full_package"]["stderr_tail"],
              f"replay on {library_path} was not refused by runtime identity")
        check(swaps["refit_archived_recipe"]["exit"] != 0
              and "differs from the signed controller version" in swaps["refit_archived_recipe"]["stderr_tail"],
              f"re-fit on {library_path} was not refused by runtime identity")
        redeclared = swaps["refit_redeclared_runtime"]
        check(redeclared["exit"] != 0
              and "different recipe or controller identity" in redeclared["stderr_tail"],
              f"re-fit on {library_path} was accepted as a reproduction")
        evidence["runtime_swaps"][str(library_path)] = swaps
    for library_path in args.incompatible_runtime:
        # The Methods binding skips a library whose ABI it rejects and loads its
        # next candidate; the identity must name the library actually loaded.
        tag = hashlib.sha256(str(library_path).encode()).hexdigest()[:8]
        report = run_mode("probe", library_path, [], args.dataset, args.evidence / f"swap_{tag}_probe.json")
        actual = report.get("runtime", {})
        check(report["exit"] != 0 or actual.get("library_path") != str(library_path.resolve()),
              f"incompatible runtime {library_path} was loaded")
        check(report["exit"] != 0 or actual.get("controller_version") != runtime["controller_version"]
              or actual.get("library_sha256") == runtime["library_sha256"],
              "the declared identity must describe the loaded library, not the requested one")
        evidence["runtime_swaps"][str(library_path)] = {"probe": report}
    if args.alternate_runtime:
        evidence["checks"].append("another Methods runtime is refused: the host refuses hydration and tasks "
                                  "signed for another runtime; a re-fit that declares its own runtime is "
                                  "refused by DAG-ML as a reproduction")
    if args.incompatible_runtime:
        evidence["checks"].append("an ABI-incompatible Methods library is never claimed: the declared identity "
                                  "names the library the binding actually loaded")

    # 8. Forged, re-fingerprinted and mutated records (review counterexamples).
    def attempt(name: str, mutated: dict[str, Any], needle: str, with_package: bool = False,
                with_refit: bool = False) -> None:
        text = json.dumps(mutated)
        fresh = (args.evidence / "refit_pinned.record.json").read_text() if with_refit else None
        evidence["refusals"][name] = refused(
            lambda: dag_ml.validate_initial_full_refit_procedure_record_json(
                text, package_json if with_package else None, fresh), needle)

    stale = copy.deepcopy(record)
    stale["procedure_results"][0]["outputs"][0]["value"] = 0.0
    attempt("tampered_value_stale_fingerprint", stale, "fingerprint does not match")
    forged = copy.deepcopy(record)
    for result in forged["procedure_results"]:
        for output in result["outputs"]:
            if output["kind"] == "scalar" and isinstance(output["value"], float):
                output["value"] = 123456.0
            elif output["kind"] == "double_matrix":
                output["values"] = [[0.0 for _ in row] for row in output["values"]]
            elif output["kind"] in ("int_vector", "int64_vector"):
                output["values"] = [0 for _ in output["values"]]
    attempt("forged_values_record_refingerprinted", refingerprint(copy.deepcopy(forged), results=False),
            "differs from its result_fingerprint")
    fully = refingerprint(copy.deepcopy(forged), results=True)
    dag_ml.validate_initial_full_refit_procedure_record_json(json.dumps(fully))  # self-consistent forgery
    attempt("forged_values_fully_refingerprinted_vs_package", fully, "differs from its package", with_package=True)
    attempt("forged_values_fully_refingerprinted_vs_refit", fully, "re-fit differs at", with_refit=True)
    reordered = copy.deepcopy(record)
    reordered["procedure_results"][0]["outputs"].reverse()
    attempt("outputs_reversed_fully_refingerprinted", refingerprint(reordered, results=True),
            "differs from its package", with_package=True)
    dropped = copy.deepcopy(record)
    dropped["procedure_results"][0]["outputs"] = dropped["procedure_results"][0]["outputs"][:1]
    attempt("outputs_dropped_fully_refingerprinted", refingerprint(dropped, results=True),
            "differs from its package", with_package=True)
    signed = copy.deepcopy(record)
    signed["procedure_results"][0]["outputs"][0]["value"] = -0.0
    zero = copy.deepcopy(record)
    zero["procedure_results"][0]["outputs"][0]["value"] = 0.0
    refingerprint(zero, results=True)
    signed["procedure_results"][0]["result_fingerprint"] = zero["procedure_results"][0]["result_fingerprint"]
    signed["record_fingerprint"] = zero["record_fingerprint"]  # TCV1 cannot see the sign
    attempt("signed_zero_under_positive_zero_fingerprints", signed, "differs from its result_fingerprint")

    def javascript(value: Any) -> Any:
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, list):
            return [javascript(v) for v in value]
        if isinstance(value, dict):
            return {k: javascript(v) for k, v in value.items()}
        return value
    attempt("javascript_number_round_trip", javascript(copy.deepcopy(record)), "fingerprint does not match")

    # 9. Admission and identity refusals, before any dispatch.
    def refused_before_dispatch(name: str, procedures: list[dict[str, Any]], needle: str) -> None:
        probe_host = MethodsProcedureHost(CONTROLLER, data.rows, data.y_rows)
        candidate = build_dsl(envelope, procedures)
        evidence["refusals"][name] = refused(
            lambda: refit(probe_host, candidate, envelope, manifest(candidate, runtime["controller_version"],
                                                                   admitted), data.cal_ids), needle)
        check(probe_host.tasks == [] and probe_host.fit_calls == 0, f"{name} reached the controller")

    procedure = lambda operator: [{"name": "p", "operator": operator,  # noqa: E731
                                   "input_port": "x_transformed", "params": {}}]
    refused_before_dispatch("requires_y_not_admitted", procedure("n4m:diagnostics.regression_metrics"),
                            "is not admitted by controller")
    refused_before_dispatch("estimator_not_admitted", procedure("n4m:models.pls.pls_regression"),
                            "is not admitted by controller")
    refused_before_dispatch("unknown_method_not_admitted", procedure("n4m:not.a.method"),
                            "is not admitted by controller")
    for name, operator in [("path_like_method_id", "n4m:../../etc/passwd"),
                           ("bom_method_id", "n4m:utilities.hotelling﻿t2"),
                           ("non_methods_operator", "sklearn:PCA")]:
        evidence["refusals"][name] = refused(
            lambda operator=operator: dag_ml.compile_pipeline_dsl_artifact(build_dsl(envelope, procedure(operator))),
            "portable method ID")
    blind = MethodsProcedureHost(CONTROLLER, data.rows, data.y_rows)
    evidence["refusals"]["controller_without_procedure_port"] = refused(
        lambda: refit(blind, dsl, envelope, manifest(dsl, runtime["controller_version"], admitted,
                                                     procedure_port=False), data.cal_ids),
        "is not supported by controller")
    check(blind.tasks == [], "port refusal must precede dispatch")
    bad_manifest = manifest(dsl, runtime["controller_version"], admitted)
    bad_manifest[0]["terminal_procedures"] = ["n4m:utilities/hotelling_t2"]
    evidence["refusals"]["malformed_admitted_reference"] = refused(
        lambda: refit(MethodsProcedureHost(CONTROLLER, data.rows, data.y_rows), dsl, envelope, bad_manifest,
                      data.cal_ids), "portable method ID")

    class Misaligned(MethodsProcedureHost):
        def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
            result = super().__call__(task)
            for procedure_result in result["procedure_results"]:
                procedure_result["sample_ids"] = list(reversed(procedure_result["sample_ids"]))
            return result
    evidence["refusals"]["misaligned_result_rows"] = refused(
        lambda: refit(Misaligned(CONTROLLER, data.rows, data.y_rows), dsl, envelope, manifests, data.cal_ids),
        "did not receive the invocation rows in order")
    unknown = MethodsProcedureHost(CONTROLLER, data.rows, allow_fit=False)
    evidence["refusals"]["unknown_output_id"] = refused(
        lambda: dag_ml.replay_initial_full_refit_in_process(
            package_json, envelope, unknown, {}, [f"output:{NODE}:missing"], "run:qualification.unknown",
            artifact_callback=unknown.artifact_callback), "unknown initial full-refit output")
    check(unknown.tasks == [], "unknown output id must be refused before dispatch")

    (args.evidence / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True))
    sums = [f"{sha256_file(path)}  {path.name}" for path in sorted(args.evidence.iterdir())
            if path.is_file() and path.name != "SHA256SUMS"]
    (args.evidence / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps({"checks": evidence["checks"], "refusals": sorted(evidence["refusals"]),
                      "methods_runtime": runtime, "runtime_swaps": sorted(evidence["runtime_swaps"])}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--expect-lib-sha256")
    parser.add_argument("--expect-revision")
    parser.add_argument("--alternate-runtime", type=Path, action="append", default=[])
    parser.add_argument("--incompatible-runtime", type=Path, action="append", default=[])
    parser.add_argument("--mode", choices=["qualify", "refit-from-archive", "replay-package", "probe"], default="qualify")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--redeclare-runtime", action="store_true")
    args = parser.parse_args()
    if args.mode == "qualify":
        return main_qualification(args)
    run = {"refit-from-archive": mode_refit_from_archive, "replay-package": mode_replay_package,
           "probe": mode_probe}[args.mode]
    report: dict[str, Any] = {}
    try:
        run(args, report)
    finally:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
