#!/usr/bin/env python3
"""Live R and Octave qualification of model-free terminal Methods procedures.

The reference is the Python raw-input qualification
(``qualify_raw_procedures_python.py``): its results-only bundles hold, per
archived Methods ``.n4a`` case, the recipe, the training envelope, the package
and the procedure record. For every host (``octave``, ``r``) and every bundle,
this script:

- reloads the archived case (container member digests, dataset identity, the
  exact binary64 input rows and their sample IDs) and writes the rows as a
  SHA-256-bound row-major binary64 sidecar for the host process;
- runs the same recipe, with the host controller, through the DAG-ML initial
  full refit and the real host adapter (``examples/adapters/
  octave_methods_roles_adapter.m`` or ``r_methods_multimodal_adapter.R``,
  procedure-chart profile) over the published JSONL process frames;
- requires a fit-free package (no output, artifact, payload or training
  identity), the reference ``input_data_identities`` and, per procedure, the
  reference typed ``result_fingerprint`` and outputs: the same Methods library
  must give the same bits from Python, R and Octave;
- archives a host results-only bundle; a fresh process then reloads it, re-runs
  the recipe with a new host process and requires DAG-ML to validate the
  archived record against its package and against the fresh record;
- replays the fit-free package in PREDICT (a self-referenced recomputation on
  the cohort, in canonical order) and compares it with a direct Python Methods
  call on the same rows.

It also records host boundary refusals. The Methods runtime is the pinned
e1168a37 library: the Python binding, the Methods R package and the Octave MEX
must all map the same file. The R host types its results with the Methods R
binding's own ``n4m_run_typed()``; with ``--r-untyped-library DIR`` (a Methods
R package without it) the R host must refuse to start.

Required environment: ``N4M_LIB_PATH``, the Methods Python binding and
``dag_ml`` on ``PYTHONPATH``; ``DAG_ML_RSCRIPT`` and ``R_LIBS`` (Methods R
package with ``n4m_run_typed``), ``DAG_ML_OCTAVE`` and
``DAG_ML_OCTAVE_METHODS_PATH`` (Methods Octave binding).

Usage: qualify_procedure_hosts_r_octave.py --python-bundles DIR --evidence DIR
       --work DIR [--hosts octave,r] [--r-untyped-library DIR]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import dag_ml  # noqa: E402
from benchmarks.cross_binding.diagnostic_dag_source import dag_source  # noqa: E402
from benchmarks.cross_binding.qualify_raw_procedures_python import FITTED_KEYS, Scope  # noqa: E402
from benchmarks.cross_binding.qualify_terminal_procedures_python import (  # noqa: E402
    MethodsProcedureHost,
    check,
    envelope_with_cohort,
    keys,
    procedure_outputs,
    refused,
    result_fingerprint,
    sha256_file,
)

CONTROLLERS = {"octave": "controller:methods.octave.diagnostic-chart",
               "r": "controller:methods.r.diagnostic-chart"}


def runtime_version(host: str, runtime: dict[str, str]) -> str:
    """The identity each host can state for the loaded Methods library.

    R reads the git revision through the public C ABI; the Octave binding
    exposes none, so its identity is the version and the library file digest.
    """
    if host == "r":
        return runtime["controller_version"]
    return f"n4m-abi-{runtime['abi']}+methods-{runtime['version']}+lib-sha256.{runtime['library_sha256']}"


class HostWorker:
    """One persistent host process speaking the published JSONL frames."""

    def __init__(self, host: str, config: dict[str, Any], work: Path, timeout: float = 300,
                 r_libs: str | None = None, octave_entry: Path | None = None) -> None:
        self.host, self.timeout, self.calls, self.artifact_calls = host, timeout, [], []
        work.mkdir(parents=True, exist_ok=True)
        config_path = work / "config.json"
        config_path.write_text(json.dumps(config, allow_nan=False))
        env = dict(os.environ)
        if r_libs is not None:
            env["R_LIBS"] = r_libs
        if host == "r":
            env["DAGML_METHODS_MULTIMODAL_CONFIG"] = str(config_path)
            command = [os.environ["DAG_ML_RSCRIPT"], str(dag_source() / "examples/adapters" / "r_methods_multimodal_adapter.R")]
        else:
            env["DAGML_OCTAVE_ROLE_CONFIG"] = str(config_path)
            adapters = str(dag_source() / "examples/adapters").replace("'", "''")
            script = f"addpath('{adapters}'); octave_methods_roles_adapter();"
            if octave_entry is not None:
                check(octave_entry.is_file() and octave_entry.suffix == ".m" and octave_entry.stem.isidentifier(),
                      f"invalid Octave host entrypoint: {octave_entry}")
                directory = str(octave_entry.resolve().parent).replace("'", "''")
                script = f"addpath('{adapters}'); addpath('{directory}'); {octave_entry.stem}();"
            command = [os.environ["DAG_ML_OCTAVE"], "--no-gui", "--quiet", "--norc", "--eval",
                       script]
        self.stderr_path = work / "stderr.log"
        self._stderr = self.stderr_path.open("w")
        self.process = subprocess.Popen(command, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self._stderr, bufsize=1, env=env, cwd=work)
        self.lines: queue.Queue[str | None] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            reply = self.frame("init", controller_id=CONTROLLERS[host])
            check(reply.get("type") == "ack" and reply.get("status") == "initialized", f"{host} init: {reply}")
            self.runtime = reply["runtime"]
        except BaseException:
            self.close()
            raise

    def _read(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def frame(self, kind: str, **payload: Any) -> dict[str, Any]:
        check(self.process.poll() is None, f"{self.host} worker exited: {self.stderr_path.read_text()[-2000:]}")
        assert self.process.stdin is not None
        try:
            self.process.stdin.write(json.dumps({"type": kind, "schema_version": 1, **payload},
                                                allow_nan=False) + "\n")
            self.process.stdin.flush()
        except BrokenPipeError as error:
            # A refusal before the first frame ends the host process; report its own message.
            self.process.wait(timeout=30)
            raise RuntimeError(f"{self.host} worker exited: {self.stderr_path.read_text()[-2000:]}") from error
        try:
            line = self.lines.get(timeout=self.timeout)
        except queue.Empty as error:
            raise TimeoutError(f"{self.host} frame timed out: {self.stderr_path.read_text()[-2000:]}") from error
        check(line is not None, f"{self.host} worker EOF: {self.stderr_path.read_text()[-2000:]}")
        response = json.loads(line)
        check(response.get("schema_version") == 1, "invalid process response version")
        if response.get("type") == "error":
            raise RuntimeError(f"{self.host} adapter refused: {response['error']['message']}")
        return response

    def operator(self, task: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(copy.deepcopy(task))
        response = self.frame("task", task=task)
        check(response.get("type") == "result", f"unexpected {self.host} task response")
        return response["result"]

    def artifact(self, message: dict[str, Any]) -> Any:
        self.artifact_calls.append(message.get("operation"))
        raise RuntimeError("a procedure chart host has no artifact")

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                try:
                    self.frame("close")
                except Exception:  # noqa: BLE001 - closing an already failed worker.
                    pass
        finally:
            if self.process.stdin is not None and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=30)
            self._stderr.close()

    def __enter__(self) -> HostWorker:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def write_source(scope: Scope, directory: Path) -> dict[str, Any]:
    """The archived input rows as an exact row-major little-endian binary64 sidecar."""
    payload = np.ascontiguousarray(scope.x, dtype="<f8").tobytes()
    (directory / "source-x.f64").write_bytes(payload)
    return {"encoding": "binary64-le-row-major", "file": "source-x.f64",
            "shape": [len(scope.ids), int(scope.x.shape[1])], "sha256": hashlib.sha256(payload).hexdigest()}


def host_config(host: str, manifest: dict[str, Any], scope: Scope, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    sidecar = write_source(scope, work)
    config: dict[str, Any] = {"manifest": manifest, "trusted_manifest": manifest,
                              "audit_path": str(work / "lifecycle.jsonl")}
    if host == "r":
        config["source"] = {"source_id": "x", "sample_ids": scope.ids, **sidecar}
    else:
        config["source"] = {"source_id": "x", "sample_ids": scope.ids, "rows": sidecar}
    return config


def host_recipe(host: str, dsl: dict[str, Any], manifests: list[dict[str, Any]],
                version: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The reference recipe with the host controller; nothing else changes."""
    dsl = copy.deepcopy(dsl)
    dsl["steps"][0]["metadata"]["controller_id"] = CONTROLLERS[host]
    (manifest,) = copy.deepcopy(manifests)
    manifest.update(controller_id=CONTROLLERS[host], controller_version=version)
    return dsl, [manifest]


def capture(worker: HostWorker, dsl: dict[str, Any], envelope: dict[str, Any], manifests: Any,
            ids: list[str], package_id: str) -> dict[str, Any]:
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, envelope, manifests, worker.operator, "REFIT", training_sample_ids=ids, package_id=package_id,
        artifact_callback=worker.artifact))


def read_bundle(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as bundle:
        text = {name: bundle.read(name).decode() for name in bundle.namelist()}
    return {"record_json": text["procedure_record.json"], "package_json": text["package.json"],
            "dsl": json.loads(text["recipe/dsl.json"]),
            "manifests": json.loads(text["recipe/controller_manifests.json"]),
            "envelope": json.loads(text["recipe/training_envelope.json"]),
            "inputs": json.loads(text["recipe/inputs.json"])}


def write_bundle(path: Path, members: dict[str, str]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, text in members.items():
            bundle.writestr(zipfile.ZipInfo(name, date_time=(2026, 12, 5, 0, 0, 0)), text,
                            compress_type=zipfile.ZIP_DEFLATED)


# --- Fresh-process mode ---------------------------------------------------------

def mode_fresh(args: argparse.Namespace, out: dict[str, Any]) -> None:
    """Reload each host results-only bundle and its stored input; re-run with a new host process."""
    for bundle_path in sorted(args.bundles.glob("*.zip")):
        bundle = read_bundle(bundle_path)
        inputs = bundle["inputs"]
        scope = Scope(Path(inputs["qualification_root"]), *inputs["scope"])
        check(scope.container_sha256 == inputs["container_sha256"]
              and scope.dataset_identity["fingerprint"] == bundle["envelope"]["data_content_fingerprint"],
              "stored input differs from the archived input identity")
        dag_ml.validate_initial_full_refit_procedure_record_json(bundle["record_json"], bundle["package_json"])
        record = json.loads(bundle["record_json"])
        manifest = bundle["manifests"][0]
        work = args.work / f"fresh-{args.host}-{scope.method}"
        shutil.rmtree(work, ignore_errors=True)
        with HostWorker(args.host, host_config(args.host, manifest, scope, work),
                        work) as worker:
            check(worker.runtime["controller_version"] == manifest["controller_version"],
                  "this process loaded another Methods runtime")
            fresh = capture(worker, bundle["dsl"], bundle["envelope"], bundle["manifests"],
                            record["training_sample_ids"], f"package:qualification.{args.host}.{scope.method}.fresh")
            check(worker.artifact_calls == [], "a cold re-fit touched an artifact")
        dag_ml.validate_initial_full_refit_procedure_record_json(
            bundle["record_json"], bundle["package_json"], json.dumps(fresh["procedure_record"]))
        out.setdefault("scopes", {})[scope.case] = {
            "reproduced_record_fingerprint": fresh["procedure_record"]["record_fingerprint"],
            "reproduced_result_fingerprints": [r["result_fingerprint"]
                                               for r in fresh["procedure_record"]["procedure_results"]],
        }
    out["reproduced"] = True


# --- Main qualification -----------------------------------------------------------

def qualify_host(args: argparse.Namespace, host: str, python_runtime: dict[str, str]) -> dict[str, Any]:
    from n4m.roles import method_class

    version = runtime_version(host, python_runtime)
    bundles = args.evidence / host / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"controller_id": CONTROLLERS[host], "controller_version": version,
                              "scopes": {}, "refusals": {}}
    references = sorted(args.python_bundles.glob("*.zip"))
    check(len(references) == 6, "six Python reference bundles expected")
    first: dict[str, Any] = {}
    for reference_path in references:
        reference = read_bundle(reference_path)
        dag_ml.validate_initial_full_refit_procedure_record_json(reference["record_json"], reference["package_json"])
        python_record, python_package = json.loads(reference["record_json"]), json.loads(reference["package_json"])
        inputs = reference["inputs"]
        scope = Scope(Path(inputs["qualification_root"]), *inputs["scope"])
        check(scope.container_sha256 == inputs["container_sha256"]
              and scope.dataset_identity == inputs["dataset_identity"]
              and scope.dataset_identity["fingerprint"] == reference["envelope"]["data_content_fingerprint"],
              f"{scope.case}: archived input differs from the reference bundle")
        dsl, manifests = host_recipe(host, reference["dsl"], reference["manifests"], version)
        work = args.work / f"{host}-{scope.method}"
        shutil.rmtree(work, ignore_errors=True)
        config = host_config(host, manifests[0], scope, work)
        with HostWorker(host, config, work) as worker:
            runtime = worker.runtime
            check(runtime["controller_version"] == version
                  and runtime["library_sha256"] == python_runtime["library_sha256"]
                  and Path(runtime["library"]).resolve() == Path(python_runtime["library_path"]).resolve(),
                  f"{host} loaded another Methods library: {runtime}")
            check(host != "r" or ("methods_r_binding_sha256" in runtime and "procedure_library" not in runtime),
                  f"the R host must type results with the Methods R package only: {runtime}")
            outcome = capture(worker, dsl, reference["envelope"], manifests, scope.ids,
                              f"package:qualification.{host}.{scope.method}")
            tasks, artifact_calls = worker.calls, worker.artifact_calls
            package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
            package_json, record_json = json.dumps(package), json.dumps(record)
            check(len(tasks) == 1 and tasks[0]["phase"] == "REFIT" and tasks[0]["node_plan"]["kind"] == "chart"
                  and artifact_calls == [], "one chart task, no artifact call")
            check(package["outputs"] == [] and package["artifacts"] == [] and package["raw_artifact_payloads"] == {}
                  and package["data_identities"] == [], "procedure-only package publishes no fitted state")
            check(not (keys(package) & FITTED_KEYS) and not (keys(record) & FITTED_KEYS), "no fitted key")
            check(package["input_data_identities"] == python_package["input_data_identities"]
                  and record["input_data_identities"] == python_record["input_data_identities"],
                  f"{scope.case}: input data identities differ from the Python reference")
            dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
            (result,) = record["procedure_results"]
            (python_result,) = python_record["procedure_results"]
            check(result["sample_ids"] == scope.ids == python_result["sample_ids"]
                  and result["params"] == python_result["params"] and result["input_port"] == "x",
                  "result identity and provenance")
            check(result_fingerprint(result) == result["result_fingerprint"], "host result digest recomputed")
            same_fingerprint = result["result_fingerprint"] == python_result["result_fingerprint"]
            first_difference = None
            if not same_fingerprint:
                first_difference = next(
                    ({"name": mine.get("name"), "host": mine, "python": theirs}
                     for mine, theirs in zip(result["outputs"], python_result["outputs"]) if mine != theirs),
                    {"host_count": len(result["outputs"]), "python_count": len(python_result["outputs"])})
            check(same_fingerprint and result["outputs"] == python_result["outputs"],
                  f"{host} {scope.case}: typed result differs from the Python reference: "
                  f"{json.dumps(first_difference)[:1500]}")

            # Self-referenced PREDICT replay of the fit-free package, canonical cohort order.
            cohort = envelope_with_cohort(reference["envelope"], scope.ids, reference["envelope"]["data_content_fingerprint"])
            before = len(worker.calls)
            replay = dag_ml.replay_initial_full_refit_in_process(
                package_json, cohort, worker.operator, {}, [o["output_id"] for o in package["procedure_outputs"]],
                f"run:qualification.{host}.{scope.method}.predict", artifact_callback=worker.artifact)
            check(worker.artifact_calls == [] and [t["phase"] for t in worker.calls[before:]] == ["PREDICT"],
                  "fit-free PREDICT replay hydrated state")
        (replayed,) = replay["replay_outcome"]["procedure_results"]
        rows = np.vstack([scope.rows[sample] for sample in replayed["sample_ids"]])
        direct = procedure_outputs(method_class(scope.method)(**scope.params).run(rows))
        check(sorted(replayed["sample_ids"]) == sorted(scope.ids) and replayed["phase"] == "PREDICT"
              and replayed["outputs"] == direct,
              f"{host} {scope.case}: PREDICT replay differs from a direct Python Methods call in cohort order")
        same_order = replayed["sample_ids"] == scope.ids
        check(not same_order or replayed["outputs"] == result["outputs"], "canonical-order replay equals REFIT")
        bundle_path = bundles / f"{scope.method}.zip"
        write_bundle(bundle_path, {
            "procedure_record.json": record_json, "package.json": package_json,
            "recipe/dsl.json": json.dumps(dsl), "recipe/controller_manifests.json": json.dumps(manifests),
            "recipe/training_envelope.json": json.dumps(reference["envelope"]),
            "recipe/inputs.json": json.dumps({**inputs, "python_reference_bundle": str(reference_path),
                                              "python_reference_bundle_sha256": sha256_file(reference_path),
                                              "host_source_sidecar_sha256": config["source"].get(
                                                  "sha256", config["source"].get("rows", {}).get("sha256"))}),
        })
        report["scopes"][scope.case] = {
            "method": scope.method, "params": scope.params, "rows": len(scope.ids), "width": int(scope.x.shape[1]),
            "container_sha256": scope.container_sha256,
            "data_content_fingerprint": scope.dataset_identity["fingerprint"],
            "input_data_identity_fingerprints": [i["identity_fingerprint"] for i in record["input_data_identities"]],
            "result_fingerprint": result["result_fingerprint"],
            "python_result_fingerprint": python_result["result_fingerprint"],
            "outputs": [(o["name"], o["kind"]) for o in result["outputs"]],
            "package_fingerprint": package["package_fingerprint"], "record_fingerprint": record["record_fingerprint"],
            "predict_result_fingerprint": replayed["result_fingerprint"],
            "predict_row_order_equals_refit": same_order,
            "audit": [json.loads(line) | {"sample_ids": len(json.loads(line).get("sample_ids", []))}
                      for line in (work / "lifecycle.jsonl").read_text().splitlines()],
        }
        report.setdefault("runtime", runtime)
        if not first:
            first = {"scope": scope, "dsl": dsl, "manifests": manifests, "task": tasks[0],
                     "root": Path(inputs["qualification_root"])}

    # Cold results-only re-execution in a fresh Python process with new host processes.
    out_path = args.evidence / host / "fresh.json"
    command = [sys.executable, __file__, "--mode", "fresh", "--host", host, "--bundles", str(bundles),
               "--work", str(args.work), "--out", str(out_path)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=dict(os.environ))
    fresh = json.loads(out_path.read_text()) if out_path.exists() else {}
    fresh.update({"command": " ".join(command), "exit": completed.returncode})
    if completed.returncode:
        fresh["stderr_tail"] = completed.stderr[-2000:]
    check(completed.returncode == 0 and fresh.get("reproduced"), f"{host} cold re-execution failed: {fresh}")
    for case, scope_report in fresh["scopes"].items():
        check(scope_report["reproduced_result_fingerprints"] == [report["scopes"][case]["result_fingerprint"]],
              f"{host} {case}: cold re-execution changed the result")
    report["fresh"] = fresh

    # Host boundary refusals on the first scope.
    scope, dsl, manifests, task, root = (first[k] for k in ("scope", "dsl", "manifests", "task", "root"))
    work = args.work / f"{host}-refusals"
    shutil.rmtree(work, ignore_errors=True)
    other = copy.deepcopy(manifests[0])
    other["controller_version"] = version.replace(python_runtime["library_sha256"], "0" * 64)
    report["refusals"]["signed_runtime_differs_from_loaded_library"] = refused(
        lambda: HostWorker(host, host_config(host, other, scope, work / "runtime"),
                           work / "runtime").close(), "Loaded Methods runtime differs")
    tampered = host_config(host, manifests[0], scope, work / "tampered")
    (work / "tampered" / "source-x.f64").write_bytes(b"\0" * 8 * len(scope.ids) * int(scope.x.shape[1]))
    report["refusals"]["raw_source_sidecar_tampered"] = refused(
        lambda: HostWorker(host, tampered, work / "tampered").close(), "SHA-256")
    if host == "r" and args.r_untyped_library:
        untyped = host_config(host, manifests[0], scope, work / "untyped")
        report["refusals"]["methods_r_package_without_typed_results"] = refused(
            lambda: HostWorker(host, untyped, work / "untyped", r_libs=str(args.r_untyped_library)).close(),
            "without typed procedure results")
    with HostWorker(host, host_config(host, manifests[0], scope, work / "frames"),
                    work / "frames") as worker:
        unknown = copy.deepcopy(task)
        unknown["data_views"]["data:x"]["sample_ids"] = scope.ids[:-1] + ["sample:not-in-source"]
        report["refusals"]["unknown_sample_id"] = refused(lambda: worker.operator(unknown), "Unknown raw sample ID")
        port = copy.deepcopy(task)
        port["terminal_procedures"][0]["input_port"] = "x_out"
        report["refusals"]["procedure_input_not_raw_x"] = refused(
            lambda: worker.operator(port), "Undeclared procedure, port or input")
        foreign = copy.deepcopy(task)
        foreign["terminal_procedures"][0]["operator"] = "n4m:diagnostics.regression_metrics"
        report["refusals"]["procedure_not_admitted_by_manifest"] = refused(
            lambda: worker.operator(foreign), "Undeclared procedure, port or input")
        fit = copy.deepcopy(task)
        fit["phase"] = "FIT_CV"
        report["refusals"]["fit_phase"] = refused(lambda: worker.operator(fit), "REFIT and PREDICT only")
        hydrated = copy.deepcopy(task)
        hydrated["artifact_inputs"] = {"artifact:any": {"node_id": task["node_plan"]["node_id"]}}
        report["refusals"]["artifact_input"] = refused(lambda: worker.operator(hydrated), "raw input only")
        stale = copy.deepcopy(task)
        stale["node_plan"]["controller_version"] = other["controller_version"]
        report["refusals"]["task_signed_for_another_runtime"] = refused(
            lambda: worker.operator(stale), "Loaded Methods runtime differs")
    # An optional auxiliary role is never sent: LOF novelty needs X_target, which v1 refuses to carry.
    novelty = Scope(root, "extended", "diagnostics.local_density", "local_density-novelty",
                    auxiliary=True)
    novelty_dsl = copy.deepcopy(dsl)
    novelty_dsl["steps"][0]["terminal_procedures"][0].update(operator="n4m:diagnostics.local_density",
                                                             params=novelty.params)
    novelty_envelope = novelty.envelope()
    for binding in novelty_dsl["data_bindings"]:
        binding.update(schema_fingerprint=novelty_envelope["schema_fingerprint"],
                       plan_fingerprint=novelty_envelope["plan_fingerprint"],
                       relation_fingerprint=novelty_envelope["relation_fingerprint"])
    with HostWorker(host, host_config(host, manifests[0], novelty, work / "novelty"),
                    work / "novelty") as worker:
        report["refusals"]["optional_role_not_sent"] = refused(
            lambda: capture(worker, novelty_dsl, novelty_envelope, manifests, novelty.ids, "package:q.novelty"),
            "X_target")
    return report


def main_qualification(args: argparse.Namespace) -> int:
    probe = MethodsProcedureHost("controller:probe", {})
    python_runtime = probe.runtime
    if args.expect_lib_sha256:
        check(python_runtime["library_sha256"] == args.expect_lib_sha256, f"library {python_runtime} differs")
    if args.expect_revision:
        check(python_runtime["revision"].startswith(args.expect_revision), f"revision {python_runtime} differs")
    evidence: dict[str, Any] = {"methods_runtime": python_runtime, "dag_ml": {"module": dag_ml.__file__},
                                "python_bundles": str(args.python_bundles), "hosts": {}, "checks": []}
    for host in args.hosts.split(","):
        evidence["hosts"][host] = qualify_host(args, host, python_runtime)
    evidence["checks"] = [
        "each archived X-only case runs as one chart step on its raw named input in the R and Octave host "
        "processes: no fit, artifact, payload, prediction or target proof",
        "every host package and record bind the Python reference input_data_identities, and every typed "
        "procedure result has the Python reference result_fingerprint and outputs (same Methods library)",
        "a fresh process re-ran each host results-only bundle with a new host process and DAG-ML validated the "
        "archived record against its package and the fresh record",
        "the fit-free package replayed in PREDICT with no hydration as a self-referenced recomputation, "
        "bit-equal to a direct Python Methods call in the cohort's canonical order",
        "host refusals: signed runtime of another library, tampered raw source, unknown sample ID, non-raw "
        "input port, procedure outside the manifest, fit phase, artifact input, task signed for another "
        "runtime, unsent optional role, and (with --r-untyped-library) a Methods R package without "
        "n4m_run_typed",
        "the R host types every result with the Methods R package's n4m_run_typed: no host C transport",
    ]
    (args.evidence / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True))
    files = sorted(p for p in args.evidence.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (args.evidence / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(args.evidence)}\n" for p in files))
    print(json.dumps({host: {"scopes": {case: s["result_fingerprint"] for case, s in report["scopes"].items()},
                             "refusals": sorted(report["refusals"])}
                      for host, report in evidence["hosts"].items()}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python-bundles", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--r-untyped-library", type=Path,
                        help="R library holding a Methods R package without n4m_run_typed (refusal control)")
    parser.add_argument("--hosts", default="octave,r")
    parser.add_argument("--expect-lib-sha256")
    parser.add_argument("--expect-revision")
    parser.add_argument("--mode", choices=["qualify", "fresh"], default="qualify")
    parser.add_argument("--host", choices=sorted(CONTROLLERS))
    parser.add_argument("--bundles", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "qualify":
        return main_qualification(args)
    report: dict[str, Any] = {}
    try:
        mode_fresh(args, report)
    finally:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
