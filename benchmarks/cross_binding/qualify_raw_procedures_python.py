#!/usr/bin/env python3
"""Live qualification of model-free terminal Methods procedures on raw input.

Each scope is an archived Methods qualification case (a Core ``.n4a``
container whose ``dataset.json`` holds only the declared input matrix
``fit.x`` and its sample IDs). A DAG-ML pipeline with one ``chart`` step, bound
to that raw named input, declares the archived method as a terminal procedure.
No model, transform or fit exists: the procedure observes the raw rows.

For every scope the script:

- verifies the container member digests and derives the input content
  identity from the archived dataset artifact identity (``sha256.raw.v1``);
- runs a procedure-only initial full refit through the DAG-ML scheduler and
  the reference host, and checks that the package holds no artifact, payload,
  prediction or target proof;
- compares the typed results bit for bit with a direct Methods call, and with
  the archived SDK result fields that carry the same name;
- archives a results-only bundle (record, fit-free package and recipe).

A fresh process then reloads each bundle and the stored inputs, re-runs the
recipe, requires DAG-ML to validate the archived record against its package and
against the fresh record, and replays the fit-free package in PREDICT on the
same rows.

The PREDICT replay is a stateless, self-referenced recomputation: the procedure
re-estimates its statistics on the cohort rows alone and does not score them
against the REFIT input. Its rows follow the cohort's canonical (sorted) order,
so it is compared bit for bit with a direct Methods call in that order, and with
the REFIT result only when both orders match. Methods declares no row axis for
per-row outputs, so no generic identity realignment is attempted.

Required environment: ``N4M_LIB_PATH``, the Methods Python binding and this
worktree's ``dag_ml`` on ``PYTHONPATH``.

Usage: qualify_raw_procedures_python.py --qualification-root DIR --evidence DIR
       [--expect-lib-sha256 HEX] [--expect-revision PREFIX]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import dag_ml  # noqa: E402
from benchmarks.cross_binding.qualify_terminal_procedures_python import (  # noqa: E402
    AGGREGATION,
    LEAKAGE,
    PROCEDURE_REPRESENTATION,
    MethodsProcedureHost,
    admitted_procedures,
    check,
    envelope_with_cohort,
    keys,
    procedure_outputs,
    refingerprint,
    refused,
    relations,
    result_fingerprint,
    sha256_file,
    tcv1,
)

CONTROLLER = "controller:methods.python.diagnostic-chart"
NODE = "chart:diagnostic"
# (suite, method, case): archived X-only cases without auxiliary roles.
SCOPES = [
    ("extended", "utilities.hotelling_t2", "hotelling_t2-26x7-rank-2"),
    ("extended", "utilities.q_residuals", "q_residuals-35x7-rank-2"),
    ("extended", "diagnostics.spectral_noise_proxy", "spectral_noise_proxy-10x60"),
    ("extended", "diagnostics.local_density", "local_density-training"),
    ("extended", "diagnostics.spectral_events_qc", "spectral_events_qc-6x145"),
    ("supplemental", "utilities.finite_column_quantiles", "finite_column_quantiles-finite-and-missing"),
]
FITTED_KEYS = {"states", "artifact", "raw_artifact_payload", "artifact_handles", "handle"}
NON_FINITE = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan, None: math.nan}


def canonical(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Scope:
    """One archived case: verified container, raw input and archived result."""

    def __init__(self, root: Path, suite: str, method: str, case: str, *, auxiliary: bool = False) -> None:
        self.method, self.case = method, case
        self.path = root / "runs" / "python-sdk" / suite / method / case / "python-binding.n4a"
        self.container_sha256 = sha256_file(self.path)
        with zipfile.ZipFile(self.path) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            members = {m["path"]: archive.read(m["path"]) for m in manifest["members"]}
        for member in manifest["members"]:
            check(hashlib.sha256(members[member["path"]]).hexdigest() == member["sha256"],
                  f"{self.path}: member {member['path']} digest mismatch")
        dataset_artifact = next(a for a in manifest["artifacts"] if a["id"] == "dataset")
        check(dataset_artifact["identity"]["fingerprint_profile"] == "sha256.raw.v1"
              and dataset_artifact["identity"]["fingerprint"] == hashlib.sha256(members["dataset.json"]).hexdigest(),
              "dataset artifact identity differs from its bytes")
        self.dataset_identity = dataset_artifact["identity"]
        self.container_id = manifest["container_id"]
        dataset = json.loads(members["dataset.json"])
        # An auxiliary role is only loaded to prove that v1 does not send it.
        check(set(dataset) <= {"fit", "auxiliary"} and (auxiliary or not dataset.get("auxiliary"))
              and set(dataset["fit"]) == {"sample_ids", "x"},
              f"{case} is not an X-only case")
        self.auxiliary = sorted(dataset.get("auxiliary") or {})
        x = dataset["fit"]["x"]
        check(x["dtype"] == "float64", "input matrix must be float64")
        self.x = np.asarray([NON_FINITE.get(v, v) if not isinstance(v, (int, float)) else v
                             for v in x["values"]], dtype=float).reshape(x["shape"])
        self.ids = list(dataset["fit"]["sample_ids"])
        check(len(self.ids) == self.x.shape[0] == len(set(self.ids)), "sample IDs must be unique rows")
        recipe = json.loads(members["recipe.json"])
        check(len(recipe["pipeline"]) == 1 and recipe["pipeline"][0]["entry"] == method, "recipe entry")
        self.params = recipe["pipeline"][0]["parameters"]
        self.archived = json.loads(members["result.json"])["outputs"][0]["fields"]
        self.runtime = json.loads(members["run.json"])["runtime"]
        self.rows = dict(zip(self.ids, self.x))

    def envelope(self) -> dict[str, Any]:
        """Training envelope: attested raw-input content, no target proof."""
        return raw_input_envelope(self.dataset_identity, self.container_id, self.ids, self.x.shape[1])


def raw_input_envelope(identity: dict, container_id: str, ids: list[str], width: int) -> dict:
    training = relations(ids)
    return {
        "schema_version": 1,
        "schema_fingerprint": canonical({
            "artifact_schema": identity["schema"], "schema_version": identity["schema_version"],
            "field": "fit.x", "dtype": "float64", "width": int(width)}),
        "plan_fingerprint": canonical({"container_id": container_id, "member": "dataset.json", "view": "fit.x"}),
        "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
        "coordinator_relations": training,
        "data_content_fingerprint": identity["fingerprint"],
        "target_content_fingerprint": None,
    }


def build_dsl(envelope: dict[str, Any], method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "dsl:qualification.raw-procedure",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:qualification.raw-procedure",
        "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
        "data_bindings": [{
            "node_id": NODE, "input_name": "x", "request_id": "n4a.dataset.fit.x",
            "schema_fingerprint": envelope["schema_fingerprint"],
            "plan_fingerprint": envelope["plan_fingerprint"],
            "relation_fingerprint": envelope["relation_fingerprint"],
            "output_representation": "tabular_numeric", "feature_set_id": "x",
            "source_ids": ["x"], "require_relations": True,
        }],
        "steps": [{
            "kind": "chart", "id": NODE, "operator": {"type": "MethodsDiagnosticChart"},
            "metadata": {"controller_id": CONTROLLER},
            "terminal_procedures": [{"name": "diagnostic", "operator": f"n4m:{method}",
                                     "input_port": "x", "params": params}],
        }],
    }


def manifest(dsl: dict[str, Any], controller_version: str, admitted: list[str]) -> list[dict[str, Any]]:
    node = dag_ml.compile_pipeline_dsl_artifact(dsl).graph.to_dict()["nodes"][0]
    outputs = [p for p in node["ports"]["outputs"] if p.get("representation") != PROCEDURE_REPRESENTATION]
    outputs.append({"name": "procedures", "kind": "metric", "representation": PROCEDURE_REPRESENTATION,
                    "cardinality": "many", "unit_level": None, "alignment_key": None,
                    "target_level": None, "description": ""})
    return [{
        "controller_id": CONTROLLER, "controller_version": controller_version, "operator_kind": "chart",
        "priority": 0, "supported_phases": ["REFIT", "PREDICT"],
        "input_ports": node["ports"]["inputs"], "output_ports": outputs, "data_requirements": None,
        "capabilities": ["deterministic"], "fit_scope": "stateless", "rng_policy": "ignores_seed",
        "artifact_policy": "host_only", "terminal_procedures": admitted,
    }]


def capture(host: Any, dsl: dict[str, Any], envelope: dict[str, Any], manifests: Any, ids: list[str],
            package_id: str) -> dict[str, Any]:
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, envelope, manifests, host, "REFIT", training_sample_ids=ids, package_id=package_id,
        artifact_callback=host.artifact_callback))


def predict(package_json: str, envelope: dict[str, Any], host: Any, run_id: str) -> dict[str, Any]:
    package = json.loads(package_json)
    return dag_ml.replay_initial_full_refit_in_process(
        package_json, envelope, host, {}, [o["output_id"] for o in package["procedure_outputs"]],
        run_id, artifact_callback=host.artifact_callback)


def flat(output: dict[str, Any]) -> list[Any]:
    if output["kind"] == "scalar":
        return [output["value"]]
    if output["kind"] == "double_matrix":
        return [cell for row in output["values"] for cell in row]
    return list(output["values"])


def same_number(left: Any, right: Any) -> bool:
    """Exact equality of a wire value and an archived value (bits for doubles)."""
    tokens = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}
    left = tokens.get(left, left) if isinstance(left, str) else left
    right = NON_FINITE.get(right, right) if not isinstance(right, (int, float)) else right
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    return float(left) == float(right) and math.copysign(1, left) == math.copysign(1, right)


def compare_archived(outputs: list[dict[str, Any]], archived: dict[str, Any]) -> dict[str, Any]:
    """Archived SDK fields with the native output name must be bit-equal."""
    by_name = {o["name"]: o for o in outputs}
    report: dict[str, Any] = {"equal_by_name": [], "sdk_projection_only": {}}
    for name, field in archived.items():
        values = field["values"]
        if name in by_name:
            native = flat(by_name[name])
            check(len(native) == len(values) and all(map(same_number, native, values)),
                  f"archived field `{name}` differs from the DAG result")
            report["equal_by_name"].append(name)
        else:
            equal = [o["name"] for o in outputs
                     if len(flat(o)) == len(values) and all(map(same_number, flat(o), values))]
            report["sdk_projection_only"][name] = {"equal_native_outputs": equal}
    return report


# --- Fresh-process mode ---------------------------------------------------------

def mode_fresh(args: argparse.Namespace, out: dict[str, Any]) -> None:
    """Reload each results-only bundle and its stored input, re-run, replay."""
    from n4m.roles import method_class

    admitted = admitted_procedures()
    for bundle_path in sorted(args.bundles.glob("*.zip")):
        with zipfile.ZipFile(bundle_path) as bundle:
            read = lambda name: bundle.read(name).decode()  # noqa: E731
            record_json, package_json = read("procedure_record.json"), read("package.json")
            dsl, manifests = json.loads(read("recipe/dsl.json")), json.loads(read("recipe/controller_manifests.json"))
            envelope, inputs = json.loads(read("recipe/training_envelope.json")), json.loads(read("recipe/inputs.json"))
        scope = Scope(Path(inputs["qualification_root"]), *inputs["scope"])
        check(scope.container_sha256 == inputs["container_sha256"]
              and scope.dataset_identity["fingerprint"] == envelope["data_content_fingerprint"],
              "stored input differs from the archived input identity")
        record = json.loads(record_json)
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
        host = MethodsProcedureHost(CONTROLLER, scope.rows)
        check(manifests[0]["controller_version"] == host.controller_version
              and set(manifests[0]["terminal_procedures"]) <= set(admitted),
              "this process loaded another Methods runtime")
        fresh = capture(host, dsl, envelope, manifests, record["training_sample_ids"],
                        f"package:qualification.raw.{scope.method}.fresh")
        fresh_json = json.dumps(fresh["procedure_record"])
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json, fresh_json)
        cohort = envelope_with_cohort(envelope, scope.ids, envelope["data_content_fingerprint"])
        replay_host = MethodsProcedureHost(CONTROLLER, scope.rows, allow_fit=False)
        replay = predict(package_json, cohort, replay_host, f"run:qualification.raw.{scope.method}.predict")
        (replayed,) = replay["replay_outcome"]["procedure_results"]
        check(replay_host.fit_calls == 0 and replay_host.artifact_calls == [], "fit-free replay hydrated state")
        # The cohort has its own canonical physical order; the procedure runs on
        # exactly those rows, aligned by identity.
        check(sorted(replayed["sample_ids"]) == sorted(scope.ids) and replayed["phase"] == "PREDICT",
              "replay covers exactly the stored rows")
        rows = np.vstack([scope.rows[sample] for sample in replayed["sample_ids"]])
        direct = procedure_outputs(method_class(scope.method)(**scope.params).run(rows))
        check(replayed["outputs"] == direct, f"{scope.case}: PREDICT replay differs from direct Methods")
        check(result_fingerprint(replayed) == replayed["result_fingerprint"], "replay digest")
        same_order = replayed["sample_ids"] == record["training_sample_ids"]
        if same_order:
            check(replayed["outputs"] == record["procedure_results"][0]["outputs"], "replay equals REFIT")
        out.setdefault("scopes", {})[scope.case] = {
            "reproduced_record_fingerprint": fresh["procedure_record"]["record_fingerprint"],
            "replay_outcome_fingerprint": replay["replay_outcome"]["outcome_fingerprint"],
            "replay_hydrations": replay_host.artifact_calls, "runtime": host.controller_version,
            "replay_row_order_equals_refit": same_order,
        }
    out["reproduced"] = True


# --- Main qualification -----------------------------------------------------------

def main_qualification(args: argparse.Namespace) -> int:
    from n4m.roles import method_class

    probe = MethodsProcedureHost(CONTROLLER, {})
    runtime = probe.runtime
    if args.expect_lib_sha256:
        check(runtime["library_sha256"] == args.expect_lib_sha256, f"library {runtime} differs from the pin")
    if args.expect_revision:
        check(runtime["revision"].startswith(args.expect_revision), f"revision {runtime} differs from the pin")
    admitted = admitted_procedures()
    bundles = args.evidence / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {"methods_runtime": runtime, "admitted_procedures": admitted,
                                "dag_ml": {"module": dag_ml.__file__}, "scopes": {}, "refusals": {}, "checks": []}
    for suite, method, case in SCOPES:
        scope = Scope(args.qualification_root, suite, method, case)
        check(scope.runtime["methods_revision"] == runtime["revision"]
              and scope.runtime["methods_library_sha256"] == runtime["library_sha256"],
              f"{case} was archived with another Methods runtime")
        check(f"n4m:{method}" in admitted, f"{method} is not an admitted X-only procedure")
        envelope = scope.envelope()
        dsl = build_dsl(envelope, method, scope.params)
        manifests = manifest(dsl, runtime["controller_version"], admitted)
        host = MethodsProcedureHost(CONTROLLER, scope.rows)
        outcome = capture(host, dsl, envelope, manifests, scope.ids, f"package:qualification.raw.{method}")
        package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
        package_json, record_json = json.dumps(package), json.dumps(record)
        check(host.fit_calls == 0 and len(host.tasks) == 1 and host.tasks[0]["node_plan"]["kind"] == "chart",
              "one chart task, no fit")
        check(package["outputs"] == [] and package["artifacts"] == [] and package["raw_artifact_payloads"] == {}
              and package["data_identities"] == [], "procedure-only package publishes no fitted state")
        (identity,) = package["input_data_identities"]
        check(identity["data_content_fingerprint"] == scope.dataset_identity["fingerprint"]
              and identity.get("target_content_fingerprint") is None, "input identity")
        check(not (keys(package) & FITTED_KEYS) and not (keys(record) & FITTED_KEYS), "no fitted key")
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
        (result,) = record["procedure_results"]
        check(result["sample_ids"] == scope.ids and result["input_port"] == "x"
              and result["params"] == scope.params, "result identity and provenance")
        check(result_fingerprint(result) == result["result_fingerprint"]
              and tcv1({k: v for k, v in record.items() if k != "record_fingerprint"}) == record["record_fingerprint"],
              "digests recomputed independently")
        direct = procedure_outputs(method_class(method)(**scope.params).run(scope.x))
        check(result["outputs"] == direct, f"{case}: DAG result differs from a direct Methods call")
        archived = compare_archived(result["outputs"], scope.archived)
        bundle_path = bundles / f"{method}.zip"
        inputs = {"qualification_root": str(args.qualification_root), "scope": [suite, method, case],
                  "container": str(scope.path), "container_sha256": scope.container_sha256,
                  "dataset_identity": scope.dataset_identity}
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, text in [("procedure_record.json", record_json), ("package.json", package_json),
                               ("recipe/dsl.json", json.dumps(dsl)),
                               ("recipe/controller_manifests.json", json.dumps(manifests)),
                               ("recipe/training_envelope.json", json.dumps(envelope)),
                               ("recipe/inputs.json", json.dumps(inputs))]:
                bundle.writestr(zipfile.ZipInfo(name, date_time=(2026, 12, 5, 0, 0, 0)), text,
                                compress_type=zipfile.ZIP_DEFLATED)
        evidence["scopes"][case] = {
            "method": method, "params": scope.params, "rows": len(scope.ids), "width": int(scope.x.shape[1]),
            "container": str(scope.path), "container_sha256": scope.container_sha256,
            "data_content_fingerprint": scope.dataset_identity["fingerprint"],
            "outputs": [(o["name"], o["kind"]) for o in result["outputs"]],
            "result_fingerprint": result["result_fingerprint"],
            "package_fingerprint": package["package_fingerprint"],
            "record_fingerprint": record["record_fingerprint"],
            "bundle_bytes": bundle_path.stat().st_size, "package_bytes": len(package_json),
            "archived_sdk_fields": archived,
        }
    evidence["checks"].append("each archived X-only case runs as one chart step on its raw named input: no "
                              "model, fit, artifact, payload, prediction or target proof")
    evidence["checks"].append("results equal direct Methods calls bit for bit and every archived SDK field "
                              "with the native output name")

    # Fresh process: reload bundles and stored inputs, re-run, validate, replay.
    report_path = args.evidence / "fresh.json"
    command = [sys.executable, __file__, "--mode", "fresh", "--bundles", str(bundles), "--out", str(report_path)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=dict(os.environ))
    fresh = json.loads(report_path.read_text()) if report_path.exists() else {}
    fresh.update({"command": " ".join(command), "exit": completed.returncode})
    if completed.returncode:
        fresh["stderr_tail"] = completed.stderr[-1500:]
    check(completed.returncode == 0 and fresh.get("reproduced"), f"fresh replay failed: {fresh}")
    evidence["fresh"] = fresh
    canonical_order = sorted(case for case, scope in fresh["scopes"].items()
                             if scope["replay_row_order_equals_refit"])
    evidence["checks"].append("a fresh process re-ran each archived recipe from its stored input and DAG-ML "
                              "validated the archived record against its package and the fresh record")
    evidence["checks"].append("the fit-free package replayed in PREDICT with no hydration as a self-referenced "
                              "recomputation on the cohort: bit-equal to a direct Methods call in the cohort's "
                              "canonical order for every case, and bit-equal to the REFIT result for the "
                              f"canonical-order cases only ({', '.join(canonical_order)})")

    # Refusals on the first scope.
    suite, method, case = SCOPES[0]
    scope = Scope(args.qualification_root, suite, method, case)
    envelope = scope.envelope()
    dsl = build_dsl(envelope, method, scope.params)
    manifests = manifest(dsl, runtime["controller_version"], admitted)

    class Stateful(MethodsProcedureHost):
        def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
            result = super().__call__(task)
            payload = b"chart-state"
            result["artifacts"] = [{"id": "artifact:chart:state", "kind": "chart_state",
                                    "controller_id": CONTROLLER, "backend": "raw",
                                    "content_fingerprint": hashlib.sha256(payload).hexdigest(),
                                    "size_bytes": len(payload)}]
            result["lineage"]["artifact_refs"] = result["artifacts"]
            result["artifact_handles"] = {"artifact:chart:state": self._handle("model")}
            self.exports["artifact:chart:state"] = payload
            return result
    evidence["refusals"]["chart_emits_fitted_state"] = refused(
        lambda: capture(Stateful(CONTROLLER, scope.rows), dsl, envelope, manifests, scope.ids, "package:q.state"),
        "publishes no fitted state")
    unattested = dict(envelope, data_content_fingerprint=None)
    evidence["refusals"]["raw_input_content_not_attested"] = refused(
        lambda: capture(MethodsProcedureHost(CONTROLLER, scope.rows), dsl, unattested, manifests, scope.ids,
                        "package:q.unattested"), "data content")
    target_dsl = build_dsl(envelope, "diagnostics.regression_metrics", {})
    evidence["refusals"]["target_requiring_procedure"] = refused(
        lambda: capture(MethodsProcedureHost(CONTROLLER, scope.rows), target_dsl, envelope,
                        manifest(target_dsl, runtime["controller_version"], admitted), scope.ids, "package:q.y"),
        "is not admitted by controller")
    role_dsl = copy.deepcopy(dsl)
    role_dsl["steps"][0]["terminal_procedures"][0]["target_domain"] = "auxiliary.target_domain"
    evidence["refusals"]["optional_role_declaration"] = refused(
        lambda: dag_ml.compile_pipeline_dsl_artifact(role_dsl), "unknown field")
    chained = copy.deepcopy(dsl)
    chained["steps"].insert(0, {"kind": "chart", "id": "chart:upstream", "operator": {"type": "AnyChart"},
                                "metadata": {"controller_id": CONTROLLER}})
    chained["data_bindings"][0]["node_id"] = "chart:upstream"
    evidence["refusals"]["chart_procedure_fed_by_upstream_node"] = refused(
        lambda: dag_ml.compile_pipeline_dsl_artifact(chained), "must be directly bound")
    novelty = Scope(args.qualification_root, "extended", "diagnostics.local_density", "local_density-novelty",
                    auxiliary=True)
    check(novelty.auxiliary == ["target_domain"], "novelty case declares a target domain")
    novelty_dsl = build_dsl(novelty.envelope(), novelty.method, novelty.params)
    evidence["refusals"]["optional_role_not_sent"] = refused(
        lambda: capture(MethodsProcedureHost(CONTROLLER, novelty.rows), novelty_dsl, novelty.envelope(),
                        manifest(novelty_dsl, runtime["controller_version"], admitted), novelty.ids,
                        "package:q.novelty"), "requires finite X_target")
    plain = copy.deepcopy(dsl)
    del plain["steps"][0]["terminal_procedures"]
    plain_manifest = manifest(plain, runtime["controller_version"], admitted)
    evidence["refusals"]["chart_without_procedure"] = refused(
        lambda: capture(MethodsProcedureHost(CONTROLLER, scope.rows), plain, envelope, plain_manifest, scope.ids,
                        "package:q.plain"), "requires attested feature and target content")
    with zipfile.ZipFile(bundles / f"{method}.zip") as bundle:
        record = json.loads(bundle.read("procedure_record.json"))
        package_json = bundle.read("package.json").decode()
    forged = copy.deepcopy(record)
    forged["procedure_results"][0]["outputs"][-1]["value"] = 0.0
    evidence["refusals"]["forged_result_fully_refingerprinted"] = refused(
        lambda: dag_ml.validate_initial_full_refit_procedure_record_json(
            json.dumps(refingerprint(forged, results=True)), package_json), "differs from its package")
    evidence["checks"].append("refused: chart fitted state, unattested raw content, target-requiring procedure, "
                              "optional role declaration, chart procedure fed by an upstream node, unsent "
                              "optional role, chart without procedure, re-fingerprinted forgery")

    (args.evidence / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True))
    files = sorted(p for p in args.evidence.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (args.evidence / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(args.evidence)}\n" for p in files))
    print(json.dumps({"checks": evidence["checks"], "scopes": sorted(evidence["scopes"]),
                      "refusals": sorted(evidence["refusals"]), "runtime": runtime["controller_version"]},
                     indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qualification-root", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--expect-lib-sha256")
    parser.add_argument("--expect-revision")
    parser.add_argument("--mode", choices=["qualify", "fresh"], default="qualify")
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
