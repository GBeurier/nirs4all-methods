#!/usr/bin/env python3
"""Live qualification of terminal Methods procedures with a bound reference role.

Each scope is an archived Methods qualification case (a Core ``.n4a``
container) whose ``dataset.json`` holds the procedure input ``fit.x`` with its
sample IDs and one auxiliary matrix, ``auxiliary.target_domain``: the
reference population a reference-role procedure fits on or compares against
(``X_target`` in the Methods Python binding). A DAG-ML pipeline with one
``chart`` step binds both raw views as two distinct Data inputs of the chart
(``x`` and ``x_reference``) and declares the archived method as a terminal
procedure with ``role_inputs: {"target_domain": "x_reference"}``.

The archive stores no sample IDs for the reference rows. The harness declares
them explicitly (``<case>-target_domain-<i>``, 1-based archived row order) and
attests the reference view with its own schema, plan and relation fingerprints;
the declared identity rule is part of the reference plan fingerprint.

For every scope the script:

- verifies the container member digests, and that the Methods runtime matches
  the one that produced the archive;
- runs a procedure-only initial full refit through the DAG-ML scheduler and the
  reference host, with the reference population bound explicitly, and checks
  that the package publishes no fitted state and records the reference
  identity and ordered rows apart from the training rows;
- compares the typed results bit for bit with a direct Methods call
  ``run(X, X_target=R)`` and with the archived SDK fields of the same name;
- archives a results-only bundle (record, fit-free package and recipe).

A fresh process then reloads each bundle and its stored inputs, re-runs the
recipe, requires DAG-ML (and the CLI, when given) to validate the archived
record against its package and the fresh record, and replays the fit-free
package in PREDICT on two cohorts against the same recorded reference: the
full query population and a strict subset. Each replay equals a direct Methods
call on the cohort rows (canonical order) with the same reference rows.
Per-row agreement across cohorts is recorded as an observation only; Methods
declares no row axis for per-row outputs.

Negative controls cover a missing, swapped, mismatched, re-viewed or pooled
reference, unadmitted or unroutable roles, an unbound required role, a host
that omits the role rows, a pooled or changed reference at PREDICT and a
re-fingerprinted forgery of the recorded reference rows.

Required environment: ``N4M_LIB_PATH``, the Methods Python binding and this
worktree's ``dag_ml`` on ``PYTHONPATH``.

Usage: qualify_reference_procedures_python.py --qualification-root DIR --evidence DIR
       [--expect-lib-sha256 HEX] [--expect-revision PREFIX] [--cli PATH]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import struct
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import dag_ml  # noqa: E402
from benchmarks.cross_binding.diagnostic_dag_source import dag_source  # noqa: E402

sys.path.insert(0, str(dag_source() / "examples" / "adapters"))
from methods_procedure_python_controller import admitted_procedure_roles  # noqa: E402
from benchmarks.cross_binding.qualify_raw_procedures_python import (  # noqa: E402
    CONTROLLER,
    FITTED_KEYS,
    NODE,
    NON_FINITE,
    Scope,
    canonical,
    compare_archived,
    flat,
    manifest,
)
from benchmarks.cross_binding.qualify_terminal_procedures_python import (  # noqa: E402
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

ROLE, PORT = "target_domain", "x_reference"
REFERENCE_KEY = f"{NODE}.{PORT}"
# (suite, method, case): archived cases whose only auxiliary input is a
# separate reference population (``target_domain``).
SCOPES = [
    ("extended", "diagnostics.local_density", "local_density-novelty"),
    ("extended", "diagnostics.pca_reference_qc", "pca_reference_qc-heldout"),
    ("extended", "diagnostics.pca_reference_qc", "pca_reference_qc-translated-and-scaled"),
    ("extended", "diagnostics.spectral_reference_qc", "spectral_reference_qc-supplied-13-bands"),
    ("extended", "diagnostics.spectral_reference_qc", "spectral_reference_qc-supplied-7-bands"),
]
REFERENCE_ID_RULE = "<case>-target_domain-<i>, i = 1-based archived row order of auxiliary.target_domain"


class ReferenceScope(Scope):
    """An archived case with a procedure input and a separate reference population."""

    def __init__(self, root: Path, suite: str, method: str, case: str) -> None:
        super().__init__(root, suite, method, case, auxiliary=True)
        check(self.auxiliary == [ROLE], f"{case} must declare exactly one `{ROLE}` auxiliary input")
        with zipfile.ZipFile(self.path) as archive:
            dataset = json.loads(archive.read("dataset.json"))
        reference = dataset["auxiliary"][ROLE]
        check(set(reference) == {"dtype", "shape", "values"} and reference["dtype"] == "float64",
              "the archived reference is a bare float64 matrix")
        self.reference = np.asarray([NON_FINITE.get(v, v) if not isinstance(v, (int, float)) else v
                                     for v in reference["values"]], dtype=float).reshape(reference["shape"])
        check(self.reference.shape[1] == self.x.shape[1], "reference and input widths differ")
        self.reference_ids = [f"{case}-{ROLE}-{i}" for i in range(1, self.reference.shape[0] + 1)]
        check(not set(self.reference_ids) & set(self.ids), "declared reference IDs collide with input IDs")
        self.reference_rows = dict(zip(self.reference_ids, self.reference))

    def reference_envelope(self, ids: list[str] | None = None) -> dict[str, Any]:
        """Reference envelope: its own view, declared identity rule and relations."""
        ids = self.reference_ids if ids is None else ids
        rows = relations(ids)
        return {
            "schema_version": 1,
            "schema_fingerprint": canonical({
                "artifact_schema": self.dataset_identity["schema"],
                "schema_version": self.dataset_identity["schema_version"],
                "field": f"auxiliary.{ROLE}", "dtype": "float64", "width": int(self.reference.shape[1])}),
            "plan_fingerprint": canonical({"container_id": self.container_id, "member": "dataset.json",
                                           "view": f"auxiliary.{ROLE}", "sample_id_rule": REFERENCE_ID_RULE}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(rows)),
            "coordinator_relations": rows,
            "data_content_fingerprint": self.dataset_identity["fingerprint"],
            "target_content_fingerprint": None,
        }

    def references(self, envelope: dict[str, Any] | None = None,
                   ids: list[str] | None = None) -> dict[str, Any]:
        return {REFERENCE_KEY: {"envelope": envelope or self.reference_envelope(),
                                "sample_ids": self.reference_ids if ids is None else ids}}

    def host(self, *, allow_fit: bool = True, extra: dict[str, np.ndarray] | None = None) -> MethodsProcedureHost:
        port_rows = {PORT: {**self.reference_rows, **(extra or {})}}
        return MethodsProcedureHost(CONTROLLER, self.rows, allow_fit=allow_fit, port_rows=port_rows)


def binding(input_name: str, request_id: str, envelope: dict[str, Any]) -> dict[str, Any]:
    return {
        "node_id": NODE, "input_name": input_name, "request_id": request_id,
        "schema_fingerprint": envelope["schema_fingerprint"],
        "plan_fingerprint": envelope["plan_fingerprint"],
        "relation_fingerprint": envelope["relation_fingerprint"],
        "output_representation": "tabular_numeric", "feature_set_id": input_name,
        "source_ids": [input_name], "require_relations": True,
    }


def build_dsl(envelope: dict[str, Any], reference: dict[str, Any] | None, method: str,
              params: dict[str, Any], roles: dict[str, str] | None = None) -> dict[str, Any]:
    from benchmarks.cross_binding.qualify_raw_procedures_python import AGGREGATION, LEAKAGE

    procedure = {"name": "diagnostic", "operator": f"n4m:{method}", "input_port": "x", "params": params}
    roles = {ROLE: PORT} if roles is None else roles
    if roles:
        procedure["role_inputs"] = roles
    bindings = [binding("x", "n4a.dataset.fit.x", envelope)]
    if reference is not None:
        bindings.append(binding(PORT, f"n4a.dataset.auxiliary.{ROLE}", reference))
    return {
        "id": "dsl:qualification.reference-procedure",
        "input": {"name": "x", "representation": "tabular_numeric"},
        "campaign_id": "campaign:qualification.reference-procedure",
        "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
        "data_bindings": bindings,
        "steps": [{
            "kind": "chart", "id": NODE, "operator": {"type": "MethodsDiagnosticChart"},
            "metadata": {"controller_id": CONTROLLER},
            "terminal_procedures": [procedure],
        }],
    }


def role_manifest(dsl: dict[str, Any], controller_version: str, admitted: list[str],
                  roles: dict[str, dict[str, str]] | None) -> list[dict[str, Any]]:
    manifests = manifest(dsl, controller_version, admitted)
    if roles:
        manifests[0]["terminal_procedure_roles"] = roles
    return manifests


def capture(host: Any, dsl: dict[str, Any], envelope: dict[str, Any], manifests: Any, ids: list[str],
            package_id: str, references: dict[str, Any] | None) -> dict[str, Any]:
    return json.loads(dag_ml.execute_phase_in_process(
        dsl, envelope, manifests, host, "REFIT", training_sample_ids=ids, package_id=package_id,
        artifact_callback=host.artifact_callback, procedure_references_json=references))


def predict(package_json: str, cohort: dict[str, Any], host: Any, run_id: str,
            references: dict[str, Any] | None) -> dict[str, Any]:
    package = json.loads(package_json)
    return dag_ml.replay_initial_full_refit_in_process(
        package_json, cohort, host, {}, [o["output_id"] for o in package["procedure_outputs"]],
        run_id, artifact_callback=host.artifact_callback, procedure_references=references)


def cohort_digest(ids: list[str], rows: dict[str, np.ndarray]) -> str:
    """Harness content digest of cohort rows: ordered IDs and big-endian float64 cells."""
    hasher = hashlib.sha256(b"QUALIFICATION-COHORT-V1\0")
    for sample in ids:
        raw = sample.encode()
        hasher.update(struct.pack(">Q", len(raw)) + raw)
        hasher.update(b"".join(struct.pack(">d", float(v)) for v in rows[sample]))
    return hasher.hexdigest()


def direct(method: str, params: dict[str, Any], x: np.ndarray, reference: np.ndarray) -> list[dict[str, Any]]:
    from n4m.roles import method_class

    return procedure_outputs(method_class(method)(**params).run(x, X_target=reference))


def per_row_observation(full: dict[str, Any], subset: dict[str, Any]) -> dict[str, Any]:
    """Observation only: per-sample agreement of row-length outputs across cohorts."""
    n_full, n_subset = len(full["sample_ids"]), len(subset["sample_ids"])
    position = {sample: i for i, sample in enumerate(full["sample_ids"])}
    report: dict[str, Any] = {}
    for left, right in zip(full["outputs"], subset["outputs"]):
        a, b = flat(left), flat(right)
        if left["kind"] == "scalar" or len(a) != n_full or len(b) != n_subset:
            report[left["name"]] = "not row-length"
            continue
        same = all(json.dumps(b[i]) == json.dumps(a[position[s]]) for i, s in enumerate(subset["sample_ids"]))
        report[left["name"]] = "equal per sample" if same else "cohort-dependent"
    return report


def replay_cohorts(scope: ReferenceScope, package_json: str, record: dict[str, Any],
                   reference_envelope: dict[str, Any]) -> dict[str, Any]:
    """PREDICT on the full query population and a strict subset, same reference."""
    references = {REFERENCE_KEY: reference_envelope}
    replays: dict[str, Any] = {}
    for name, ids in (("full", scope.ids), ("subset", scope.ids[::2])):
        cohort = envelope_with_cohort(scope.envelope(), ids, cohort_digest(sorted(ids), scope.rows))
        host = scope.host(allow_fit=False)
        replay = predict(package_json, cohort, host, f"run:qualification.reference.predict.{name}", references)
        (result,) = replay["replay_outcome"]["procedure_results"]
        check(host.fit_calls == 0 and host.artifact_calls == [], "fit-free replay hydrated state")
        check(sorted(result["sample_ids"]) == sorted(ids) and result["phase"] == "PREDICT",
              "replay covers exactly the cohort rows")
        check(result["role_inputs"] == {ROLE: PORT} and result["role_sample_ids"] == {ROLE: scope.reference_ids},
              "replay scored against the recorded reference rows in their recorded order")
        rows = np.vstack([scope.rows[sample] for sample in result["sample_ids"]])
        check(result["outputs"] == direct(scope.method, scope.params, rows, scope.reference),
              f"{scope.case}: PREDICT {name} replay differs from direct Methods")
        check(result_fingerprint(result) == result["result_fingerprint"], "replay digest")
        same_order = result["sample_ids"] == record["training_sample_ids"]
        if same_order:
            check(result["outputs"] == record["procedure_results"][0]["outputs"], "replay equals REFIT")
        replays[name] = {"result": result, "outcome_fingerprint": replay["replay_outcome"]["outcome_fingerprint"],
                         "cohort_rows": len(ids), "row_order_equals_refit": same_order}
    observation = per_row_observation(replays["full"]["result"], replays["subset"]["result"])
    return {name: {k: v for k, v in item.items() if k != "result"} | {
        "result_fingerprint": item["result"]["result_fingerprint"]} for name, item in replays.items()} | {
        "per_row_observation": observation}


# --- Fresh-process mode ---------------------------------------------------------

def mode_fresh(args: argparse.Namespace, out: dict[str, Any]) -> None:
    """Reload each results-only bundle and its stored inputs, re-run, replay."""
    roles = admitted_procedure_roles()
    for bundle_path in sorted(args.bundles.glob("*.zip")):
        with zipfile.ZipFile(bundle_path) as bundle:
            read = lambda name: bundle.read(name).decode()  # noqa: E731
            record_json, package_json = read("procedure_record.json"), read("package.json")
            dsl, manifests = json.loads(read("recipe/dsl.json")), json.loads(read("recipe/controller_manifests.json"))
            envelope = json.loads(read("recipe/training_envelope.json"))
            references = json.loads(read("recipe/procedure_references.json"))
            inputs = json.loads(read("recipe/inputs.json"))
        scope = ReferenceScope(Path(inputs["qualification_root"]), *inputs["scope"])
        check(scope.container_sha256 == inputs["container_sha256"] and envelope == scope.envelope()
              and references == scope.references(), "stored inputs differ from the archived input identity")
        record = json.loads(record_json)
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
        host = scope.host()
        check(manifests[0]["controller_version"] == host.controller_version
              and manifests[0]["terminal_procedure_roles"] == roles, "this process loaded another Methods runtime")
        fresh = capture(host, dsl, envelope, manifests, record["training_sample_ids"],
                        f"package:qualification.reference.{scope.case}", references)
        fresh_json = json.dumps(fresh["procedure_record"])
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json, fresh_json)
        fresh_path = args.out.parent / "fresh-records" / f"{bundle_path.stem}.json"
        fresh_path.parent.mkdir(parents=True, exist_ok=True)
        fresh_path.write_text(fresh_json)
        replays = replay_cohorts(scope, package_json, record, references[REFERENCE_KEY]["envelope"])
        out.setdefault("scopes", {})[scope.case] = {
            "reproduced_record_fingerprint": fresh["procedure_record"]["record_fingerprint"],
            "reproduced_equals_archived": fresh["procedure_record"] == record,
            "fresh_record": str(fresh_path), "replays": replays, "runtime": host.controller_version,
        }
    out["reproduced"] = True


# --- Main qualification -----------------------------------------------------------

def main_qualification(args: argparse.Namespace) -> int:
    probe = MethodsProcedureHost(CONTROLLER, {})
    runtime = probe.runtime
    if args.expect_lib_sha256:
        check(runtime["library_sha256"] == args.expect_lib_sha256, f"library {runtime} differs from the pin")
    if args.expect_revision:
        check(runtime["revision"].startswith(args.expect_revision), f"revision {runtime} differs from the pin")
    admitted, roles = admitted_procedures(), admitted_procedure_roles()
    bundles = args.evidence / "bundles"
    bundles.mkdir(parents=True, exist_ok=True)
    evidence: dict[str, Any] = {
        "methods_runtime": runtime, "admitted_procedures": admitted, "admitted_procedure_roles": roles,
        "reference_id_rule": REFERENCE_ID_RULE, "dag_ml": {"module": dag_ml.__file__},
        "scopes": {}, "refusals": {}, "checks": []}
    for suite, method, case in SCOPES:
        scope = ReferenceScope(args.qualification_root, suite, method, case)
        check(scope.runtime["methods_revision"] == runtime["revision"]
              and scope.runtime["methods_library_sha256"] == runtime["library_sha256"],
              f"{case} was archived with another Methods runtime")
        check(f"n4m:{method}" in roles and ROLE in roles[f"n4m:{method}"],
              f"{method} is not an admitted reference-role procedure")
        envelope, reference = scope.envelope(), scope.reference_envelope()
        dsl = build_dsl(envelope, reference, method, scope.params)
        manifests = role_manifest(dsl, runtime["controller_version"], admitted, roles)
        host = scope.host()
        outcome = capture(host, dsl, envelope, manifests, scope.ids, f"package:qualification.reference.{case}",
                          scope.references())
        package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
        package_json, record_json = json.dumps(package), json.dumps(record)
        check(host.fit_calls == 0 and len(host.tasks) == 1 and host.tasks[0]["node_plan"]["kind"] == "chart",
              "one chart task, no fit")
        views = host.tasks[0]["data_views"]
        check(views["data:x"]["sample_ids"] == scope.ids and views[f"data:{PORT}"]["sample_ids"] == scope.reference_ids,
              "the chart task receives the training rows and the reference rows on separate ports")
        check(package["outputs"] == [] and package["artifacts"] == [] and package["raw_artifact_payloads"] == {}
              and package["data_identities"] == [], "procedure-only package publishes no fitted state")
        identities = {i["requirement_key"]: i for i in package["input_data_identities"]}
        check(set(identities) == {f"{NODE}.x", REFERENCE_KEY}, "both raw inputs are recorded by requirement key")
        check(identities[REFERENCE_KEY]["plan_fingerprint"] == reference["plan_fingerprint"]
              and identities[f"{NODE}.x"]["plan_fingerprint"] == envelope["plan_fingerprint"],
              "each input identity is its own view")
        (recorded,) = package["procedure_references"]
        check(recorded["requirement_key"] == REFERENCE_KEY and recorded["sample_ids"] == scope.reference_ids
              and record["procedure_references"] == package["procedure_references"],
              "package and record carry the reference rows in their declared order")
        check(record["training_sample_ids"] == scope.ids and not set(record["training_sample_ids"])
              & set(recorded["sample_ids"]), "reference rows are never training rows")
        check(not (keys(package) & FITTED_KEYS) and not (keys(record) & FITTED_KEYS), "no fitted key")
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
        (result,) = record["procedure_results"]
        check(result["sample_ids"] == scope.ids and result["input_port"] == "x" and result["params"] == scope.params
              and result["role_inputs"] == {ROLE: PORT}
              and result["role_sample_ids"] == {ROLE: scope.reference_ids}, "result identity and provenance")
        check(result_fingerprint(result) == result["result_fingerprint"]
              and tcv1({k: v for k, v in record.items() if k != "record_fingerprint"}) == record["record_fingerprint"],
              "digests recomputed independently")
        check(result["outputs"] == direct(method, scope.params, scope.x, scope.reference),
              f"{case}: DAG result differs from a direct Methods call")
        archived = compare_archived(result["outputs"], scope.archived)
        check(archived["equal_by_name"] and all(item["equal_native_outputs"]
                                                for item in archived["sdk_projection_only"].values()),
              f"{case}: an archived field equals no native output")
        bundle_path = bundles / f"{case}.zip"
        inputs = {"qualification_root": str(args.qualification_root), "scope": [suite, method, case],
                  "container": str(scope.path), "container_sha256": scope.container_sha256,
                  "dataset_identity": scope.dataset_identity, "reference_id_rule": REFERENCE_ID_RULE}
        with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
            for name, text in [("procedure_record.json", record_json), ("package.json", package_json),
                               ("recipe/dsl.json", json.dumps(dsl)),
                               ("recipe/controller_manifests.json", json.dumps(manifests)),
                               ("recipe/training_envelope.json", json.dumps(envelope)),
                               ("recipe/procedure_references.json", json.dumps(scope.references())),
                               ("recipe/inputs.json", json.dumps(inputs))]:
                bundle.writestr(zipfile.ZipInfo(name, date_time=(2026, 12, 5, 0, 0, 0)), text,
                                compress_type=zipfile.ZIP_DEFLATED)
        evidence["scopes"][case] = {
            "method": method, "params": scope.params, "rows": len(scope.ids),
            "reference_rows": len(scope.reference_ids), "width": int(scope.x.shape[1]),
            "container": str(scope.path), "container_sha256": scope.container_sha256,
            "data_content_fingerprint": scope.dataset_identity["fingerprint"],
            "reference_plan_fingerprint": reference["plan_fingerprint"],
            "reference_relation_fingerprint": reference["relation_fingerprint"],
            "outputs": [(o["name"], o["kind"]) for o in result["outputs"]],
            "result_fingerprint": result["result_fingerprint"],
            "package_fingerprint": package["package_fingerprint"],
            "record_fingerprint": record["record_fingerprint"],
            "bundle_bytes": bundle_path.stat().st_size, "package_bytes": len(package_json),
            "archived_sdk_fields": archived,
        }
    evidence["checks"].append("each archived reference case runs as one chart step on two directly bound raw "
                              "inputs (x, x_reference): no model, fit, artifact, payload, prediction or target "
                              "proof; package and record carry the reference identity and ordered rows, disjoint "
                              "from the training rows")
    evidence["checks"].append("results equal direct Methods calls run(X, X_target=R) bit for bit and every "
                              "archived SDK field (by native name or by its native projection)")

    # Fresh process: reload bundles and stored inputs, re-run, validate, replay.
    report_path = args.evidence / "fresh.json"
    command = [sys.executable, __file__, "--mode", "fresh", "--bundles", str(bundles), "--out", str(report_path)]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=dict(os.environ))
    fresh = json.loads(report_path.read_text()) if report_path.exists() else {}
    fresh.update({"command": " ".join(command), "exit": completed.returncode})
    if completed.returncode:
        fresh["stderr_tail"] = completed.stderr[-2500:]
    check(completed.returncode == 0 and fresh.get("reproduced"), f"fresh replay failed: {fresh}")
    check(all(item["reproduced_equals_archived"] for item in fresh["scopes"].values()),
          "a fresh REFIT record differs from the archived record")
    evidence["fresh"] = fresh
    evidence["checks"].append("a fresh process re-ran each archived recipe from its stored inputs; the fresh "
                              "record is byte-identical and DAG-ML validated the archived record against its "
                              "package and the fresh record")
    evidence["checks"].append("the fit-free package replayed in PREDICT with no hydration on the full query "
                              "cohort and a strict subset, each against the recorded reference rows: bit-equal "
                              "to a direct Methods call on the cohort rows with the same reference")

    # CLI validation of every archived record against its package and fresh record.
    if args.cli:
        cli: dict[str, Any] = {}
        for case, item in fresh["scopes"].items():
            with zipfile.ZipFile(bundles / f"{case}.zip") as bundle:
                (args.evidence / "cli" / case).mkdir(parents=True, exist_ok=True)
                for member in ("procedure_record.json", "package.json"):
                    (args.evidence / "cli" / case / member).write_bytes(bundle.read(member))
            command = [str(args.cli), "validate-procedure-record",
                       str(args.evidence / "cli" / case / "procedure_record.json"),
                       "--package", str(args.evidence / "cli" / case / "package.json"),
                       "--reproduction", item["fresh_record"]]
            run = subprocess.run(command, capture_output=True, text=True, check=False)
            check(run.returncode == 0, f"CLI refused {case}: {run.stderr[-1500:]}")
            cli[case] = {"exit": run.returncode, "stdout": run.stdout.strip()[-400:]}
        evidence["cli"] = cli
        evidence["checks"].append("the CLI validated every archived record against its package and the fresh record")

    # Negative controls on the LOF novelty scope.
    suite, method, case = SCOPES[0]
    scope = ReferenceScope(args.qualification_root, suite, method, case)
    envelope, reference = scope.envelope(), scope.reference_envelope()
    dsl = build_dsl(envelope, reference, method, scope.params)
    manifests = role_manifest(dsl, runtime["controller_version"], admitted, roles)
    run = lambda d, m, refs, host=None: capture(  # noqa: E731
        host or scope.host(), d, envelope, m, scope.ids, "package:q.negative", refs)
    refusals = evidence["refusals"]
    refusals["missing_reference_input"] = refused(lambda: run(dsl, manifests, None), "cover exactly the role inputs")
    refusals["swapped_query_as_reference"] = refused(
        lambda: run(dsl, manifests, {REFERENCE_KEY: {"envelope": envelope, "sample_ids": scope.ids}}),
        "same schema, plan and relation fingerprints")
    refusals["swapped_bindings"] = refused(
        lambda: capture(scope.host(), dsl, reference, manifests, scope.reference_ids, "package:q.swap",
                        scope.references(envelope, scope.ids)), "fingerprint mismatch")
    refusals["role_bound_to_procedure_input"] = refused(
        lambda: dag_ml.compile_pipeline_dsl_artifact(build_dsl(envelope, reference, method, scope.params,
                                                                {ROLE: "x"})), "x")
    mismatched = list(scope.reference_ids)
    mismatched[-1] = f"{case}-{ROLE}-unknown"
    refusals["mismatched_reference_ids"] = refused(
        lambda: run(dsl, manifests, scope.references(ids=mismatched)), "exact unique ordering")
    other_view = dict(reference, plan_fingerprint=canonical({"view": "another"}))
    refusals["reference_from_another_view"] = refused(
        lambda: run(dsl, manifests, scope.references(other_view)), "fingerprint mismatch")
    pooled_ids = scope.reference_ids + [scope.ids[0]]
    pooled = scope.reference_envelope(pooled_ids)
    pooled_dsl = build_dsl(envelope, pooled, method, scope.params)
    refusals["held_out_row_pooled_into_reference"] = refused(
        lambda: run(pooled_dsl, role_manifest(pooled_dsl, runtime["controller_version"], admitted, roles),
                    scope.references(pooled, pooled_ids), scope.host(extra={scope.ids[0]: scope.rows[scope.ids[0]]})),
        "never pooled")
    refusals["controller_admits_no_roles"] = refused(
        lambda: run(dsl, role_manifest(dsl, runtime["controller_version"], admitted, None), scope.references()),
        "not admitted with input roles")
    unroutable = build_dsl(envelope, reference, method, scope.params, {"y": PORT})
    refusals["unroutable_role"] = refused(lambda: dag_ml.compile_pipeline_dsl_artifact(unroutable), "not routable")
    pca = ReferenceScope(args.qualification_root, *SCOPES[1])
    unbound = build_dsl(pca.envelope(), None, pca.method, pca.params, {})
    refusals["required_role_unbound"] = refused(
        lambda: capture(pca.host(), unbound, pca.envelope(),
                        role_manifest(unbound, runtime["controller_version"], admitted, roles), pca.ids,
                        "package:q.unbound", None), "is not admitted by controller")
    transfer = build_dsl(envelope, reference, "utilities.transfer_metrics", {})
    refusals["row_paired_procedure_not_admitted"] = refused(
        lambda: run(transfer, role_manifest(transfer, runtime["controller_version"], admitted, roles),
                    scope.references()), "is not admitted with input roles")

    class Omitting(MethodsProcedureHost):
        def __call__(self, task: dict[str, Any]) -> dict[str, Any]:
            result = super().__call__(task)
            for item in result.get("procedure_results", []):
                item.pop("role_sample_ids", None)
            return result
    refusals["host_omits_role_rows"] = refused(
        lambda: run(dsl, manifests, scope.references(),
                    Omitting(CONTROLLER, scope.rows, port_rows={PORT: scope.reference_rows})),
        "exactly its requested roles")

    with zipfile.ZipFile(bundles / f"{case}.zip") as bundle:
        record = json.loads(bundle.read("procedure_record.json"))
        package_json = bundle.read("package.json").decode()
    references = {REFERENCE_KEY: reference}
    pooled_cohort = envelope_with_cohort(envelope, [scope.ids[0], scope.reference_ids[0]], "0" * 64)
    refusals["predict_cohort_pooled_with_reference"] = refused(
        lambda: predict(package_json, pooled_cohort, scope.host(allow_fit=False), "run:q.pooled", references),
        "shares a sample or origin")
    cohort = envelope_with_cohort(envelope, scope.ids, cohort_digest(sorted(scope.ids), scope.rows))
    refusals["predict_reference_missing"] = refused(
        lambda: predict(package_json, cohort, scope.host(allow_fit=False), "run:q.missing", None),
        "re-bind exactly the recorded procedure references")
    changed = {REFERENCE_KEY: dict(reference, data_content_fingerprint="0" * 64)}
    refusals["predict_reference_changed"] = refused(
        lambda: predict(package_json, cohort, scope.host(allow_fit=False), "run:q.changed", changed),
        "differs from the recorded REFIT reference")
    forged = copy.deepcopy(record)
    forged["procedure_results"][0]["role_sample_ids"][ROLE].reverse()
    forged["procedure_references"][0]["sample_ids"].reverse()
    refusals["forged_reference_rows_refingerprinted"] = refused(
        lambda: dag_ml.validate_initial_full_refit_procedure_record_json(
            json.dumps(refingerprint(forged, results=True)), package_json), "differs from its package")
    evidence["checks"].append("refused: missing, swapped, mismatched, re-viewed or pooled reference; role bound "
                              "to the procedure input; unadmitted, unroutable or row-paired role procedure; "
                              "unbound required role; host omitting role rows; PREDICT cohort pooled with the "
                              "reference, missing or changed reference; re-fingerprinted forged reference rows")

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
    parser.add_argument("--cli", type=Path)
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
