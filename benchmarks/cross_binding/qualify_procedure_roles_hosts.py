#!/usr/bin/env python3
"""Live qualification of chart procedures with named Methods input roles.

Scopes are archived Methods qualification cases (Core ``.n4a`` containers
under a preview tree ``<preview>/<method>/<case>/python-binding.n4a``) whose
``dataset.json`` holds the procedure input ``fit.x`` with its sample IDs and
one or two auxiliary inputs:

- ``auxiliary.target``: the supervised target of the ``fit.x`` rows, row for
  row (archived order). For ``diagnostics.regression_metrics`` the archive
  holds the reference values in ``fit.x`` and the predictions in
  ``auxiliary.target``; Methods reads predictions as X and the reference as
  y, so that procedure's input is the archived ``auxiliary.target`` and its
  target role the archived ``fit.x``. The chart binds the target with the role
  ``role_inputs: {"y": "x"}``; the training envelope attests its content
  (``target_content_fingerprint``, a declared digest of the exact binary64
  target values);
- ``auxiliary.baselines``: the baseline loss of each row for
  ``model_selection.normalize_loss``, bound to the same ``y`` role with its
  own field path in the target proof;
- ``auxiliary.axis``: the feature coordinates in the archived column order,
  bound as ``role_inputs: {"axis": "x"}`` with the dataset's content identity;
- ``auxiliary.target_domain``: a separate reference population, bound as a
  second raw Data input ``x_reference`` with ``{"target_domain":
  "x_reference"}`` and declared row IDs ``<case>-target_domain-<i>``.

The scopes are selected from an inventory (``rows[].class`` in
``named_role_required`` / ``reference_role_required``). A scope runs when its
auxiliary inputs have declared roles and the host admits them. The report
records the reason for each refusal.

For every runnable scope and host (``python``: the reference in-process host;
``octave`` and ``r``: the live procedure profiles over the published JSONL frames)
the script runs a procedure-only initial full refit through the DAG-ML PyO3
scheduler with the actual Methods C ABI loaded by each host, and requires:

- a fit-free package (no output, artifact, payload or training identity) whose
  input identities carry the target proof, and the role rows in the result
  (``role_sample_ids``: the procedure rows for ``y``, the declared reference
  rows for ``target_domain``);
- outputs bit-equal to a direct Methods call ``run(X, y=Y, X_target=R)`` and,
  for Octave, the Python host's ``result_fingerprint`` (same library);
- two contrasted PREDICT replays of the fit-free package: the full cohort and,
  when it has at least four rows, a strict subset. A target-bound procedure is
  replayed on an ``external_test`` cohort with its own attested targets; each
  replay equals a direct Methods call on the cohort rows, their targets and
  the recorded reference;
- a results-only bundle (record, fit-free package, recipe and inputs), which a
  fresh process reloads, re-runs with a new host process and validates as an
  exact reproduction.

The archived ABI 2.26 SDK result fields are compared as expected measurements
only (bit-equal or maximum deviation, reported per field); they never count as
an execution of the loaded runtime. Host and DAG-ML refusals are recorded on a
target scope and a target+reference scope.

Required environment: ``N4M_LIB_PATH``, the Methods Python binding and this
worktree's ``dag_ml`` on ``PYTHONPATH``; for Octave ``DAG_ML_OCTAVE`` and
``DAG_ML_OCTAVE_METHODS_PATH`` (Methods Octave binding with MEX built against
the same library).

Usage: qualify_procedure_roles_hosts.py --preview DIR --inventory JSON
       --evidence DIR --work DIR [--hosts python,octave] [--expect-lib-sha256 HEX]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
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
from methods_procedure_python_controller import PAIRED_DOMAIN, admitted_procedure_roles  # noqa: E402
from benchmarks.cross_binding.qualify_procedure_hosts_r_octave import (  # noqa: E402
    CONTROLLERS,
    HostWorker,
    runtime_version,
    write_bundle,
)
from benchmarks.cross_binding.qualify_raw_procedures_python import (  # noqa: E402
    AGGREGATION,
    CONTROLLER,
    FITTED_KEYS,
    LEAKAGE,
    NODE,
    NON_FINITE,
    canonical,
    flat,
    manifest,
    same_number,
)
from benchmarks.cross_binding.qualify_terminal_procedures_python import (  # noqa: E402
    MethodsProcedureHost,
    admitted_procedures,
    check,
    keys,
    procedure_outputs,
    refused,
    relations,
    result_fingerprint,
    sha256_file,
)

PORT = "x_reference"
REFERENCE_KEY = f"{NODE}.{PORT}"
REFERENCE_ID_RULE = "<case>-target_domain-<i>, i = 1-based archived row order of auxiliary.target_domain"
PAIRED_DOMAIN_ID_RULE = "auxiliary.target_domain row i and fit.x row i are the same archived sample ID"
TARGET_RULE = "{target} row i is the y input of {x} row i (archived order)"
# Both regression-score procedures read predictions as X and reference values as y.
# Their archived cases store the reference values in fit.x and the predictions in
# auxiliary.target, so the procedure takes auxiliary.target as X and fit.x as y.
PREDICTIONS_IN_TARGET = {"diagnostics.regression_metrics", "diagnostics.regression_scores"}
NORMALIZE_LOSS = "model_selection.normalize_loss"
NORMALIZE_LOSS_DOMAIN_ERROR = "normalize loss requires nonnegative losses and positive baselines with finite ratios"
SUBSET_MIN_ROWS = 4


def target_key(method: str) -> str:
    """Source field bound to the row-aligned target operand."""
    return "baselines" if method == NORMALIZE_LOSS else "target"


def matrix(field: dict[str, Any]) -> np.ndarray:
    check(set(field) == {"dtype", "shape", "values"} and field["dtype"] == "float64", "bare float64 field")
    values = [NON_FINITE.get(v, v) if not isinstance(v, (int, float)) else v for v in field["values"]]
    return np.asarray(values, dtype=float).reshape(field["shape"])


def binary64(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f8").tobytes()


class RoleScope:
    """One archived case: verified container, raw input, target and/or reference."""

    def __init__(self, preview: Path, archive: str) -> None:
        self.archive = archive
        self.path = preview / archive
        self.method, self.case = archive.split("/")[:2]
        self.container_sha256 = sha256_file(self.path)
        with zipfile.ZipFile(self.path) as container:
            manifest_json = json.loads(container.read("manifest.json"))
            members = {m["path"]: container.read(m["path"]) for m in manifest_json["members"]}
        for member in manifest_json["members"]:
            check(hashlib.sha256(members[member["path"]]).hexdigest() == member["sha256"],
                  f"{self.path}: member {member['path']} digest mismatch")
        dataset_artifact = next(a for a in manifest_json["artifacts"] if a["id"] == "dataset")
        check(dataset_artifact["identity"]["fingerprint_profile"] == "sha256.raw.v1"
              and dataset_artifact["identity"]["fingerprint"] == hashlib.sha256(members["dataset.json"]).hexdigest(),
              "dataset artifact identity differs from its bytes")
        self.dataset_identity = dataset_artifact["identity"]
        self.container_id = manifest_json["container_id"]
        self.archived_runtime = json.loads(members["run.json"])["runtime"]
        self._load_operands(
            json.loads(members["dataset.json"]),
            json.loads(members["recipe.json"]),
            json.loads(members["result.json"])["outputs"][0]["fields"],
        )

    def _load_operands(self, dataset, recipe, fields):
        check(set(dataset) <= {"fit", "auxiliary"} and set(dataset["fit"]) == {"sample_ids", "x"},
              f"{self.case}: unexpected dataset fields")
        self.auxiliary = sorted(dataset.get("auxiliary") or {})
        self.x = matrix(dataset["fit"]["x"])
        target = target_key(self.method)
        self.x_field, self.target_field = "fit.x", f"auxiliary.{target}"
        auxiliary = dict(dataset.get("auxiliary") or {})
        if self.method == NORMALIZE_LOSS:
            check(self.x.ndim == 1, "one archived loss per sample")
            self.x = self.x.reshape(-1, 1)
        self.axis = None
        if "axis" in auxiliary:
            axis = matrix(auxiliary["axis"])
            check(self.x.ndim == 2 and axis.shape == (self.x.shape[1],) and np.isfinite(axis).all(),
                  "one finite axis coordinate per feature column")
            self.axis = axis
        if self.method in PREDICTIONS_IN_TARGET:
            check(self.x.shape[1] == 1 and "target" in auxiliary, "one archived reference column")
            predictions = matrix(auxiliary["target"]).reshape(self.x.shape[0], 1)
            auxiliary["target"] = {"dtype": "float64", "shape": [self.x.shape[0]],
                                   "values": self.x.reshape(-1).tolist()}
            self.x = predictions
            self.x_field, self.target_field = "auxiliary.target", "fit.x"
        self.ids = list(dataset["fit"]["sample_ids"])
        check(len(self.ids) == self.x.shape[0] == len(set(self.ids)), "sample IDs must be unique rows")
        self.rows = dict(zip(self.ids, self.x))
        check(len(recipe["pipeline"]) == 1 and recipe["pipeline"][0]["entry"] == self.method, "recipe entry")
        self.params = dict(recipe["pipeline"][0]["parameters"])
        if self.method == "utilities.signal_type_detector":
            # The SDK case also stores two expected values for its qualification assertions.
            self.params.pop("expected_type", None)
            self.params.pop("expected_confidence", None)
        if self.method == "diagnostics.correlation_test" and "permutations" in self.params:
            # The archived diagnostic recipe names the same count differently from the role constructor.
            count = self.params.pop("permutations")
            check(self.params.setdefault("n_permutations", count) == count, "conflicting permutation counts")
        # The ABI 2.26 archive selected rows by position through a low-level entry point. The
        # Methods procedure has no such parameter: on the chart route a row selection is the
        # procedure's own sample-identity set, so the archived positions become those rows.
        self.row_selection = self.params.pop("row_indices", None)
        if self.row_selection is not None:
            check(len(set(self.row_selection)) == len(self.row_selection)
                  and all(0 <= i < len(self.ids) for i in self.row_selection), "archived row selection")
            self.ids = [self.ids[i] for i in self.row_selection]
            self.x = self.x[self.row_selection]
            self.rows = dict(zip(self.ids, self.x))
        self.archived = fields
        self.expected_refusal = False
        if self.method == NORMALIZE_LOSS:
            check(set(auxiliary) == {"baselines"}, "normalization requires the archived baselines")
            invalid = self.params.pop("invalid", None)
            check(type(invalid) is bool and invalid == ("status" in self.archived),
                  "normalization expectation must agree with the archived result")
            if invalid:
                check(self.archived == {"status": {"dtype": "int64", "shape": [], "values": [1]}},
                      "invalid normalization expects the native invalid-argument status")
            self.expected_refusal = invalid
        self.target = self.target_shape = None
        self.reference = None
        self.reference_ids: list[str] = []
        self.reference_role = PAIRED_DOMAIN if self.method == "utilities.transfer_metrics" else "target_domain"
        self.reference_id_rule = PAIRED_DOMAIN_ID_RULE if self.reference_role == PAIRED_DOMAIN else REFERENCE_ID_RULE
        if target in auxiliary:
            values = matrix(auxiliary[target])
            if self.row_selection is not None:
                values = values[self.row_selection]
            self.target_shape = list(values.shape)
            check(values.shape[0] == len(self.ids) and values.ndim in (1, 2), "one target row per input row")
            self.target = values.reshape(len(self.ids), -1)
            self.target_rows = dict(zip(self.ids, self.target))
        if "target_domain" in auxiliary:
            self.reference = matrix(auxiliary["target_domain"])
            check(self.reference.ndim == 2 and self.reference.shape[1] == self.x.shape[1],
                  "reference and input widths differ")
            if self.reference_role == PAIRED_DOMAIN:
                check(self.reference.shape[0] == len(self.ids), "paired target domain needs one row per archived sample")
                self.reference_ids = self.ids.copy()
            else:
                self.reference_ids = [f"{self.case}-target_domain-{i}" for i in range(1, self.reference.shape[0] + 1)]
                check(not set(self.reference_ids) & set(self.ids), "declared reference IDs collide with input IDs")
            self.reference_rows = dict(zip(self.reference_ids, self.reference))
        self.target_rule = TARGET_RULE.format(target=self.target_field, x=self.x_field)
        self.roles = {"y": "x"} if self.target is not None else {}
        if self.axis is not None:
            self.roles["axis"] = "x"
        if self.reference is not None:
            self.roles[self.reference_role] = PORT


    # --- identities ---------------------------------------------------------------

    def target_digest(self, ids: list[str]) -> str:
        """Declared target proof: the exact binary64 targets of `ids`, in order."""
        values = np.vstack([self.target_rows[sample] for sample in ids])
        return canonical({"artifact_schema": self.dataset_identity["schema"], "field": self.target_field,
                          "rule": self.target_rule, "sample_ids": ids, "shape": list(values.shape),
                          "binary64_le_sha256": hashlib.sha256(binary64(values)).hexdigest()})

    def envelope(self, ids: list[str] | None = None, *, target_proof: bool = True) -> dict[str, Any]:
        """Training envelope of the rows `ids` (default: every archived row)."""
        ids = self.ids if ids is None else ids
        training = relations(ids)
        return {
            "schema_version": 1,
            "schema_fingerprint": canonical({
                "artifact_schema": self.dataset_identity["schema"],
                "schema_version": self.dataset_identity["schema_version"],
                "field": self.x_field, "dtype": "float64", "width": int(self.x.shape[1])}),
            "plan_fingerprint": canonical({"container_id": self.container_id, "member": "dataset.json",
                                           "view": self.x_field}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
            "coordinator_relations": training,
            "data_content_fingerprint": self.dataset_identity["fingerprint"],
            "target_content_fingerprint": self.target_digest(ids)
            if self.target is not None and target_proof else None,
        }

    def reference_row_ids(self, procedure_ids: list[str] | None = None) -> list[str]:
        if procedure_ids is not None and self.reference_role == PAIRED_DOMAIN:
            return procedure_ids
        return self.reference_ids

    def reference_envelope(self, procedure_ids: list[str] | None = None) -> dict[str, Any]:
        rows = relations(self.reference_row_ids(procedure_ids))
        return {
            "schema_version": 1,
            "schema_fingerprint": canonical({
                "artifact_schema": self.dataset_identity["schema"],
                "schema_version": self.dataset_identity["schema_version"],
                "field": "auxiliary.target_domain", "dtype": "float64", "width": int(self.reference.shape[1])}),
            "plan_fingerprint": canonical({"container_id": self.container_id, "member": "dataset.json",
                                           "view": "auxiliary.target_domain", "sample_id_rule": self.reference_id_rule}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(rows)),
            "coordinator_relations": rows,
            "data_content_fingerprint": self.dataset_identity["fingerprint"],
            "target_content_fingerprint": None,
        }

    def references(self, procedure_ids: list[str] | None = None) -> dict[str, Any] | None:
        if self.reference is None:
            return None
        return {REFERENCE_KEY: {"envelope": self.reference_envelope(procedure_ids),
                                "sample_ids": self.reference_row_ids(procedure_ids)}}

    def cohort(self, ids: list[str], train_ids: list[str]) -> dict[str, Any]:
        """PREDICT envelope: an external-test cohort with its own targets when y is bound."""
        hasher = hashlib.sha256(b"QUALIFICATION-COHORT-V1\0")
        for sample in sorted(ids):
            hasher.update(sample.encode() + b"\0" + binary64(self.rows[sample]))
        if self.axis is not None:
            hasher.update(b"\0axis\0" + binary64(self.axis))
        width = 1 if self.target is None else self.target.shape[1]
        names = ["y"] if width == 1 else [f"y{i}" for i in range(width)]
        return dag_ml.attach_predict_cohort_to_envelope(self.envelope(train_ids), {
            "role": "external_test" if self.target is not None else "inference",
            "relations": relations(ids), "target_names": names,
            "data_content_fingerprint": hasher.hexdigest(),
            "target_content_fingerprint": self.target_digest(sorted(ids)) if self.target is not None else None,
        }).to_dict()

    # --- recipe -------------------------------------------------------------------

    def dsl(self, roles: dict[str, str] | None = None, ids: list[str] | None = None) -> dict[str, Any]:
        roles = self.roles if roles is None else roles
        envelope = self.envelope(ids)
        procedure = {"name": "diagnostic", "operator": f"n4m:{self.method}", "input_port": "x",
                     "params": self.params}
        if roles:
            procedure["role_inputs"] = roles
        bindings = [binding("x", f"n4a.dataset.{self.x_field}", envelope)]
        if self.reference is not None:
            bindings.append(binding(PORT, "n4a.dataset.auxiliary.target_domain", self.reference_envelope(ids)))
        return {
            "id": "dsl:qualification.role-procedure",
            "input": {"name": "x", "representation": "tabular_numeric"},
            "campaign_id": "campaign:qualification.role-procedure",
            "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
            "data_bindings": bindings,
            "steps": [{"kind": "chart", "id": NODE, "operator": {"type": "MethodsDiagnosticChart"},
                       "metadata": {"controller_id": CONTROLLER}, "terminal_procedures": [procedure]}],
        }

    # --- hosts and oracles --------------------------------------------------------

    def python_host(self) -> MethodsProcedureHost:
        port_rows = {PORT: self.reference_rows} if self.reference is not None else {}
        y_rows = self.target_rows if self.target is not None else None
        return MethodsProcedureHost(CONTROLLER, self.rows, y_rows, allow_fit=False,
                                    port_rows=port_rows, x_axis=self.axis)

    def octave_config(self, manifest_json: dict[str, Any], work: Path, *,
                      targets: tuple[list[str], np.ndarray] | None = None) -> dict[str, Any]:
        work.mkdir(parents=True, exist_ok=True)
        config: dict[str, Any] = {"manifest": manifest_json, "trusted_manifest": manifest_json,
                                  "audit_path": str(work / "lifecycle.jsonl"),
                                  "source": {"source_id": "x", "sample_ids": self.ids,
                                             "rows": sidecar(work, "source-x.f64", self.x)}}
        if self.axis is not None:
            config["axis"] = sidecar(work, "feature-axis.f64", self.axis.reshape(1, -1))
        if self.target is not None:
            ids, values = targets if targets is not None else (self.ids, self.target)
            config["targets"] = {"sample_ids": ids, "rows": sidecar(work, "targets-y.f64", values)}
        if self.reference is not None:
            config["references"] = {PORT: {"source_id": PORT, "sample_ids": self.reference_ids,
                                           "rows": sidecar(work, "reference.f64", self.reference)}}
        return config

    def direct(self, ids: list[str]) -> list[dict[str, Any]]:
        """Direct Methods call on the rows of `ids` (archived target shape)."""
        from n4m.roles import method_class

        inputs: dict[str, Any] = {}
        if self.axis is not None:
            inputs["axis"] = self.axis
        if self.target is not None:
            target = np.vstack([self.target_rows[sample] for sample in ids])
            inputs["y"] = target.reshape(-1) if len(self.target_shape) == 1 else target
        if self.reference is not None:
            inputs["X_target"] = np.vstack([self.reference_rows[sample] for sample in self.reference_row_ids(ids)])
        x = np.vstack([self.rows[sample] for sample in ids])
        return procedure_outputs(method_class(self.method)(**self.params).run(x, **inputs))


def binding(input_name: str, request_id: str, envelope: dict[str, Any]) -> dict[str, Any]:
    return {
        "node_id": NODE, "input_name": input_name, "request_id": request_id,
        "schema_fingerprint": envelope["schema_fingerprint"],
        "plan_fingerprint": envelope["plan_fingerprint"],
        "relation_fingerprint": envelope["relation_fingerprint"],
        "output_representation": "tabular_numeric", "feature_set_id": input_name,
        "source_ids": [input_name], "require_relations": True,
    }


def sidecar(directory: Path, name: str, values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=float)
    values = values.reshape(values.shape[0], -1)
    payload = binary64(values)
    (directory / name).write_bytes(payload)
    return {"encoding": "binary64-le-row-major", "file": name, "shape": list(values.shape),
            "sha256": hashlib.sha256(payload).hexdigest()}


def role_manifests(dsl: dict[str, Any], controller_id: str, version: str,
                   admitted: list[str], roles: dict[str, dict[str, str]] | None) -> list[dict[str, Any]]:
    manifests = manifest(dsl, version, admitted)
    manifests[0]["controller_id"] = controller_id
    if roles:
        manifests[0]["terminal_procedure_roles"] = roles
    return manifests


def host_recipe(dsl: dict[str, Any], controller_id: str) -> dict[str, Any]:
    dsl = copy.deepcopy(dsl)
    dsl["steps"][0]["metadata"]["controller_id"] = controller_id
    return dsl


def compare_archived(outputs: list[dict[str, Any]], archived: dict[str, Any]) -> dict[str, Any]:
    """ABI 2.26 SDK fields as expected measurements: bit equality or the largest deviation."""
    by_name = {o["name"]: o for o in outputs}
    report: dict[str, Any] = {}
    for name, field in archived.items():
        values = field["values"]
        candidates = [by_name[name]] if name in by_name else [
            o for o in outputs if len(flat(o)) == len(values)]
        best: dict[str, Any] = {"status": "unmapped"}
        for output in candidates:
            native = flat(output)
            if len(native) != len(values):
                continue
            if all(map(same_number, native, values)):
                best = {"status": "bit_equal", "native_output": output["name"]}
                break
            try:
                deviation = max(abs(float(a) - float(NON_FINITE.get(b, b) if not isinstance(b, (int, float)) else b))
                                for a, b in zip(native, values))
            except (TypeError, ValueError):
                continue
            if name in by_name:
                best = {"status": "differs", "native_output": output["name"], "max_abs_deviation": deviation}
                if len(values) <= 4:
                    best.update(native=[repr(float(v)) for v in native], archived=[repr(v) for v in values])
        report[name] = best
    return report


# --- One host -----------------------------------------------------------------------

class PythonRunner:
    """The reference in-process host; a new host object per run."""

    host = "python"
    controller_id = CONTROLLER

    def __init__(self, runtime: dict[str, str]) -> None:
        self.version = runtime["controller_version"]

    def run(self, scope: RoleScope, manifests: list[dict[str, Any]], work: Path, call: Any) -> Any:
        host = scope.python_host()
        out = call(host, host.artifact_callback)
        check(host.fit_calls == 0 and host.artifact_calls == [], "a chart run touched a model or artifact")
        return out, [t["phase"] for t in host.tasks]


class ProcessRunner:
    """A new live language procedure-profile process per run."""

    def __init__(self, host: str, runtime: dict[str, str]) -> None:
        self.host = host
        self.controller_id = CONTROLLERS[host]
        self.version = runtime_version(host, runtime)
        self.python_runtime = runtime
        self.runtimes: list[dict[str, Any]] = []

    def run(self, scope: RoleScope, manifests: list[dict[str, Any]], work: Path, call: Any, **config: Any) -> Any:
        shutil.rmtree(work, ignore_errors=True)
        sources = scope.octave_config(manifests[0], work, **config)
        if self.host == "r":
            sidecars = [sources["source"], *sources.get("references", {}).values()]
            if "targets" in sources:
                sidecars.append(sources["targets"])
            for source in sidecars:
                source.update(source.pop("rows"))
        with HostWorker(self.host, sources, work) as worker:
            runtime = worker.runtime
            check(runtime["controller_version"] == self.version
                  and runtime["library_sha256"] == self.python_runtime["library_sha256"]
                  and Path(runtime["library"]).resolve() == Path(self.python_runtime["library_path"]).resolve(),
                  f"{self.host} loaded another Methods library: {runtime}")
            self.runtimes.append(runtime)
            out = call(worker.operator, worker.artifact)
            check(worker.artifact_calls == [], "a chart run touched an artifact")
            return out, [t["phase"] for t in worker.calls]


def case_token(case: str) -> str:
    """A short stable identifier token for a case: lineage identifiers are bounded to 128 bytes."""
    return hashlib.sha256(case.encode()).hexdigest()[:16]


def capture(runner: Any, scope: RoleScope, dsl: dict[str, Any], manifests: list[dict[str, Any]],
            envelope: dict[str, Any], work: Path, ids: list[str] | None = None,
            **config: Any) -> tuple[dict[str, Any], list[str]]:
    package_id = f"package:qualification.roles.{runner.host}.{case_token(scope.case)}"
    ids = scope.ids if ids is None else ids

    def call(operator: Any, artifact: Any) -> dict[str, Any]:
        return json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, manifests, operator, "REFIT", training_sample_ids=ids, package_id=package_id,
            artifact_callback=artifact, procedure_references_json=scope.references(ids)))

    return runner.run(scope, manifests, work, call, **config)


def replay(runner: Any, scope: RoleScope, package_json: str, cohort: dict[str, Any], work: Path,
           name: str) -> tuple[dict[str, Any], list[str]]:
    package = json.loads(package_json)
    references = {REFERENCE_KEY: scope.reference_envelope()} if scope.reference is not None else None

    def call(operator: Any, artifact: Any) -> dict[str, Any]:
        return dag_ml.replay_initial_full_refit_in_process(
            package_json, cohort, operator, {}, [o["output_id"] for o in package["procedure_outputs"]],
            f"run:qualification.roles.{runner.host}.{case_token(scope.case)}.{name}", artifact_callback=artifact,
            procedure_references=references)

    return runner.run(scope, [runner.manifest], work, call)


def check_result(scope: RoleScope, result: dict[str, Any], ids: list[str]) -> None:
    expected_roles = {}
    if scope.target is not None:
        expected_roles["y"] = ids
    if scope.reference is not None:
        expected_roles[scope.reference_role] = scope.reference_row_ids(ids)
    check(result.get("role_inputs", {}) == scope.roles and result.get("role_sample_ids", {}) == expected_roles,
          f"{scope.case}: role rows differ: {result.get('role_sample_ids')}")
    check(result_fingerprint(result) == result["result_fingerprint"], "result digest recomputed independently")


def plans(scope: RoleScope) -> list[tuple[str, list[str], list[tuple[str, list[str]]]]]:
    """(plan, REFIT rows, PREDICT cohorts) of a scope.

    ``archived``: REFIT on every archived row (the archived measurement scope).
    Without a target role it is replayed on inference cohorts: the full rows and,
    with at least four rows, a strict subset. A target-bound procedure has no
    replay here: an external-test cohort must be disjoint from the REFIT rows.
    ``split``: REFIT on the even-position rows, PREDICT on the disjoint
    odd-position rows (an external-test cohort with its own targets when y is
    bound): a fit scope and an evaluate scope of the same archived population.
    """
    archived: list[tuple[str, list[str]]] = []
    if scope.target is None:
        archived.append(("full", scope.ids))
        if len(scope.ids) >= SUBSET_MIN_ROWS:
            archived.append(("subset", scope.ids[::2]))
    out = [("archived", scope.ids, archived)]
    if len(scope.ids) >= 2:
        out.append(("split", scope.ids[::2], [("evaluate", scope.ids[1::2])]))
    return out


def qualify_plan(scope: RoleScope, runner: Any, admitted: list[str], roles: dict[str, Any],
                 args: argparse.Namespace, python_results: dict[str, Any], plan: str, train_ids: list[str],
                 cohorts: list[tuple[str, list[str]]]) -> dict[str, Any]:
    key = f"{scope.case}--{plan}"
    dsl = host_recipe(scope.dsl(ids=train_ids), runner.controller_id)
    manifests = role_manifests(dsl, runner.controller_id, runner.version, admitted, roles)
    runner.manifest = manifests[0]
    envelope = scope.envelope(train_ids)
    work = args.work / runner.host / key
    reference = python_results.get(key) if runner.host != "python" else None
    try:
        outcome, phases = capture(runner, scope, dsl, manifests, envelope, work / "refit", train_ids)
    except Exception as error:  # noqa: BLE001 - a native refusal of a split is recorded, not hidden.
        check(plan == "split", f"{runner.host} {key}: archived REFIT failed: {error}")
        text = f"{type(error).__name__}: {str(error)[-600:]}"
        check(reference is None or "refit_refused" in reference, f"{runner.host} {key}: refusal differs from Python")
        return {"plan": plan, "refit_rows": len(train_ids), "refit_refused": text}
    check(phases == ["REFIT"], "one REFIT chart task")
    package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
    package_json, record_json = json.dumps(package), json.dumps(record)
    check(package["outputs"] == [] and package["artifacts"] == [] and package["raw_artifact_payloads"] == {}
          and package["data_identities"] == [], "procedure-only package publishes no fitted state")
    check(not (keys(package) & FITTED_KEYS) and not (keys(record) & FITTED_KEYS), "no fitted key")
    dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
    identities = {i["requirement_key"]: i for i in record["input_data_identities"]}
    check(identities[f"{NODE}.x"]["target_content_fingerprint"] == envelope["target_content_fingerprint"],
          "the input identity carries the target proof")
    (result,) = record["procedure_results"]
    check(result["sample_ids"] == train_ids and result["params"] == scope.params, "result identity")
    check_result(scope, result, train_ids)
    direct = scope.direct(train_ids)
    check(json.dumps(result["outputs"]) == json.dumps(direct),
          f"{runner.host} {key}: REFIT differs from a direct Methods call")
    if reference is not None:
        check(record["input_data_identities"] == reference["input_data_identities"],
              f"{runner.host} {key}: input identities differ from the Python reference host")
        check(result["result_fingerprint"] == reference["result_fingerprint"],
              f"{runner.host} {key}: result differs from the Python reference host")

    replays: dict[str, Any] = {}
    for name, ids in cohorts:
        cohort = scope.cohort(ids, train_ids)
        try:
            replayed, phases = replay(runner, scope, package_json, cohort, work / f"predict-{name}", name)
        except Exception as error:  # noqa: BLE001 - a native refusal of a small cohort is recorded.
            if scope.reference_role == PAIRED_DOMAIN:
                check("row-paired procedure role input" in str(error), f"{runner.host} {key}: wrong refusal: {error}")
            else:
                check(name != "full", f"{runner.host} {key}: full-cohort replay failed: {error}")
            replays[name] = {"refused": f"{type(error).__name__}: {str(error)[-400:]}", "cohort_rows": len(ids)}
            continue
        check(scope.reference_role != PAIRED_DOMAIN, "row-paired REFIT values cannot be sent to a PREDICT cohort")
        check(phases == ["PREDICT"], "one fit-free PREDICT task")
        (predicted,) = replayed["replay_outcome"]["procedure_results"]
        check(sorted(predicted["sample_ids"]) == sorted(ids) and predicted["phase"] == "PREDICT",
              "replay covers exactly the cohort rows")
        check_result(scope, predicted, predicted["sample_ids"])
        direct_cohort = scope.direct(predicted["sample_ids"])
        check(json.dumps(predicted["outputs"]) == json.dumps(direct_cohort),
              f"{runner.host} {key}: PREDICT {name} differs from a direct Methods call")
        replays[name] = {"cohort_rows": len(ids), "cohort_role": cohort["predict_cohort"]["role"],
                         "cohort_target_content_fingerprint": cohort["predict_cohort"].get(
                             "target_content_fingerprint"),
                         "result_fingerprint": predicted["result_fingerprint"],
                         "outputs_equal_refit": predicted["outputs"] == result["outputs"],
                         "row_order_equals_refit": predicted["sample_ids"] == train_ids}
        if reference is not None:
            check(predicted["result_fingerprint"] == reference["replays"][name].get("result_fingerprint"),
                  f"{runner.host} {key}: PREDICT {name} differs from the Python reference host")

    bundle = args.evidence / runner.host / "bundles" / f"{scope.method}--{key}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    write_bundle(bundle, {
        "procedure_record.json": record_json, "package.json": package_json,
        "recipe/dsl.json": json.dumps(dsl), "recipe/controller_manifests.json": json.dumps(manifests),
        "recipe/training_envelope.json": json.dumps(envelope),
        "recipe/procedure_references.json": json.dumps(scope.references(train_ids)),
        "recipe/inputs.json": json.dumps({"preview": str(args.preview), "archive": scope.archive, "plan": plan,
                                          "container_sha256": scope.container_sha256,
                                          "dataset_identity": scope.dataset_identity,
                                          "target_rule": scope.target_rule if scope.target is not None else None,
                                          "procedure_x_field": scope.x_field,
                                          "reference_id_rule": scope.reference_id_rule
                                          if scope.reference is not None else None}),
    })
    audit = []
    if (work / "refit" / "lifecycle.jsonl").exists():
        audit = [json.loads(line) for line in (work / "refit" / "lifecycle.jsonl").read_text().splitlines()]
    report = {
        "plan": plan, "refit_rows": len(train_ids),
        "input_data_identities": record["input_data_identities"],
        "result_fingerprint": result["result_fingerprint"],
        "outputs": [(o["name"], o["kind"]) for o in result["outputs"]],
        "package_fingerprint": package["package_fingerprint"], "record_fingerprint": record["record_fingerprint"],
        "replays": replays, "bundle": str(bundle), "bundle_sha256": sha256_file(bundle), "audit": audit,
    }
    if plan == "archived":
        report["archived_abi_2_26_measurements"] = compare_archived(result["outputs"], scope.archived)
    return report


def qualify_scope(scope: RoleScope, runner: Any, admitted: list[str], roles: dict[str, Any],
                  args: argparse.Namespace, python_results: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "method": scope.method, "archive": scope.archive, "container_sha256": scope.container_sha256,
        "rows": len(scope.ids), "width": int(scope.x.shape[1]), "params": scope.params,
        "role_inputs": scope.roles, "target_shape": scope.target_shape,
        "procedure_x_field": scope.x_field, "target_role_field": scope.target_field if scope.target is not None
        else None,
        "archived_row_indices_as_identity_rows": scope.row_selection,
        "reference_rows": len(scope.reference_ids),
        "archived_runtime": {k: scope.archived_runtime.get(k) for k in ("methods_revision", "methods_version",
                                                                        "methods_abi", "sdk_version")},
        "plans": {},
    }
    if scope.expected_refusal:
        dsl = host_recipe(scope.dsl(), runner.controller_id)
        manifests = role_manifests(dsl, runner.controller_id, runner.version, admitted, roles)
        runner.manifest = manifests[0]
        refusal = refused(lambda: capture(runner, scope, dsl, manifests, scope.envelope(),
                                          args.work / runner.host / scope.case), NORMALIZE_LOSS_DOMAIN_ERROR)
        check("invalid argument" in refusal.lower().replace("_", " "),
              f"{runner.host} {scope.case}: expected the native invalid-argument status")
        report["expected_refusal"] = {"status": 1, "message": NORMALIZE_LOSS_DOMAIN_ERROR}
        return report
    for plan, train_ids, cohorts in plans(scope):
        report["plans"][plan] = qualify_plan(scope, runner, admitted, roles, args, python_results, plan,
                                             train_ids, cohorts)
    return report


# --- Refusals -------------------------------------------------------------------------

def refusals(target_scope: RoleScope, both_scope: RoleScope, runner: Any, admitted: list[str],
             roles: dict[str, Any], args: argparse.Namespace) -> dict[str, str]:
    out: dict[str, str] = {}
    work = args.work / runner.host / "refusals"
    dsl = host_recipe(target_scope.dsl(), runner.controller_id)
    manifests = role_manifests(dsl, runner.controller_id, runner.version, admitted, roles)
    runner.manifest = manifests[0]
    out["refit_without_target_proof"] = refused(
        lambda: capture(runner, target_scope, dsl, manifests, target_scope.envelope(target_proof=False),
                        work / "no-proof"), "requires an attested target content fingerprint")
    x_only = role_manifests(dsl, runner.controller_id, runner.version, admitted, None)
    out["target_role_not_admitted_by_host_manifest"] = refused(
        lambda: capture(runner, target_scope, dsl, x_only, target_scope.envelope(), work / "x-only"),
        "not admitted with input roles")
    other_port = host_recipe(target_scope.dsl({"y": PORT}), runner.controller_id)
    out["target_role_on_another_port"] = refused(
        lambda: capture(runner, target_scope, other_port, manifests, target_scope.envelope(), work / "port"),
        "must name its input port")
    unbound = host_recipe(target_scope.dsl({}), runner.controller_id)
    out["required_target_unbound"] = refused(
        lambda: capture(runner, target_scope, unbound, manifests, target_scope.envelope(), work / "unbound"),
        "is not admitted by controller")
    outcome, _ = capture(runner, target_scope, dsl, manifests, target_scope.envelope(), work / "package")
    package_json = json.dumps(outcome["initial_full_refit_package"])
    inference = dag_ml.attach_predict_cohort_to_envelope(target_scope.envelope(), {
        "role": "inference", "relations": relations(target_scope.ids), "target_names": ["y"],
        "data_content_fingerprint": "9" * 64, "target_content_fingerprint": None}).to_dict()
    out["predict_inference_cohort_without_targets"] = refused(
        lambda: replay(runner, target_scope, package_json, inference, work / "inference", "inference"),
        "external_test predict cohort")
    if runner.host != "python":
        missing = (target_scope.ids[:-1], target_scope.target[:-1])
        out["host_target_missing_for_a_procedure_row"] = refused(
            lambda: capture(runner, target_scope, dsl, manifests, target_scope.envelope(), work / "missing",
                            targets=missing), "No target for a procedure row")
        shape = (target_scope.ids, target_scope.target[:-1])
        out["host_target_rows_differ_from_their_ids"] = refused(
            lambda: capture(runner, target_scope, dsl, manifests, target_scope.envelope(), work / "shape",
                            targets=shape), "shape mismatch")
    else:
        host = target_scope.python_host()
        host.y_rows = {k: v for k, v in host.y_rows.items() if k != target_scope.ids[0]}
        out["host_target_missing_for_a_procedure_row"] = refused(
            lambda: json.loads(dag_ml.execute_phase_in_process(
                dsl, target_scope.envelope(), manifests, host, "REFIT", training_sample_ids=target_scope.ids,
                package_id="package:q.missing", artifact_callback=host.artifact_callback)), "has no target for")
    # Target + reference: a reference that is not admitted for this procedure.
    both_dsl = host_recipe(both_scope.dsl(), runner.controller_id)
    target_only = {op: r for op, r in roles.items() if op != f"n4m:{both_scope.method}"}
    target_only[f"n4m:{both_scope.method}"] = {"y": "required"}
    both_manifests = role_manifests(both_dsl, runner.controller_id, runner.version, admitted, target_only)
    out["reference_role_not_admitted"] = refused(
        lambda: capture(runner, both_scope, both_dsl, both_manifests, both_scope.envelope(), work / "both"),
        "role `target_domain` is not admitted")
    return out


def blocked_scope(row: dict[str, Any], admitted_roles: dict[str, Any], derived: dict[str, Any]) -> str | None:
    """The owner reason that keeps an inventory scope off this route, or None."""
    operator = f"n4m:{row['method']}"
    auxiliary = set(row["operands"]["auxiliary"])
    unsupported = auxiliary - {"axis", "target_domain", target_key(row["method"])}
    if unsupported:
        return f"auxiliary input {sorted(unsupported)} has no routed role"
    if operator not in derived:
        return ("not derived by n4m_terminal_procedure_role_refs: the Methods manifest declares an input "
                "beyond y/target_domain (fold_ids) that no chart role routes")
    if operator not in admitted_roles:
        return "the derived role contract is outside the profile admitted by the hosts"
    return None


# --- Fresh-process mode -----------------------------------------------------------------

def mode_fresh(args: argparse.Namespace, out: dict[str, Any]) -> None:
    runtime = MethodsProcedureHost(CONTROLLER, {}).runtime
    runner = PythonRunner(runtime) if args.host == "python" else ProcessRunner(args.host, runtime)
    for bundle_path in sorted((args.evidence / args.host / "bundles").glob("*.zip")):
        with zipfile.ZipFile(bundle_path) as bundle:
            read = lambda name: bundle.read(name).decode()  # noqa: E731
            record_json, package_json = read("procedure_record.json"), read("package.json")
            dsl, manifests = json.loads(read("recipe/dsl.json")), json.loads(read("recipe/controller_manifests.json"))
            envelope = json.loads(read("recipe/training_envelope.json"))
            references = json.loads(read("recipe/procedure_references.json"))
            inputs = json.loads(read("recipe/inputs.json"))
        scope = RoleScope(Path(inputs["preview"]), inputs["archive"])
        train_ids = json.loads(record_json)["training_sample_ids"]
        check(scope.container_sha256 == inputs["container_sha256"] and envelope == scope.envelope(train_ids)
              and references == scope.references(train_ids), "stored inputs differ from the archived input identity")
        check(manifests[0]["controller_version"] == runner.version, "this process loaded another Methods runtime")
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
        runner.manifest = manifests[0]
        key = f"{scope.case}--{inputs['plan']}"
        fresh, phases = capture(runner, scope, dsl, manifests, envelope, args.work / "fresh" / args.host / key,
                                train_ids)
        check(phases == ["REFIT"], "one cold REFIT chart task")
        fresh_json = json.dumps(fresh["procedure_record"])
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json, fresh_json)
        out.setdefault("scopes", {})[key] = {
            "reproduced_record_fingerprint": fresh["procedure_record"]["record_fingerprint"],
            "reproduced_equals_archived": fresh["procedure_record"] == json.loads(record_json),
            "result_fingerprints": [r["result_fingerprint"] for r in fresh["procedure_record"]["procedure_results"]],
        }
    out["runtime"] = runner.version
    out["reproduced"] = True


# --- Main -----------------------------------------------------------------------------

def main_qualification(args: argparse.Namespace) -> int:
    from n4m.roles._base import manifest as methods_manifest

    runtime = MethodsProcedureHost(CONTROLLER, {}).runtime
    if args.expect_lib_sha256:
        check(runtime["library_sha256"] == args.expect_lib_sha256, f"library {runtime} differs from the pin")
    admitted, roles = admitted_procedures(), admitted_procedure_roles()
    derived = json.loads(dag_ml.n4m_terminal_procedure_role_refs_json(json.dumps(methods_manifest())))
    inventory = json.loads(args.inventory.read_text())
    rows = [r for r in inventory["rows"] if r["class"] in ("named_role_required", "reference_role_required")]
    scopes, blocked = [], {}
    for row in rows:
        reason = blocked_scope(row, roles, derived)
        if reason:
            blocked[row["archive"]] = {"class": row["class"], "auxiliary": row["operands"]["auxiliary"],
                                       "reason": reason}
        else:
            scopes.append(RoleScope(args.preview, row["archive"]))
    extension = next(Path(dag_ml.__file__).parent.glob("_dag_ml*.so"))
    evidence: dict[str, Any] = {
        "methods_runtime": runtime, "dag_ml": {"module": dag_ml.__file__, "extension": str(extension),
                                               "extension_sha256": sha256_file(extension)},
        "inventory": {"path": str(args.inventory), "sha256": sha256_file(args.inventory), "scopes": len(rows)},
        "admitted_procedure_roles": roles, "derived_procedure_roles": derived,
        "runnable": [s.archive for s in scopes], "blocked": blocked, "hosts": {},
    }
    python_results: dict[str, Any] = {}
    for host in args.hosts.split(","):
        runner = PythonRunner(runtime) if host == "python" else ProcessRunner(host, runtime)
        report: dict[str, Any] = {"controller_id": runner.controller_id, "controller_version": runner.version,
                                  "scopes": {}}
        for scope in scopes:
            report["scopes"][scope.case] = qualify_scope(scope, runner, admitted, roles, args, python_results)
        if host == "python":
            python_results = {f"{case}--{plan}": item for case, scope_report in report["scopes"].items()
                              for plan, item in scope_report["plans"].items()}
        target_scope = next((s for s in scopes if s.method == "diagnostics.regression_metrics"), None)
        both_scope = next((s for s in scopes if s.method == "diagnostics.pls_monitoring"), None)
        report["refusals"] = (refusals(target_scope, both_scope, runner, admitted, roles, args)
                              if target_scope is not None and both_scope is not None else {})
        if host != "python":
            report["runtime"] = runner.runtimes[0]
        out_path = args.evidence / host / "fresh.json"
        command = [sys.executable, __file__, "--mode", "fresh", "--host", host, "--evidence", str(args.evidence),
                   "--work", str(args.work), "--out", str(out_path)]
        completed = subprocess.run(command, capture_output=True, text=True, check=False, env=dict(os.environ))
        fresh = json.loads(out_path.read_text()) if out_path.exists() else {}
        fresh.update({"command": " ".join(command), "exit": completed.returncode})
        if completed.returncode:
            fresh["stderr_tail"] = completed.stderr[-3000:]
        check(completed.returncode == 0 and fresh.get("reproduced"), f"{host} cold re-execution failed: {fresh}")
        for key, item in fresh["scopes"].items():
            case, plan = key.rsplit("--", 1)
            check(item["reproduced_equals_archived"]
                  and item["result_fingerprints"] == [report["scopes"][case]["plans"][plan]["result_fingerprint"]],
                  f"{host} {key}: cold re-execution changed the result")
        report["fresh"] = fresh
        evidence["hosts"][host] = report
    (args.evidence / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True))
    files = sorted(p for p in args.evidence.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (args.evidence / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(args.evidence)}\n" for p in files))
    summary = {host: {"scopes": len(r["scopes"]), "refusals": sorted(r["refusals"]),
                      "fresh_reproduced": len(r["fresh"]["scopes"])} for host, r in evidence["hosts"].items()}
    summary["blocked"] = {k: v["reason"][:60] for k, v in blocked.items()}
    print(json.dumps(summary, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--hosts", default="python,octave")
    parser.add_argument("--expect-lib-sha256")
    parser.add_argument("--mode", choices=["qualify", "fresh"], default="qualify")
    parser.add_argument("--host", choices=["python", "octave", "r"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "qualify":
        check(bool(args.preview and args.inventory), "--preview and --inventory are required")
        return main_qualification(args)
    report: dict[str, Any] = {}
    try:
        mode_fresh(args, report)
    finally:
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
