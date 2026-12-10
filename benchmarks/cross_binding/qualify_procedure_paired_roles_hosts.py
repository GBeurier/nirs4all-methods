#!/usr/bin/env python3
"""Live qualification of chart procedures with row-paired int64 roles (`labels`, `groups`).

Scopes are archived Methods qualification cases (Core ``.n4a`` containers
under ``<preview>/<method>/<case>/python-binding.n4a``) of the statistical
diagnostics whose Methods procedure role reads signed int64 categorical
operands: ``adjusted_rand_index``, ``cluster_jaccard_matrix`` (two class
partitions), ``energy_distance``, ``factor_association_exact`` (with the
target ``y``), ``group_means``, ``permanova``, ``permdisp`` and
``variance_components``. The archive stores the procedure rows in
``dataset.json`` (``fit.x`` with its sample IDs) and the integer operands as
recipe parameters, position-aligned with ``fit.sample_ids`` (exact
``{"integer_decimal": ...}`` beyond 2^53). ``ARCHIVE_ROLES`` translates each
archived parameter to its Methods role or parameter name, explicitly per
method; a translation that would change the operand (a declared group count
that differs from the distinct codes) blocks the scope instead.

Each integer operand becomes a host-owned ``sample_metadata`` source keyed by
sample ID and is bound as a row-paired role port (``x_labels`` / ``x_groups``)
with its own envelope: the data content fingerprint is a declared digest of
the exact int64 values, in row order, with their sample IDs. For every
runnable scope and host (``python``: the reference in-process
``MethodsProcedureHost``; ``octave``: the live Octave procedure profile of
``octave_methods_roles_adapter.m`` over the published JSONL frames, with the
paired values as exact ``int64-le`` sidecars) a procedure-only initial full
refit runs through the DAG-ML PyO3 scheduler with the loaded Methods C ABI, in
two plans:

- ``archived``: every archived row, in archived order;
- ``reversed``: the same rows in reversed order. The host must read each value
  by sample ID: the result equals a direct Methods call on the reversed rows
  and values.

Each plan requires a fit-free package and record whose input identities hold
the paired digests, ``role_sample_ids`` equal to the procedure rows, outputs
bit-equal to a direct ``n4m.roles`` call with exact ``int64`` operands, for
Octave the Python host's input identities and ``result_fingerprint`` (same
library), and a results-only bundle that a fresh process reloads, re-runs with a new host and
validates as an exact reproduction. The archived ABI 2.26 fields are compared
as expected measurements only (``FIELD_NAMES``), never as an execution.

Refusals are checked live: reordered, partial or unsupplied paired inputs, a
host without a value for a row (each host), a binary64 source value, a host
that does not admit the role, a PREDICT replay, and an exact reproduction with
relabeled partitions whose Rand index is bit-identical.
Each host also runs an earlier X-only chart (no role, no paired port) with the Python
host's identities and result fingerprint.

``r``: the live R procedure profile of ``r_methods_multimodal_adapter.R`` over the same
frames, with the same ``int64-le`` sidecars, which it passes to the Methods R binding as
exact signed decimal text (``n4m_run_typed``); for R as for Octave, the input identities and
``result_fingerprint`` must equal the Python host's. Each non-Python host also runs its own
missing-value refusal and the relabeled-partition reproduction refusal on its own results.

For R: ``DAG_ML_RSCRIPT`` and ``R_LIBS`` (a Methods R package that accepts signed decimal
int64 role inputs, built against the same library).

For Octave: ``DAG_ML_OCTAVE`` and ``DAG_ML_OCTAVE_METHODS_PATH`` (a Methods
Octave binding with typed procedure results and MEX built against the same
library).

Required environment: ``N4M_LIB_PATH`` (the Methods library), the Methods
Python binding and this worktree's ``dag_ml`` on ``PYTHONPATH``.

Usage: qualify_procedure_paired_roles_hosts.py --preview DIR --inventory JSON
       --evidence DIR --work DIR [--hosts python,octave,r] [--expect-lib-sha256 HEX]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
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
from methods_procedure_python_controller import admitted_procedure_roles  # noqa: E402
from benchmarks.cross_binding.qualify_procedure_hosts_r_octave import CONTROLLERS, HostWorker, runtime_version, write_bundle  # noqa: E402
from benchmarks.cross_binding.qualify_procedure_roles_hosts import (  # noqa: E402
    RoleScope,
    binary64,
    case_token,
    host_recipe,
    matrix,
    role_manifests,
    sidecar,
)
from benchmarks.cross_binding.qualify_raw_procedures_python import (  # noqa: E402
    AGGREGATION,
    CONTROLLER,
    FITTED_KEYS,
    LEAKAGE,
    NODE,
    canonical,
    flat,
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

PAIRED_PORTS = {"labels": "x_labels", "groups": "x_groups", "fold_ids": "x_fold_ids"}
# An X-only procedure (no role) that every host must still run unchanged.
X_ONLY_OPERATOR = "n4m:utilities.finite_column_quantiles"
PAIRED_REPRESENTATION = "sample_metadata"
VALUE_RULE = "recipe parameter value i is the {role} operand of fit.sample_ids[i] (archived order)"
# Archived recipe parameter -> ("role", Methods role) | ("param", Methods parameter) | ("count", role)
# | ("target", "y"). "count" is a declared group count that the Methods role derives from the
# data: it must equal the distinct codes of that role, otherwise the scope is blocked.
ARCHIVE_ROLES: dict[str, dict[str, tuple[str, str]]] = {
    "aom_pop.aom_chain_scores": {name: ("param", name) for name in (
        "chain_offsets", "op_kinds", "param_offsets", "chain_params", "ridge_lambdas", "scale_x", "scale_y", "cv")},
    "diagnostics.adjusted_rand_index": {"labels_a": ("role", "labels"), "labels_b": ("role", "groups")},
    "diagnostics.cluster_jaccard_matrix": {"labels_a": ("role", "labels"), "labels_b": ("role", "groups"),
                                           "clusters_a": ("param", "n_clusters_a"),
                                           "clusters_b": ("param", "n_clusters_b")},
    "diagnostics.energy_distance": {"codes": ("role", "groups"), "n_groups": ("count", "groups"),
                                    "permutations": ("param", "n_permutations"), "seed": ("param", "seed")},
    "diagnostics.factor_association_exact": {"groups": ("role", "labels"), "categorical": ("param", "categorical"),
                                             "max_arrangements": ("param", "max_arrangements")},
    "diagnostics.group_means": {"codes": ("role", "groups"), "n_groups": ("count", "groups")},
    "diagnostics.permanova": {"codes": ("role", "labels"), "strata": ("role", "groups"),
                              "scheme": ("param", "scheme"), "permutations": ("param", "n_permutations"),
                              "seed": ("param", "seed")},
    "diagnostics.permdisp": {"codes": ("role", "groups"), "permutations": ("param", "n_permutations"),
                             "seed": ("param", "seed")},
    "diagnostics.variance_components": {"groups": ("role", "groups")},
    "utilities.sweep": {"fold_ids": ("role", "fold_ids"), "ridge_lambdas": ("param", "ridge_lambdas"),
                        "score_only": ("param", "score_only")},
}
TARGET_ARCHIVE_METHODS = frozenset({
    "diagnostics.approximate_press", "diagnostics.correlation_test", "diagnostics.pls_diagnostics",
    "diagnostics.regression_metrics", "diagnostics.regression_scores", "utilities.moments",
})
ARCHIVE_METHODS = ARCHIVE_ROLES.keys() | TARGET_ARCHIVE_METHODS
# Archived ABI 2.26 result field -> Methods role output, where the names differ.
FIELD_NAMES: dict[str, dict[str, str]] = {
    "diagnostics.approximate_press": {"press": "press_per_component", "rmse": "rmse_per_component"},
    "diagnostics.correlation_test": {"correlation": "coefficient", "unique_x": "distinct_x", "unique_y": "distinct_y"},
    "diagnostics.regression_metrics": {"r_squared": "r2", "relative_rmse": "nrmse", "residual_sd": "sep"},
    "diagnostics.adjusted_rand_index": {"adjusted_rand_index": "ari"},
    "diagnostics.cluster_jaccard_matrix": {"cluster_sizes_a": "sizes_a", "cluster_sizes_b": "sizes_b",
                                           "intersection_counts": "intersections", "jaccard_scores": "jaccard"},
    "diagnostics.energy_distance": {"mean_distance": "mean_distances"},
    "diagnostics.factor_association_exact": {"permutation_arrangements": "arrangements",
                                             "minimum_p_value": "min_p_value", "maximum_effect": "max_statistic"},
    "diagnostics.group_means": {"group_means": "means"},
    "diagnostics.permanova": {"ss_reduced": "ss_covariates", "ss_strata": "ss_covariates"},
    "diagnostics.permdisp": {"f_statistic": "f"},
    "diagnostics.variance_components": {"between_variance": "between", "within_variance": "within"},
}


def exact_int(value: Any) -> int:
    """An archived integer: a JSON integer or an exact `integer_decimal` token."""
    if isinstance(value, dict):
        check(set(value) == {"integer_decimal"}, f"unexpected integer token {value}")
        text = value["integer_decimal"]
        check(str(int(text)) == text, f"non-canonical integer token {text}")
        value = int(text)
    check(isinstance(value, int) and not isinstance(value, bool), f"archived operand {value!r} is not an integer")
    check(-(1 << 63) <= value < (1 << 63), f"archived operand {value} does not fit int64")
    return value


def int64_digest(values: list[int]) -> str:
    return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()


class PairedScope:
    """One archived case: verified container, procedure rows and their int64 operands."""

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
        self.recipe_sha256 = hashlib.sha256(members["recipe.json"]).hexdigest()
        self.archived_runtime = json.loads(members["run.json"])["runtime"]
        self._load_operands(
            json.loads(members["dataset.json"]),
            json.loads(members["recipe.json"]),
            json.loads(members["result.json"])["outputs"][0]["fields"],
        )

    def _load_operands(self, dataset, recipe, fields):
        fit = dataset["fit"]
        check({"sample_ids", "x"} <= set(fit) <= {"sample_ids", "x", "y"},
              f"{self.case}: unexpected dataset fields")
        auxiliary = dict(dataset.get("auxiliary") or {})
        self.x = matrix(dataset["fit"]["x"])
        self.ids = list(dataset["fit"]["sample_ids"])
        check(len(self.ids) == self.x.shape[0] == len(set(self.ids)), "sample IDs must be unique rows")
        self.rows = dict(zip(self.ids, self.x))
        check(len(recipe["pipeline"]) == 1 and recipe["pipeline"][0]["entry"] == self.method, "recipe entry")
        self.archived_params = dict(recipe["pipeline"][0]["parameters"])
        self.archived = fields
        # Explicit translation of the archived parameters.
        table = ARCHIVE_ROLES[self.method]
        check(set(self.archived_params) <= set(table),
              f"{self.case}: untranslated parameters {sorted(set(self.archived_params) - set(table))}")
        self.params: dict[str, Any] = {}
        if self.method == "diagnostics.variance_components" and {"within_sd_lower", "within_sd_upper"} <= self.archived.keys():
            # The archived SDK profile used the C ABI's analytic interval at 95% confidence.
            self.params["within_sd_confidence"] = 0.95
        if self.method == "utilities.sweep":
            # The archived ridge profile solves the raw, unscaled fold-local systems.
            self.params.update(center_x=False, center_y=False, scale_x=False, scale_y=False)
        self.values: dict[str, list[int]] = {}
        self.translation: dict[str, str] = {}
        self.blocked: str | None = None
        counts = {}
        for name, raw in self.archived_params.items():
            kind, target = table[name]
            self.translation[name] = f"{kind}:{target}"
            if kind == "param":
                self.params[target] = raw
            elif kind == "count":
                counts[target] = raw
            elif kind == "role":
                values = [exact_int(v) for v in raw]
                if not values:
                    continue  # an empty optional operand (unrestricted PERMANOVA strata) binds no role
                check(len(values) == len(self.ids), f"{self.case}: `{name}` is not one value per row")
                self.values[target] = values
        for role, count in counts.items():
            distinct = len(set(self.values.get(role, [])))
            if count != distinct:
                self.blocked = (f"archived `n_groups` {count} differs from the {distinct} distinct `{role}` "
                                "codes the Methods role derives")
        self.target, self.target_field = None, None
        check("y" not in fit or "target" not in auxiliary, f"{self.case}: duplicate targets")
        if "y" in fit or "target" in auxiliary:
            self.target_field, target = ("fit.y", fit["y"]) if "y" in fit else ("auxiliary.target", auxiliary["target"])
            self.target = matrix(target).reshape(len(self.ids))
            self.translation[self.target_field] = "target:y"
        if "fold_ids" in auxiliary:
            folds = auxiliary["fold_ids"]
            check(folds["dtype"] == "int64" and folds["shape"] == [len(self.ids)]
                  and len(folds["values"]) == len(self.ids) and "fold_ids" not in self.values,
                  f"{self.case}: expected one exact fold ID per calibration row")
            self.values["fold_ids"] = [exact_int(value) for value in folds["values"]]
            self.translation["auxiliary.fold_ids"] = "role:fold_ids"
        check(set(auxiliary) <= {"target", "fold_ids"}, f"{self.case}: unexpected auxiliary inputs")
        self.sources = {PAIRED_PORTS[role]: dict(zip(self.ids, values)) for role, values in self.values.items()}
        self.roles = {role: PAIRED_PORTS[role] for role in self.values}
        if self.target is not None:
            self.roles["y"] = "x"

    # --- identities ---------------------------------------------------------------

    def target_digest(self, ids: list[str]) -> str:
        values = np.asarray([self.target[self.ids.index(sample)] for sample in ids], dtype=float)
        return canonical({"artifact_schema": self.dataset_identity["schema"], "field": self.target_field,
                          "sample_ids": ids, "binary64_le_sha256": hashlib.sha256(binary64(values)).hexdigest()})

    def envelope(self, ids: list[str]) -> dict[str, Any]:
        training = relations(ids)
        return {
            "schema_version": 1,
            "schema_fingerprint": canonical({
                "artifact_schema": self.dataset_identity["schema"],
                "schema_version": self.dataset_identity["schema_version"],
                "field": "fit.x", "dtype": "float64", "width": int(self.x.shape[1])}),
            "plan_fingerprint": canonical({"container_id": self.container_id, "member": "dataset.json",
                                           "view": "fit.x"}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
            "coordinator_relations": training,
            "data_content_fingerprint": self.dataset_identity["fingerprint"],
            "target_content_fingerprint": self.target_digest(ids) if self.target is not None else None,
        }

    def paired_envelope(self, role: str, ids: list[str], sources: dict[str, dict[str, int]] | None = None
                        ) -> dict[str, Any]:
        """Envelope of one row-paired port: its own schema/plan, the training relations and a
        declared digest of the exact int64 values of `ids`, in order."""
        port = PAIRED_PORTS[role]
        source = (sources or self.sources)[port]
        values = [source[sample] for sample in ids]
        training = relations(ids)
        field = next(name for name, rule in self.translation.items() if rule == f"role:{role}")
        if field.startswith("auxiliary."):
            member, view = "dataset.json", field
            storage = {"dataset_sha256": self.dataset_identity["fingerprint"]}
        else:
            member, view = "recipe.json", f"parameters.{field}"
            storage = {"recipe_sha256": self.recipe_sha256}
        return {
            "schema_version": 1,
            "schema_fingerprint": canonical({"artifact_schema": member, "field": view,
                                             "dtype": "int64", "representation": PAIRED_REPRESENTATION}),
            "plan_fingerprint": canonical({"container_id": self.container_id, "member": member,
                                           "view": view, "role": role,
                                           "value_rule": VALUE_RULE.format(role=role)}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
            "coordinator_relations": training,
            "data_content_fingerprint": canonical({**storage, "field": field,
                                                   "sample_ids": ids, "int64_le_sha256": int64_digest(values)}),
            "target_content_fingerprint": None,
        }

    def paired_inputs(self, ids: list[str], sources: dict[str, dict[str, int]] | None = None) -> dict[str, Any]:
        return {f"{NODE}.{PAIRED_PORTS[role]}": {"envelope": self.paired_envelope(role, ids, sources),
                                                 "sample_ids": ids} for role in self.values}

    # --- recipe -------------------------------------------------------------------

    def dsl(self, ids: list[str], controller: str = CONTROLLER, roles: dict[str, str] | None = None
            ) -> dict[str, Any]:
        roles = self.roles if roles is None else roles
        procedure = {"name": "diagnostic", "operator": f"n4m:{self.method}", "input_port": "x",
                     "params": self.params, "role_inputs": roles}
        bindings = [binding("x", "n4a.dataset.fit.x", "tabular_numeric", self.envelope(ids))]
        for role, port in sorted(roles.items()):
            if role in PAIRED_PORTS:
                bindings.append(binding(port, f"n4a.recipe.{role}", PAIRED_REPRESENTATION,
                                        self.paired_envelope(role, ids)))
        return {
            "id": "dsl:qualification.paired-role-procedure",
            "input": {"name": "x", "representation": "tabular_numeric"},
            "campaign_id": "campaign:qualification.paired-role-procedure",
            "root_seed": 7, "leakage_policy": LEAKAGE, "aggregation_policy": AGGREGATION,
            "data_bindings": bindings,
            "steps": [{"kind": "chart", "id": NODE, "operator": {"type": "MethodsDiagnosticChart"},
                       "metadata": {"controller_id": controller}, "terminal_procedures": [procedure]}],
        }

    def host(self, sources: dict[str, dict[str, Any]] | None = None) -> MethodsProcedureHost:
        y_rows = dict(zip(self.ids, self.target)) if self.target is not None else None
        return MethodsProcedureHost(CONTROLLER, self.rows, y_rows, allow_fit=False,
                                    port_rows=self.sources if sources is None else sources)

    def octave_config(self, manifest: dict[str, Any], work: Path,
                      sources: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """Octave procedure profile config: binary64 rows and targets, exact int64 paired sources."""
        work.mkdir(parents=True, exist_ok=True)
        config: dict[str, Any] = {"manifest": manifest, "trusted_manifest": manifest,
                                  "audit_path": str(work / "lifecycle.jsonl"),
                                  "source": {"source_id": "x", "sample_ids": self.ids,
                                             "rows": sidecar(work, "source-x.f64", self.x)}}
        if self.target is not None:
            config["targets"] = {"sample_ids": self.ids,
                                 "rows": sidecar(work, "targets-y.f64", self.target.reshape(-1, 1))}
        config["paired"] = {port: {"source_id": port, "sample_ids": list(source),
                                   "values": int64_sidecar(work, f"{port}.i64", list(source.values()))}
                            for port, source in (self.sources if sources is None else sources).items()}
        return config

    def r_config(self, manifest: dict[str, Any], work: Path,
                 sources: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
        """R procedure profile config: flat binary64 rows and targets, exact int64 paired sources."""
        work.mkdir(parents=True, exist_ok=True)
        config: dict[str, Any] = {"manifest": manifest, "trusted_manifest": manifest,
                                  "audit_path": str(work / "lifecycle.jsonl"),
                                  "source": {"source_id": "x", "sample_ids": self.ids,
                                             **sidecar(work, "source-x.f64", self.x)}}
        if self.target is not None:
            config["targets"] = {"sample_ids": self.ids,
                                 **sidecar(work, "targets-y.f64", self.target.reshape(-1, 1))}
        paired = self.sources if sources is None else sources
        if paired:
            config["paired"] = {port: {"source_id": port, "sample_ids": list(source),
                                       **int64_sidecar(work, f"{port}.i64", list(source.values()))}
                                for port, source in paired.items()}
        return config

    def direct(self, ids: list[str]) -> list[dict[str, Any]]:
        """Direct Methods call on the rows of `ids` with exact int64 operands."""
        from n4m.roles import method_class

        inputs: dict[str, Any] = {role: np.asarray([self.sources[PAIRED_PORTS[role]][s] for s in ids], dtype=np.int64)
                                  for role in self.values}
        if self.target is not None:
            inputs["y"] = np.asarray([self.target[self.ids.index(s)] for s in ids], dtype=float)
        x = np.vstack([self.rows[sample] for sample in ids])
        return procedure_outputs(method_class(self.method)(**self.params).run(x, **inputs))


def int64_sidecar(directory: Path, name: str, values: list[int]) -> dict[str, Any]:
    payload = np.asarray(values, dtype="<i8").tobytes()
    (directory / name).write_bytes(payload)
    return {"encoding": "int64-le", "file": name, "shape": [len(values), 1],
            "sha256": hashlib.sha256(payload).hexdigest()}


class TargetScope(RoleScope):
    """The owner target profile, exposed to the archived and reversed REFIT batches."""

    def __init__(self, preview: Path, archive: str) -> None:
        super().__init__(preview, archive)
        self.blocked = None if self.auxiliary == ["target"] else "expected only one row-aligned target source"
        self.sources: dict = {}
        self.values: dict = {}
        self.translation = {self.target_field: "target:y"}

    def dsl(self, ids, controller=CONTROLLER, roles=None):
        return host_recipe(super().dsl(roles=roles, ids=ids), controller)

    def paired_inputs(self, ids, sources=None):
        return {}

    def host(self, sources=None):
        return self.python_host()

    def octave_config(self, manifest, work, sources=None):
        return super().octave_config(manifest, work)

    def r_config(self, manifest, work, sources=None):
        config = self.octave_config(manifest, work)
        for key in ("source", "targets"):
            config[key].update(config[key].pop("rows"))
        return config


def archive_scope(preview: Path, archive: str) -> PairedScope | TargetScope:
    method = archive.split("/", 1)[0]
    scope = TargetScope if method in TARGET_ARCHIVE_METHODS else PairedScope
    return scope(preview, archive)


class PythonRunner:
    """The reference in-process host; a new host object per run."""

    host = "python"
    controller_id = CONTROLLER

    def __init__(self, runtime: dict[str, str]) -> None:
        self.version = runtime["controller_version"]

    def run(self, scope: PairedScope, work: Path, call: Any, sources: Any = None) -> tuple[Any, list[str]]:
        host = scope.host(sources)
        out = call(host, host.artifact_callback)
        check(host.fit_calls == 0 and host.artifact_calls == [], "a chart run touched a model or artifact")
        return out, [t["phase"] for t in host.tasks]


class OctaveRunner:
    """A new live Octave procedure-profile process per run, on the same Methods library."""

    host = "octave"
    controller_id = CONTROLLERS["octave"]

    def __init__(self, runtime: dict[str, str]) -> None:
        self.version = runtime_version("octave", runtime)
        self.python_runtime = runtime
        self.runtimes: list[dict[str, Any]] = []

    def run(self, scope: PairedScope, work: Path, call: Any, sources: Any = None) -> tuple[Any, list[str]]:
        shutil.rmtree(work, ignore_errors=True)
        with HostWorker("octave", scope.octave_config(self.manifest, work, sources), work) as worker:
            runtime = worker.runtime
            check(runtime["controller_version"] == self.version
                  and runtime["library_sha256"] == self.python_runtime["library_sha256"]
                  and Path(runtime["library"]).resolve() == Path(self.python_runtime["library_path"]).resolve(),
                  f"octave loaded another Methods library: {runtime}")
            if not self.runtimes:
                self.runtimes.append(runtime)
            out = call(worker.operator, worker.artifact)
            check(worker.artifact_calls == [], "a chart run touched an artifact")
            return out, [t["phase"] for t in worker.calls]


class RRunner:
    """A new live R procedure-profile process per run, on the same Methods library."""

    host = "r"
    controller_id = CONTROLLERS["r"]
    # The R profile routes the target and the row-paired roles, never a reference population.
    routed_roles = frozenset({"y", "labels", "groups", "fold_ids"})

    def __init__(self, runtime: dict[str, str]) -> None:
        self.version = runtime_version("r", runtime)
        self.python_runtime = runtime
        self.runtimes: list[dict[str, Any]] = []

    def run(self, scope: PairedScope, work: Path, call: Any, sources: Any = None) -> tuple[Any, list[str]]:
        shutil.rmtree(work, ignore_errors=True)
        with HostWorker("r", scope.r_config(self.manifest, work, sources), work) as worker:
            runtime = worker.runtime
            check(runtime["controller_version"] == self.version
                  and runtime["library_sha256"] == self.python_runtime["library_sha256"]
                  and Path(runtime["library"]).resolve() == Path(self.python_runtime["library_path"]).resolve(),
                  f"R loaded another Methods library: {runtime}")
            if not self.runtimes:
                self.runtimes.append(runtime)
            out = call(worker.operator, worker.artifact)
            check(worker.artifact_calls == [], "a chart run touched an artifact")
            return out, [t["phase"] for t in worker.calls]


def binding(input_name: str, request_id: str, representation: str, envelope: dict[str, Any]) -> dict[str, Any]:
    return {
        "node_id": NODE, "input_name": input_name, "request_id": request_id,
        "schema_fingerprint": envelope["schema_fingerprint"],
        "plan_fingerprint": envelope["plan_fingerprint"],
        "relation_fingerprint": envelope["relation_fingerprint"],
        "output_representation": representation, "feature_set_id": input_name,
        "source_ids": [input_name], "require_relations": True,
    }


def capture(runner: Any, scope: PairedScope, dsl: dict[str, Any], manifests: list[dict[str, Any]],
            ids: list[str], paired: dict[str, Any], work: Path, sources: Any = None) -> dict[str, Any]:
    runner.manifest = manifests[0]

    def call(operator: Any, artifact: Any) -> dict[str, Any]:
        return json.loads(dag_ml.execute_phase_in_process(
            dsl, scope.envelope(ids), manifests, operator, "REFIT", training_sample_ids=ids,
            package_id=f"package:qualification.paired.{runner.host}.{case_token(scope.case)}",
            artifact_callback=artifact, procedure_references_json=paired))

    outcome, phases = runner.run(scope, work, call, sources)
    check(phases == ["REFIT"], "one fit-free REFIT chart task")
    return outcome


def compare_archived(scope: PairedScope, outputs: list[dict[str, Any]]) -> dict[str, Any]:
    """ABI 2.26 fields as expected measurements: bit equality or the largest deviation, by explicit name."""
    by_name = {o["name"]: o for o in outputs}
    names = FIELD_NAMES.get(scope.method, {})
    report: dict[str, Any] = {}
    for field, archived in scope.archived.items():
        output = by_name.get(names.get(field, field))
        if scope.method == "diagnostics.regression_scores" and field == "r_squared":
            value = math.ldexp(float(by_name["r2_significand"]["value"]), int(by_name["r2_exponent"]["value"]))
            output = {"kind": "scalar", "name": "r2_significand", "value": value}
        if scope.method == "diagnostics.regression_scores" and field == "status":
            output = {"kind": "scalar", "name": "status", "value": 0}
        if scope.method == "diagnostics.regression_metrics" and field in {"rpd", "rpiq"}:
            denominator = "sep" if field == "rpd" else "rmse"
            if by_name[denominator]["value"] == 0.0 and output["value"] in {"Infinity", -1.0}:
                # The archived diagnostic records an undefined ratio for a zero denominator.
                output = {**output, "value": "NaN"}
        if scope.method == "utilities.sweep" and field == "ridge_heldout_rmse":
            scores = by_name["candidate_scores"]
            check(scores["kind"] == "double_matrix" and scores["cols"] == 4
                  and all(row[1] == 0.0 for row in scores["values"]), "Sweep ridge columns")
            output = {"kind": "double_matrix", "name": "candidate_scores",
                      "values": [[row[3] for row in scores["values"]]]}
        if output is None:
            report[field] = {"status": "unmapped"}
            continue
        native, values = flat(output), archived["values"]
        if len(native) == len(values) and all(map(same_number, native, values)):
            report[field] = {"status": "bit_equal", "native_output": output["name"]}
        else:
            entry: dict[str, Any] = {"status": "differs", "native_output": output["name"],
                                     "native_len": len(native), "archived_len": len(values)}
            if len(native) == len(values) <= 4:
                entry.update(native=[repr(v) for v in native], archived=[repr(v) for v in values])
            report[field] = entry
    return report


def qualify_plan(scope: PairedScope, runner: Any, manifests_for: Any, args: argparse.Namespace, plan: str,
                 ids: list[str], python_results: dict[str, Any]) -> dict[str, Any]:
    key = f"{scope.case}--{plan}"
    dsl = scope.dsl(ids, runner.controller_id)
    manifests = manifests_for(dsl, runner)
    paired = scope.paired_inputs(ids)
    outcome = capture(runner, scope, dsl, manifests, ids, paired, args.work / runner.host / key)
    package, record = outcome["initial_full_refit_package"], outcome["procedure_record"]
    package_json, record_json = json.dumps(package), json.dumps(record)
    check(package["outputs"] == [] and package["artifacts"] == [] and package["raw_artifact_payloads"] == {}
          and package["data_identities"] == [], "procedure-only package publishes no fitted state")
    check(not (keys(package) & FITTED_KEYS) and not (keys(record) & FITTED_KEYS), "no fitted key")
    dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
    identities = {i["requirement_key"]: i for i in record["input_data_identities"]}
    for key, item in paired.items():
        check(identities[key]["data_content_fingerprint"] == item["envelope"]["data_content_fingerprint"],
              f"{key}: the input identity carries the paired int64 digest")
    references = record.get("procedure_references", [])
    check([r["requirement_key"] for r in references] == sorted(paired)
          and all(r["sample_ids"] == ids for r in references),
          "paired inputs recorded with the procedure rows")
    (result,) = record["procedure_results"]
    expected_roles = {role: ids for role in scope.roles}
    check(result["sample_ids"] == ids and result["params"] == scope.params and result["role_inputs"] == scope.roles
          and result["role_sample_ids"] == expected_roles, f"{scope.case}: result rows or roles differ")
    check(result_fingerprint(result) == result["result_fingerprint"], "result digest recomputed independently")
    direct = scope.direct(ids)
    check(json.dumps(result["outputs"]) == json.dumps(direct),
          f"{runner.host} {key}: differs from a direct Methods call")
    reference = python_results.get(key)
    if reference is not None:
        check(record["input_data_identities"] == reference["input_data_identities"]
              and result["result_fingerprint"] == reference["result_fingerprint"],
              f"{runner.host} {key}: identities or result differ from the Python reference host")
    bundle = args.evidence / runner.host / "bundles" / f"{scope.method}--{scope.case}--{plan}.zip"
    bundle.parent.mkdir(parents=True, exist_ok=True)
    write_bundle(bundle, {
        "procedure_record.json": record_json, "package.json": package_json,
        "recipe/dsl.json": json.dumps(dsl), "recipe/controller_manifests.json": json.dumps(manifests),
        "recipe/training_envelope.json": json.dumps(scope.envelope(ids)),
        "recipe/procedure_references.json": json.dumps(paired),
        "recipe/inputs.json": json.dumps({"preview": str(args.preview), "archive": scope.archive, "plan": plan,
                                          "host": runner.host,
                                          "container_sha256": scope.container_sha256,
                                          "translation": scope.translation}),
    })
    report = {
        "plan": plan, "rows": len(ids), "first_ids": ids[:2],
        "paired_int64_le_sha256": {role: int64_digest([scope.sources[PAIRED_PORTS[role]][s] for s in ids])
                                   for role in scope.values},
        "input_data_identities": record["input_data_identities"],
        "result_fingerprint": result["result_fingerprint"],
        "outputs": [(o["name"], o["kind"]) for o in result["outputs"]],
        "package_fingerprint": package["package_fingerprint"], "record_fingerprint": record["record_fingerprint"],
        "bundle": str(bundle.relative_to(args.evidence)), "bundle_sha256": sha256_file(bundle),
    }
    if plan == "archived":
        report["archived_abi_2_26_measurements"] = compare_archived(scope, result["outputs"])
    return report


def qualify_scope(scope: PairedScope, runner: Any, manifests_for: Any, args: argparse.Namespace,
                  python_results: dict[str, Any]) -> dict[str, Any]:
    values = {role: {"min": min(v), "max": max(v), "distinct": len(set(v))} for role, v in scope.values.items()}
    report: dict[str, Any] = {
        "method": scope.method, "archive": scope.archive, "container_sha256": scope.container_sha256,
        "rows": len(scope.ids), "width": int(scope.x.shape[1]), "translation": scope.translation,
        "params": scope.params, "role_inputs": scope.roles, "operands": values,
        "archived_runtime": {k: scope.archived_runtime.get(k) for k in ("methods_revision", "methods_version",
                                                                        "methods_abi", "sdk_version")},
        "plans": {},
    }
    for plan, ids in (("archived", scope.ids), ("reversed", scope.ids[::-1])):
        report["plans"][plan] = qualify_plan(scope, runner, manifests_for, args, plan, ids, python_results)
    return report


# --- Refusals -------------------------------------------------------------------------

def refusals(ari: PairedScope, runner: Any, manifests_for: Any, admitted: list[str],
             args: argparse.Namespace) -> dict[str, Any]:
    """Live refusals on the boundary-valued ARI scope (two partitions with int64 extremes).

    The DAG-ML refusals are host-independent and run with the Python host; each host runs its
    own missing-value refusal, and the Python host its binary64-value refusal."""
    ids = ari.ids
    dsl = ari.dsl(ids, runner.controller_id)
    manifests = manifests_for(dsl, runner)
    work = args.work / runner.host / "refusals"
    out: dict[str, Any] = {}
    gap = copy.deepcopy(ari.sources)
    gap["x_labels"].pop(ids[1])
    needle = {"python": "has no value for", "octave": "Unknown raw sample ID",
              "r": "No row-paired value for a procedure row"}[runner.host]
    out["host_value_missing_for_a_row"] = refused(
        lambda: capture(runner, ari, dsl, manifests, ids, ari.paired_inputs(ids), work / "gap", gap), needle)
    outcome = capture(runner, ari, dsl, manifests, ids, ari.paired_inputs(ids), work / "original")
    out.update(relabeled_refusal(ari, runner, dsl, manifests, outcome, work / "relabeled"))
    if runner.host != "python":
        return out
    reordered = ari.paired_inputs(ids)
    for item in reordered.values():
        item["sample_ids"] = ids[::-1]
    out["paired_rows_reordered"] = refused(lambda: capture(runner, ari, dsl, manifests, ids, reordered, work),
                                           "must hold exactly the REFIT procedure rows")
    partial = ari.paired_inputs(ids)
    for role, key in ((r, f"{NODE}.{PAIRED_PORTS[r]}") for r in ari.values):
        partial[key] = {"envelope": ari.paired_envelope(role, ids[:-1]), "sample_ids": ids[:-1]}
    out["paired_rows_missing_one"] = refused(lambda: capture(runner, ari, dsl, manifests, ids, partial, work),
                                             "must hold exactly the REFIT procedure rows")
    unsupplied = ari.paired_inputs(ids)
    unsupplied.pop(f"{NODE}.x_groups")
    out["paired_input_unsupplied"] = refused(lambda: capture(runner, ari, dsl, manifests, ids, unsupplied, work),
                                             "is not supplied")
    as_double = copy.deepcopy(ari.sources)
    as_double["x_labels"] = {s: float(v) for s, v in as_double["x_labels"].items()}
    out["host_binary64_source_value"] = refused(
        lambda: capture(runner, ari, dsl, manifests, ids, ari.paired_inputs(ids), work, as_double),
        "must be signed int64 integers")
    x_only = role_manifests(dsl, runner.controller_id, runner.version, admitted, None)
    out["paired_role_not_admitted_by_host_manifest"] = refused(
        lambda: capture(runner, ari, dsl, x_only, ids, ari.paired_inputs(ids), work), "not admitted with input roles")
    # PREDICT replay of the paired package on another cohort is refused before dispatch.
    package_json = json.dumps(outcome["initial_full_refit_package"])
    other = [f"{ari.case}-predict-{i}" for i in range(1, 3)]
    cohort = dag_ml.attach_predict_cohort_to_envelope(ari.envelope(ids), {
        "role": "inference", "relations": relations(other), "target_names": ["y"],
        "data_content_fingerprint": "0" * 64, "target_content_fingerprint": None}).to_dict()
    replay_host = ari.host()
    out["predict_replay_of_paired_values"] = refused(
        lambda: dag_ml.replay_initial_full_refit_in_process(
            package_json, cohort, replay_host, {}, [o["output_id"] for o in
                                                   outcome["initial_full_refit_package"]["procedure_outputs"]],
            f"run:qualification.paired.{case_token(ari.case)}.predict",
            artifact_callback=replay_host.artifact_callback,
            procedure_references={k: v["envelope"] for k, v in ari.paired_inputs(ids).items()}),
        "holds values of the REFIT rows only")
    check(replay_host.tasks == [], "the refused PREDICT dispatched no task")
    return out


def relabeled_refusal(ari: PairedScope, runner: Any, dsl: dict[str, Any], manifests: list[dict[str, Any]],
                      outcome: dict[str, Any], work: Path) -> dict[str, Any]:
    """Changed paired values with a bit-identical result are refused as an exact reproduction (any host)."""
    ids, out = ari.ids, {}
    # Relabeled partitions: a bijective relabeling of both partitions keeps the Rand index bit-identical,
    # yet the exact reproduction is refused by the paired input identities. Only the paired content
    # identities change: the recipe (bindings, plan fingerprint) is the same.
    relabel = {value: index for index, value in enumerate(sorted(set(ari.values["labels"])), start=1)}
    regroup = {value: -index for index, value in enumerate(sorted(set(ari.values["groups"])), start=1)}
    relabeled = {"x_labels": {s: relabel[v] for s, v in ari.sources["x_labels"].items()},
                 "x_groups": {s: regroup[v] for s, v in ari.sources["x_groups"].items()}}
    changed = capture(runner, ari, dsl, manifests, ids, ari.paired_inputs(ids, relabeled), work, relabeled)
    original_record = outcome["procedure_record"]
    changed_record = changed["procedure_record"]
    check(changed_record["procedure_results"][0]["outputs"] == original_record["procedure_results"][0]["outputs"],
          "the relabeled partitions give bit-identical outputs")
    out["reproduction_with_relabeled_partitions"] = refused(
        lambda: dag_ml.validate_initial_full_refit_procedure_record_json(
            json.dumps(original_record), json.dumps(outcome["initial_full_refit_package"]),
            json.dumps(changed_record)),
        "uses different training rows or data")
    out["relabeled_outputs_bit_identical"] = True
    return out


def x_only_chart(scope: PairedScope, runner: Any, manifests_for: Any, args: argparse.Namespace) -> dict[str, Any]:
    """An earlier X-only chart (no role input, no paired port) still runs unchanged on the host."""
    ids = scope.ids
    dsl = scope.dsl(ids, runner.controller_id, roles={})
    (procedure,) = dsl["steps"][0]["terminal_procedures"]
    procedure.update(operator=X_ONLY_OPERATOR, params={"probabilities": [0.25, 0.5, 0.75]})
    procedure.pop("role_inputs")
    manifests = manifests_for(dsl, runner)
    check(X_ONLY_OPERATOR in manifests[0]["terminal_procedures"], "the X-only procedure is admitted")
    outcome = capture(runner, scope, dsl, manifests, ids, {}, args.work / runner.host / "x-only", {})
    record = outcome["procedure_record"]
    dag_ml.validate_initial_full_refit_procedure_record_json(
        json.dumps(record), json.dumps(outcome["initial_full_refit_package"]))
    (result,) = record["procedure_results"]
    # Older bytes: no empty role field is serialized in the record, its result or the package.
    check("procedure_references" not in record and "procedure_references" not in outcome["initial_full_refit_package"]
          and "role_sample_ids" not in result and "role_inputs" not in result, "an X-only chart records no role")
    return {"operator": X_ONLY_OPERATOR, "rows": len(ids), "result_fingerprint": result["result_fingerprint"],
            "input_data_identities": record["input_data_identities"]}


# --- Fresh-process mode -----------------------------------------------------------------

def make_runner(host: str, runtime: dict[str, str]) -> Any:
    return {"python": PythonRunner, "octave": OctaveRunner, "r": RRunner}[host](runtime)


def mode_fresh(args: argparse.Namespace, out: dict[str, Any]) -> None:
    runtime = MethodsProcedureHost(CONTROLLER, {}).runtime
    runner = make_runner(args.host, runtime)
    for bundle_path in sorted((args.evidence / args.host / "bundles").glob("*.zip")):
        with zipfile.ZipFile(bundle_path) as bundle:
            read = lambda name: bundle.read(name).decode()  # noqa: E731
            record_json, package_json = read("procedure_record.json"), read("package.json")
            dsl, manifests = json.loads(read("recipe/dsl.json")), json.loads(read("recipe/controller_manifests.json"))
            envelope = json.loads(read("recipe/training_envelope.json"))
            paired = json.loads(read("recipe/procedure_references.json"))
            inputs = json.loads(read("recipe/inputs.json"))
        scope = archive_scope(Path(inputs["preview"]), inputs["archive"])
        ids = json.loads(record_json)["training_sample_ids"]
        check(scope.container_sha256 == inputs["container_sha256"] and envelope == scope.envelope(ids)
              and paired == scope.paired_inputs(ids) and inputs["host"] == args.host,
              "stored inputs differ from the archived input identity")
        check(manifests[0]["controller_version"] == runner.version, "this process loaded another Methods runtime")
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json)
        fresh = capture(runner, scope, dsl, manifests, ids, paired, args.work / "fresh" / args.host / bundle_path.stem)
        fresh_json = json.dumps(fresh["procedure_record"])
        dag_ml.validate_initial_full_refit_procedure_record_json(record_json, package_json, fresh_json)
        out.setdefault("scopes", {})[bundle_path.stem] = {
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

    def manifests_for(dsl: dict[str, Any], runner: Any) -> list[dict[str, Any]]:
        routed = getattr(runner, "routed_roles", None)
        host_roles = roles if routed is None else {op: r for op, r in roles.items() if set(r) <= routed}
        return role_manifests(dsl, runner.controller_id, runner.version, admitted, host_roles)

    inventory = json.loads(args.inventory.read_text())
    rows = [r for r in inventory["rows"] if r["method"] in ARCHIVE_METHODS]
    scopes, blocked = [], {}
    for row in rows:
        scope = archive_scope(args.preview, row["archive"])
        operator = f"n4m:{scope.method}"
        if scope.blocked:
            blocked[row["archive"]] = scope.blocked
        elif operator not in roles or set(scope.roles) - set(roles[operator]):
            blocked[row["archive"]] = f"the host does not admit {sorted(scope.roles)} for {operator}"
        else:
            scopes.append(scope)
    extension = next(Path(dag_ml.__file__).parent.glob("_dag_ml*.so"))
    evidence: dict[str, Any] = {
        "methods_runtime": runtime, "dag_ml": {"module": dag_ml.__file__, "extension": str(extension),
                                               "extension_sha256": sha256_file(extension)},
        "inventory": {"path": str(args.inventory), "sha256": sha256_file(args.inventory), "scopes": len(rows)},
        "preview": str(args.preview), "archive_translation": ARCHIVE_ROLES, "archived_field_names": FIELD_NAMES,
        "admitted_procedure_roles": {k: v for k, v in roles.items() if k[len("n4m:"):] in ARCHIVE_METHODS},
        "derived_procedure_roles": {k: v for k, v in derived.items() if k[len("n4m:"):] in ARCHIVE_METHODS},
        "runnable": [s.archive for s in scopes], "blocked": blocked, "hosts": {},
    }
    ari = next(s for s in scopes if s.case == "adjusted_rand_index-crossing")
    python_results: dict[str, Any] = {}
    python_x_only: dict[str, Any] | None = None
    check(args.hosts.split(",")[0] == "python", "the Python reference host runs first")
    for host in args.hosts.split(","):
        runner = make_runner(host, runtime)
        report: dict[str, Any] = {"controller_id": runner.controller_id, "controller_version": runner.version,
                                  "scopes": {}}
        for scope in scopes:
            report["scopes"][scope.case] = qualify_scope(scope, runner, manifests_for, args, python_results)
        if host == "python":
            python_results = {f"{case}--{plan}": item for case, scope_report in report["scopes"].items()
                              for plan, item in scope_report["plans"].items()}
        report["refusals"] = refusals(ari, runner, manifests_for, admitted, args)
        report["x_only_chart"] = x_only_chart(ari, runner, manifests_for, args)
        if host == "python":
            python_x_only = report["x_only_chart"]
        check(report["x_only_chart"] == python_x_only, f"{host}: the X-only chart differs from the Python host")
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
            case, plan = key.split("--", 1)[1].rsplit("--", 1)
            check(item["reproduced_equals_archived"]
                  and item["result_fingerprints"] == [report["scopes"][case]["plans"][plan]["result_fingerprint"]],
                  f"{host} {key}: cold re-execution changed the result")
        out_path.write_text(json.dumps(fresh, indent=2, sort_keys=True))
        report["fresh"] = {"path": f"{host}/fresh.json", "reproduced": len(fresh["scopes"])}
        evidence["hosts"][host] = report
    (args.evidence / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True))
    files = sorted(p for p in args.evidence.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (args.evidence / "SHA256SUMS").write_text(
        "".join(f"{sha256_file(p)}  {p.relative_to(args.evidence)}\n" for p in files))
    print(json.dumps({host: {"scopes": len(r["scopes"]), "plans": 2 * len(r["scopes"]),
                             "fresh_reproduced": r["fresh"]["reproduced"], "refusals": sorted(r["refusals"])}
                      for host, r in evidence["hosts"].items()} | {"blocked": blocked}, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--expect-lib-sha256")
    parser.add_argument("--hosts", default="python,octave")
    parser.add_argument("--host", choices=["python", "octave", "r"])
    parser.add_argument("--mode", choices=["qualify", "fresh"], default="qualify")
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
