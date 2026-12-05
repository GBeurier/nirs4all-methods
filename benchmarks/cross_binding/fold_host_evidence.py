# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""What a sealed Core Rust or GNU Octave DAG-ML fold run must show beyond the folds it signed.

Both hosts run the Methods splitter inside their own SDK pipeline (Core Rust ``nirs4all::methods_split::run`` in its
linked and dynamic libn4m modes, GNU Octave through ``dag-ml-cli``): DAG-ML signs the Methods folds as a precomputed
fold set, schedules FIT_CV or the single holdout bank, refits on the training rows and predicts the held-out rows.
Each host seals one results-only archive per case under the wire of its owner. The archive is read unchanged. This
module audits it against the staged owner Python SDK run of the same case: the Methods build and library, the exact
recipe and execution identity, the fit cohort, the ordered fold outputs, the leakage audit and the completeness of the
recorded held-out evidence.

Only the folds are compared with the owner, in order. The learner statistics and predictions of a route are recorded,
not compared: two routes that sign equal folds do not thereby predict the same values.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass

from benchmarks.cross_binding.pipeline_qualification import (
    CORE_FOLD_WIRE,
    DAG_FOLD_WIRE,
)

HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")
LEARNER_SEED = 91
RUST_WORKFLOW = "core_rust_methods_split_pipeline"
OCTAVE_WORKFLOWS = {"cv": "dag_cv_refit_predict", "holdout": "dag_single_holdout_refit_predict"}
OCTAVE_OPERATOR = "dagml octave_methods_fold_set -> n4m.procedure"
PORTABLE_BUILD = "blas=0;openmp=0;cuda=0"
# Splitters whose folds must validate every sample exactly once; the others are one holdout.
FOLD_METHODS = {"spxy_fold", "spxy_g_fold", "binned_strat_group_kfold"}


@dataclass(frozen=True)
class FoldHost:
    """One SDK fold route: the run ID (the archive's file stem), its owner wire and its release-matrix binding."""

    route: str
    language: str
    wire: str
    binding: str
    linkage: str | None = None


HOSTS = {host.route: host for host in (
    FoldHost("rust-core-linked-fold-sdk", "rust", CORE_FOLD_WIRE, "rust_linked", "linked"),
    FoldHost("rust-core-dynamic-fold-sdk", "rust", CORE_FOLD_WIRE, "rust_dynamic", "dynamic"),
    FoldHost("octave-dag-fold-sdk", "octave", DAG_FOLD_WIRE, "octave"),
)}


def leakage_audit(method: str, inputs: dict, outputs: list[dict]) -> dict:
    """Check that every fold partitions the cohort and no group crosses it."""
    fit = inputs["fit"]
    ids = fit["sample_ids"]
    group_of = dict(zip(ids, fit.get("groups", ids), strict=True))
    validated = dict.fromkeys(ids, 0)
    sample_leaks = group_leaks = 0
    for output in outputs:
        if output["sample_ids"] != ids or len(output["values"]) != len(ids):
            raise ValueError("A fold does not report the ordered fit cohort")
        train = {s for s, rank in zip(ids, output["values"], strict=True) if rank > 0}
        test = {s for s, rank in zip(ids, output["values"], strict=True) if rank < 0}
        sample_leaks += len(ids) - len(train) - len(test) + len(train & test)
        group_leaks += len({group_of[s] for s in train} & {group_of[s] for s in test})
        for sample in test:
            validated[sample] += 1
    coverage = (
        all(count == 1 for count in validated.values())
        if method in FOLD_METHODS
        else len(outputs) == 1 and all(count <= 1 for count in validated.values())
    )
    return {
        "folds": len(outputs),
        "sample_leaks": sample_leaks,
        "group_leaks": group_leaks,
        "grouped": "groups" in fit,
        "validation_coverage": coverage,
        "passed": sample_leaks == 0 and group_leaks == 0 and coverage,
    }


def validation_ids(output: dict) -> list[str]:
    """The validation samples of a signed-rank fold in rank order (-1, -2, ...)."""
    held = sorted((rank, sample) for sample, rank in zip(output["sample_ids"], output["values"], strict=True) if rank < 0)
    return [sample for _, sample in reversed(held)]


def _held_out(need, host: FoldHost, metrics: dict, outputs: list[dict], folds: int) -> int:
    """The recorded held-out evidence must cover every fold with the fold's own validation rows."""
    held = metrics.get("held_out")
    need(isinstance(held, dict) and held.get("selection_metric") == "rmse", "no held-out evidence is recorded")
    counts = [len(validation_ids(output)) for output in outputs]
    if host.language == "octave":
        entries = held.get("fold_scores")
    elif folds > 1:
        entries = held.get("reports")
    else:
        # A multi-target holdout records no single report: it holds one report per target, all of the one validation fold.
        entries = [held["report"]] if isinstance(held.get("report"), dict) else held.get("target_reports")
    need(isinstance(entries, list) and entries and all(isinstance(entry, dict) for entry in entries),
         "the held-out scores are missing")
    if host.language == "rust" and folds == 1:
        targets = (held.get("predictions") or {}).get("target_names")
        need(targets and [entry.get("target_names") for entry in entries] == [[name] for name in targets],
             "the held-out scores do not cover each target of the predictions")
    rows: dict[int, set] = defaultdict(set)
    for entry in entries:
        match = re.fullmatch(r"n4m\.fold\.(\d+)", str(entry.get("fold_id")))
        if match:
            rows[int(match[1])].add(entry.get("row_count"))
    need(set(rows) == set(range(folds)) and all(rows[index] == {counts[index]} for index in rows),
         "the held-out scores do not cover each fold's validation rows")
    if host.language == "octave":
        predictions = {entry.get("fold_id"): entry for entry in held.get("validation_predictions") or ()}
    elif folds == 1:
        predictions = {"n4m.fold.0": held.get("predictions")}
    else:
        predictions = {}
    for fold_id, entry in predictions.items():
        index = int(fold_id.rsplit(".", 1)[1]) if re.fullmatch(r"n4m\.fold\.\d+", str(fold_id)) else folds
        need(index < folds and isinstance(entry, dict) and entry.get("sample_ids") == validation_ids(outputs[index]),
             "the held-out predictions are not the fold's validation rows in rank order")
    return sum(counts)


def _rust(need, host: FoldHost, record: dict, owner: dict, step: dict, folds: int) -> None:
    runtime, recipe = record["run"]["runtime"], record["recipe"]
    node = recipe["pipeline"][0]
    attestation = runtime.get("attestation") or {}
    owner_runtime = owner["run"]["runtime"]
    need(runtime.get("sdk") == "nirs4all-core-rust" and runtime.get("language") == "Rust"
         and runtime.get("entrypoint") == node.get("operator") == "nirs4all::methods_split::run",
         "the run is not the Core Rust methods_split route")
    need(node.get("host") == "nirs4all-core-rust" and node.get("workflow") == RUST_WORKFLOW,
         "the recipe is not the Core Rust methods_split workflow")
    need({runtime.get("methods_runtime_linkage"), node.get("methods_runtime_linkage"), attestation.get("linkage")}
         == {host.linkage}, f"the run does not record the {host.linkage} Methods runtime in recipe, runtime and attestation")
    path = attestation.get("library_path")
    mapped_before, mapped_after = runtime.get("mapped_libn4m_before_first_call"), runtime.get("mapped_libn4m_after")
    need(isinstance(path, str) and path and mapped_after == [path]
         and mapped_before == ([path] if host.linkage == "linked" else []),
         f"the mapped libn4m does not show a {host.linkage} Methods runtime")
    need(attestation.get("source_library_path") == runtime.get("requested_library"), "the requested library differs from the attested one")
    need(HEX64.fullmatch(str(runtime.get("native_library_sha256")))
         and runtime["native_library_sha256"] == attestation.get("library_sha256") == owner_runtime["native_library_sha256"],
         "the Methods library differs from the owner's")
    need(attestation.get("git_revision") == runtime.get("library_revision") == owner_runtime["library_revision"]
         and attestation.get("version") == runtime.get("methods_version") == owner_runtime["methods_version"]
         and attestation.get("abi_version") == owner_runtime["abi_version"],
         "the Methods revision, version or ABI differs from the owner's")
    need(PORTABLE_BUILD in str(attestation.get("build_info")), "the Methods library is not the portable build")
    need(HEX40.fullmatch(str(runtime.get("core_git_commit"))) and runtime.get("core_source_dirty") in ("0", 0, False)
         and HEX64.fullmatch(str(runtime.get("harness_source_sha256"))), "the Core Rust source is not an exact clean commit")
    need(isinstance(runtime.get("elapsed_ms"), (int, float)) and math.isfinite(runtime["elapsed_ms"]), "no execution time is recorded")
    learner = node.get("learner") or {}
    candidates = (learner.get("pipeline") or {}).get("candidates") or ()
    need(learner.get("seed") == LEARNER_SEED and (len(candidates) > 1) == (folds > 1) and candidates,
         "the learner is not the fixed-seed route of the fold design")
    observed = runtime.get("observations") or {}
    method_id = f"splitters.{step['method']}"
    abi = ".".join(map(str, owner_runtime["abi_version"]))
    need(observed.get("profile") == ("cv_select_refit" if folds > 1 else "single_holdout_refit")
         and observed.get("fold_set_id") == f"folds:n4m:{method_id}"
         and observed.get("signed_splitter") == {"method_id": method_id, "params": step["params"], "methods_abi": abi}
         and observed.get("leakage_audit") == runtime.get("leakage_audit"),
         "the observations do not describe this fold design")
    flags = (("fit_cv_scopes_equal_fold_train", "refit_scope_equals_fit_cohort", "held_out_rows_in_no_fit_scope")
             if folds > 1 else ("refit_training_ids_equal_fold_train",))
    need(all(observed.get(flag) is True for flag in flags)
         and (folds > 1 or (observed.get("refit_contains_held_out_rows") is False
                            and observed.get("refit_contains_archived_evaluate_rows") is False
                            and observed.get("bank_status") == "selected")),
         "the fit scopes recorded by the run leak or are not the fold's training rows")


def _octave(need, host: FoldHost, record: dict, owner: dict, step: dict, folds: int, dataset: dict) -> None:
    runtime, recipe = record["run"]["runtime"], record["recipe"]
    node = recipe["pipeline"][0]
    owner_runtime = owner["run"]["runtime"]
    need(runtime.get("sdk") == "dag-ml-octave" and runtime.get("language") == "GNU Octave"
         and runtime.get("entrypoint") == "octave_fold_dag"
         and re.match(r"GNU Octave, version \d", str(runtime.get("octave_version"))),
         "the run is not the GNU Octave DAG-ML fold route")
    need(HEX40.fullmatch(str(runtime.get("dag_source_commit"))) and runtime.get("dag_source_dirty") is False
         and str(runtime.get("dag_cli_version", "")).startswith("dag-ml-cli "),
         "the DAG-ML source is not an exact clean commit")
    digests = ("dag_cli_sha256", "dag_ml_extension_sha256", "core_cli_sha256", "procedure_mex_sha256",
               "role_pipeline_mex_sha256", "dag_octave_adapter_sha256", "dag_octave_fold_set_adapter_sha256",
               "dag_octave_helper_sha256", "lane_driver_sha256", "lane_octave_script_sha256")
    binding = runtime.get("dag_octave_binding")
    need(all(HEX64.fullmatch(str(runtime.get(name))) for name in digests) and isinstance(binding, dict) and binding
         and all(HEX64.fullmatch(str(value)) for value in binding.values()),
         "the Octave and DAG-ML executables are not identified by sha256")
    need(runtime.get("native_library_sha256") == owner_runtime["native_library_sha256"]
         and runtime.get("methods_revision") == owner_runtime["library_revision"]
         and runtime.get("methods_version") == owner_runtime["methods_version"]
         and runtime.get("abi_version") == owner_runtime["abi_version"],
         "the Methods library, revision or ABI differs from the owner's")
    need(isinstance(runtime.get("elapsed_ms"), (int, float)) and math.isfinite(runtime["elapsed_ms"])
         and runtime.get("seed") == LEARNER_SEED, "no execution time or seed is recorded")
    method_id = f"splitters.{step['method']}"
    workflow = OCTAVE_WORKFLOWS["cv" if folds > 1 else "holdout"]
    need(node.get("host") == "dagml-octave" and node.get("operator") == OCTAVE_OPERATOR
         and node.get("workflow") == workflow and node.get("method_id") == method_id,
         "the recipe is not the Octave DAG-ML workflow of the fold design")
    learner = node.get("learner") or {}
    need(learner.get("root_seed") == LEARNER_SEED and learner.get("candidates") == 1
         and (learner.get("operator") or {}).get("type") == "N4mRolePipeline",
         "the learner is not the fixed-seed route of the fold design")
    need(node.get("source_case") == {"owner_archive_sha256": owner["sha256"], "dataset_sha256": record["datasetSha256"]},
         "the recipe names another source archive or dataset than the staged owner's")
    observed = runtime.get("observations") or {}
    inputs = observed.get("methods_inputs_passed") or {}
    expected = ("dag_executed_methods_fold_set", "fold_set_in_native_methods_order", "fold_fit_rows_are_fold_train_rows",
                "refit_training_ids_equal_dag_training_cohort", "refit_rows_in_order",
                "cold_predict_rows_are_held_out_rows_by_id", "cold_predict_never_fits")
    need(observed.get("fold_set_id") == f"folds:n4m:{method_id}" and observed.get("split_kind") == "precomputed"
         and observed.get("producer") == "n4m" and observed.get("methods_package_version") == owner_runtime["methods_version"]
         and all(observed.get(flag) is True for flag in expected) and observed.get("refit_contains_held_out_rows") is False
         and inputs.get("groups") == ("groups" in dataset["fit"]),
         "the observations do not describe a DAG-executed Methods fold set")
    if folds > 1:
        cv = observed.get("dag_cv") or {}
        need(cv.get("fit_cv_result_count") == folds and cv.get("refit_result_count") == 1,
             "DAG-ML did not run one FIT_CV result per fold and one refit")


def verify_fold_host(label: str, host: FoldHost, row: dict, record: dict, owner: dict, method: str) -> dict:
    """Audit one sealed host run against the staged owner run of its case; return the facts it established."""

    def need(condition, message: str) -> None:
        if not condition:
            raise ValueError(f"{label}/{host.route}: {message}")

    runtime, recipe = record["run"]["runtime"], record["recipe"]
    step = owner["recipe"]["pipeline"][0]
    dataset = owner["dataset"]
    ids = dataset["fit"]["sample_ids"]
    need(row.get("wire") == host.wire and record.get("wire") == host.wire, f"the archive is not sealed under the {host.wire} wire")
    need(row.get("role") == "binding" and record["run"]["role"] == "binding" and row.get("mode") == "in-n4a",
         "a host fold route is a binding SDK run")
    need(row.get("sourceArchiveSha256") == owner["sha256"], "the receipt names another source archive than the staged owner's")
    need(record["datasetSha256"] == owner["datasetSha256"] and record["dataset"] == dataset,
         "the archive holds another dataset than the owner's")
    need(recipe.get("language") == host.language and recipe.get("comparison_scope") == owner["recipe"].get("comparison_scope")
         and recipe.get("profile") == owner["recipe"].get("profile"), "the recipe is not the matched fold profile")
    node = recipe["pipeline"][0]
    need(node.get("kind") == "splitter" and node.get("method") == step["method"] and node.get("params") == step["params"],
         "the recipe does not split with the owner's method and parameters")
    outputs, owner_outputs = record["result"]["outputs"], owner["result"]["outputs"]
    folds = len(owner_outputs)
    need(len(outputs) == folds and [output["name"] for output in outputs] == [output["name"] for output in owner_outputs],
         "the fold outputs are incomplete or renamed")
    need(all(output["input_partition"] == "fit" and output["sample_ids"] == ids and len(output["values"]) == len(ids)
             and all(type(rank) is int and rank != 0 for rank in output["values"]) for output in outputs),
         "a fold does not rank every fit sample in the owner's cohort order")
    audit = leakage_audit(method.removeprefix("splitters."), dataset, outputs)
    need(audit == runtime.get("leakage_audit") and audit["passed"], "the recorded leakage audit differs from the folds or fails")
    if host.language == "rust":
        _rust(need, host, record, owner, step, folds)
    else:
        _octave(need, host, record, owner, step, folds, dataset)
    held_out_rows = _held_out(need, host, record["result"].get("metrics") or {}, outputs, folds)
    return {"route": host.route, "folds": folds, "held_out_rows": held_out_rows, "leakage_audit": audit}
