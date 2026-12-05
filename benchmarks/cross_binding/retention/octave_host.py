# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Calibration retention through the DAG-ML Octave Methods controller.

One case JSON written by ``run_retention_hosts.py`` is REFIT by DAG-ML (a
packaged ``execute_phase_in_process`` REFIT) as one ``N4mRolePipeline`` model
node holding exactly the recipe of the case. For a retention recipe (sample
filters only) the owner adapter fits the filters, returns no prediction and
publishes the Methods ``RolePipeline.fitKeepMask`` (ABI 2.27) of that fit on
the DAG fit sample IDs through the typed data port ``calibration_keep_mask``;
its lifecycle audit records the ordered retained IDs. Missing values reach
Methods unchanged. The ``with-model`` control adds a Ridge in the case recipe;
nothing is added here. Physical source and target rows arrive in reversed
order; the adapter aligns them by sample ID.

usage (DAG worktree and dag_ml on PYTHONPATH, DAG_ML_OCTAVE,
DAG_ML_OCTAVE_METHODS_PATH and DAG_ML_SOURCE set)::

    python octave_host.py CASE_JSON WORK_DIR
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import dag_ml
from scripts.qualify_multimodal_methods_hpo_octave import (
    OctaveWorker,
    audit,
    prepare_octave,
)


def _dag_test_module():
    """The DAG owner test module that builds one materialized model node (``dag_phase_inputs``).

    Loaded by path: an installed distribution may own the top-level name ``tests``.
    """
    source = Path(os.environ["DAG_ML_SOURCE"]) / "tests" / "test_octave_methods_role_adapter.py"
    spec = importlib.util.spec_from_file_location("dag_octave_role_adapter_tests", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


dag_phase_inputs = _dag_test_module().dag_phase_inputs

PORT = "calibration_keep_mask"
NODE, SOURCE = "model:retention.v1", "sensor:retention.v1"


def finite_or_none(rows):
    """Rows for content fingerprints, which are strict JSON: a missing value is null."""
    return [[None if isinstance(v, float) and math.isnan(v) else v for v in row] for row in rows]


def main(case_path: str, work: str) -> None:
    raw = Path(case_path).read_bytes()
    case = json.loads(raw)
    fit, evaluate = case["fit"], case["evaluate"]
    nan = float("nan")
    fit_rows = [[nan if v is None else float(v) for v in row] for row in fit["x"]]
    query_rows = [[nan if v is None else float(v) for v in row] for row in evaluate["x"]]
    fit_ids, query_ids = list(fit["sample_ids"]), list(evaluate["sample_ids"])
    names = [f"column:{i}" for i in range(len(fit_rows[0]))]
    steps = [{"methodId": token["class"].removeprefix("n4m:"), "params": token.get("params", {})}
             for token in case["steps"]]
    operator = {"type": "N4mRolePipeline", "steps": steps}
    dsl, envelope, _ = dag_phase_inputs(
        dag_ml, NODE, SOURCE, names, fit_ids, finite_or_none(fit_rows), fit["y"],
        query_ids, finite_or_none(query_rows))
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": PORT, "representation": "tabular_numeric"}]
    missing = any(math.isnan(v) for row in fit_rows for v in row)
    prepared = prepare_octave(
        Path(os.environ["DAG_ML_OCTAVE"]), Path(work), "retention-refit",
        {SOURCE: {"sample_ids": fit_ids[::-1], "rows": fit_rows[::-1], "feature_names": names}},
        {NODE: operator}, {"sample_ids": fit_ids[::-1], "values": fit["y"][::-1]},
        data_output_port=PORT, allow_missing_features=missing)
    with OctaveWorker(prepared) as worker:
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [prepared["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id="package:octave-retention",
            artifact_callback=worker.artifact))
        (typed,) = result["data_outputs"]
        mask = worker.data_output(typed)
        worker.release_data(typed["handle"])
    if typed["output"]["phase"] != "REFIT" or typed["output"]["port_name"] != PORT:
        raise AssertionError("the typed output is not the REFIT calibration keep mask")
    kept = {sid: row[0] for sid, row in zip(mask["sample_ids"], mask["values"], strict=True)}
    if sorted(kept) != sorted(fit_ids) or not set(kept.values()) <= {0.0, 1.0}:
        raise AssertionError("the keep mask must hold one 0/1 flag per fit sample ID")
    values = [kept[sid] == 1.0 for sid in fit_ids]
    retained = [s for s, k in zip(fit_ids, values, strict=True) if k]
    (published,) = [row for row in audit(prepared) if row["operation"] == "data_output"]
    if published["retained_sample_ids"] != [s for s in mask["sample_ids"] if kept[s] == 1.0]:
        raise AssertionError("the audited retained IDs differ from the published keep mask")
    package = result["initial_full_refit_package"]
    node_results = result["node_results"]
    node_results = node_results if isinstance(node_results, list) else list(node_results.values())
    retention = all(step["methodId"].startswith("filters.") for step in steps)
    if retention and any(entry.get("predictions") for entry in node_results):
        raise AssertionError("a retention recipe returned predictions")
    print(json.dumps({
        "output": {"name": "calibration-keep-mask", "input_partition": "fit", "sample_ids": fit_ids,
                   "values": values, "retained_ids": retained},
        "case_sha256": hashlib.sha256(raw).hexdigest(),
        "api": "dag_ml.execute_phase_in_process packaged REFIT, Octave N4mRolePipeline data port "
               f"{PORT} (n4m.RolePipeline.fitKeepMask)",
        "recipe": steps,
        "physical_order": "source and target rows reversed; aligned by sample ID",
        "runtime": {"dag_ml": getattr(dag_ml, "__version__", None),
                    "octave": os.environ["DAG_ML_OCTAVE"],
                    "methods_octave": os.environ["DAG_ML_OCTAVE_METHODS_PATH"],
                    "dag_source": os.environ["DAG_ML_SOURCE"],
                    "missing_values_reach_methods": missing,
                    "audited_retained_ids_in_dag_order": published["retained_sample_ids"],
                    "package_fingerprint": package.get("package_fingerprint"),
                    "package_artifacts": len(package.get("artifacts", [])),
                    "controller_config_sha256": hashlib.sha256(
                        Path(prepared["config"]).read_bytes()).hexdigest()},
    }))


if __name__ == "__main__":
    main(*sys.argv[1:])
