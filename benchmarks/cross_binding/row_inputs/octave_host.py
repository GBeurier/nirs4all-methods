# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Row inputs and component scores through the DAG-ML Octave Methods controller.

One case JSON written by ``run_row_input_hosts.py`` is REFIT by DAG-ML as one
``N4mRolePipeline`` model node ``[transform, terminal Ridge]`` on the fit rows in
a GNU Octave worker, as a packaged initial full refit. The package is then
replayed on the evaluate rows in a fresh, target-free worker
(``replay_initial_full_refit_in_process``). The node selects a typed data port:
the adapter returns the Methods transform output of the replayed rows. For EPO
both workers receive the measured D as the row input ``external_parameter``
keyed by sample ID (Methods ABI 2.28, ``RolePipeline.transformWithInputs``):
the fit gets its fitting rows' D, the replay its evaluate rows' D.

The spectra axis is the one Methods states for the output columns (adapter
``feature_axis``, declared unit, no axis fit input). Component scores have no
spectral axis: their columns are numbered from 1 in the Methods output order.
The Ridge target is the archived fit index (bookkeeping): it never reaches the
transform.

usage (DAG worktree and dag_ml on PYTHONPATH, DAG_ML_OCTAVE and
DAG_ML_OCTAVE_METHODS_PATH set)::

    python octave_host.py CASE_JSON WORK_DIR
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import dag_ml
from scripts.qualify_multimodal_methods_hpo_octave import OctaveWorker, prepare_octave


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

PORT = "x_transformed"
NODE, SOURCE = "model:row-inputs.v1", "sensor:row-inputs.v1"


def main(case_path: str, work: str) -> None:
    raw = Path(case_path).read_bytes()
    case = json.loads(raw)
    fit, evaluate = case["fit"], case["evaluate"]
    fit_ids, query_ids = list(fit["sample_ids"]), list(evaluate["sample_ids"])
    names = [f"column:{i}" for i in range(len(fit["x"][0]))]
    steps = [{"methodId": token["class"].removeprefix("n4m:"), "params": token.get("params", {})}
             for token in case["steps"]]
    operator = {"type": "N4mRolePipeline", "steps": steps}
    dsl, envelope, predict_envelope = dag_phase_inputs(
        dag_ml, NODE, SOURCE, names, fit_ids, fit["x"], fit["y"], query_ids, evaluate["x"])
    dsl["steps"][0]["operator"] = operator
    dsl["steps"][0]["data_output_ports"] = [{"name": PORT, "representation": "tabular_numeric"}]
    spectra = case["output"] == "spectra"
    if spectra and (fit["axis"] != evaluate["axis"] or fit["axis_unit"] != evaluate["axis_unit"]):
        raise AssertionError("the evaluate rows must be on the fit axis")
    axis = {"values": fit["axis"], "unit": fit["axis_unit"], "fit_input": False} if spectra else None
    d = case["external_parameter"]

    def rows(part):
        return {"external_parameter": d[part]} if d else None

    work = Path(work)
    training = prepare_octave(
        Path(os.environ["DAG_ML_OCTAVE"]), work, "row-inputs-refit",
        {SOURCE: {"sample_ids": fit_ids, "rows": fit["x"], "feature_names": names}},
        {NODE: operator}, {"sample_ids": fit_ids, "values": fit["y"]},
        data_output_port=PORT, feature_axis=axis, row_inputs=rows("fit"))
    with OctaveWorker(training) as worker:
        result = json.loads(dag_ml.execute_phase_in_process(
            dsl, envelope, [training["manifest"]], worker.operator, "REFIT",
            training_sample_ids=fit_ids, package_id="package:octave-row-inputs",
            artifact_callback=worker.artifact))
        (typed_fit,) = result["data_outputs"]
        worker.release_data(typed_fit["handle"])
    package = result["initial_full_refit_package"]
    (prediction_binding,) = package["outputs"]
    (data_binding,) = package["data_outputs"]

    replay = prepare_octave(
        Path(os.environ["DAG_ML_OCTAVE"]), work, "row-inputs-replay",
        {SOURCE: {"sample_ids": query_ids, "rows": evaluate["x"], "feature_names": names}},
        {NODE: operator}, None, data_output_port=PORT, feature_axis=axis, row_inputs=rows("evaluate"))
    with OctaveWorker(replay) as worker:
        replayed = dag_ml.replay_initial_full_refit_in_process(
            package, predict_envelope, worker.operator, {},
            [prediction_binding["output_id"], data_binding["output_id"]],
            "run:octave-row-inputs:evaluate", artifact_callback=worker.artifact)
        (typed,) = replayed["data_outputs"]
        applied = worker.data_output(typed)
        worker.release_data(typed["handle"])
        calls = [call["operation"] for call in worker.calls]
    if calls != ["hydrate", "PREDICT", "release"] or typed["output"]["phase"] != "PREDICT":
        raise AssertionError(f"the cold replay must hydrate, predict and release once: {calls}")
    if sorted(applied["sample_ids"]) != sorted(query_ids):
        raise AssertionError("the replayed transform covers other rows than the evaluate partition")
    # The DAG cohort order is its own; the result is returned in the case's evaluate order, by ID.
    by_id = dict(zip(applied["sample_ids"], applied["values"], strict=True))
    values = [by_id[sid] for sid in query_ids]
    cols = applied["shape"][1]
    if spectra:
        output = {"name": "spectra", "sample_ids": query_ids, "values": values,
                  "axis": applied["axis"], "axis_unit": applied["axis_unit"]}
    else:
        output = {"name": "component_scores", "sample_ids": query_ids, "values": values,
                  "axis": list(range(1, cols + 1)), "axis_unit": "component index",
                  "axis_provenance": "One-based output order"}
    print(json.dumps({
        "output": output,
        "case_sha256": hashlib.sha256(raw).hexdigest(),
        "api": "dag_ml.execute_phase_in_process packaged REFIT + replay_initial_full_refit_in_process, "
               f"Octave N4mRolePipeline data port {PORT} (n4m.RolePipeline.transformWithInputs)",
        "recipe": steps,
        "runtime": {"dag_ml": getattr(dag_ml, "__version__", None),
                    "octave": os.environ["DAG_ML_OCTAVE"],
                    "methods_octave": os.environ["DAG_ML_OCTAVE_METHODS_PATH"],
                    "dag_source": os.environ["DAG_ML_SOURCE"],
                    "replay_calls": calls,
                    "package_fingerprint": package.get("package_fingerprint"),
                    "training_config_sha256": hashlib.sha256(Path(training["config"]).read_bytes()).hexdigest(),
                    "replay_config_sha256": hashlib.sha256(Path(replay["config"]).read_bytes()).hexdigest()},
    }))


if __name__ == "__main__":
    main(*sys.argv[1:])
