# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify affine compression predictions from Core's results-only procedure archive."""

import hashlib
import json
import re
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.procedure_chart_attestation import (
    effective_input_digest,
    read_chart,
)

METHOD = "aom_pop.linear_stack_compress"
OPERATOR = "n4m:qualification.affine_stack_predict"
CONTROLLER = "controller:methods.wasm.affine-stack"
RUST_CONTROLLER = "controller:methods.rust.diagnostic-chart"
OCTAVE_CONTROLLER = "controller:methods.octave.diagnostic-chart"
PROFILE = "core-affine-stack-prediction-v1"
R_PROFILE = "r-sdk-affine-stack-prediction-v1"


def archived_dataset(archive, digest):
    """Preserve binary64 values and JSON numeric types when reading a Core-verified dataset."""
    with ZipFile(archive) as bundle:
        raw = bundle.read("dataset.json")
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"{archive}: dataset bytes differ from the Core-verified identity")
    return json.loads(raw)


def archived_parameters(primary, cpp):
    """Use exactly the preset stack weights and intercepts of the archived pipeline."""
    source, control = primary["run"], cpp["run"]
    recipe = primary["recipe"]["pipeline"][-1]
    runtime = control["runtime"]
    if (source["method"] != METHOD or control["method"] != METHOD or source["scenario"] != control["scenario"]
            or runtime["original_workflow"] != "native-affine-compression"
            or runtime["input_replay"]["sourceArchiveSha256"] != primary["sha256"]
            or runtime["dataset_sha256"] != primary["datasetSha256"]
            or primary["datasetSha256"] != cpp["datasetSha256"]
            or cpp["recipe"]["pipeline"][-1]["params"] != recipe["params"]):
        raise ValueError(f"{source['scenario']}: the C++ recipe does not attest the archived stack parameters")
    return {**recipe["params"], "source_training_samples": len(primary["dataset"]["fit"]["sample_ids"])}


def owner_archive(archive):
    return archive.with_name(f"{archive.stem}-owner.n4a")


def input_fingerprints(dataset):
    """Fingerprint the row-major binary64 operands and ordered sample IDs."""
    fit, evaluate = dataset["fit"], dataset["evaluate"]
    operands = {"fit_x": fit["x"], "fit_y": fit["y"], "evaluate_x": evaluate["x"]}
    return {"raw_f64le_sha256": {name: hashlib.sha256(np.asarray(value, dtype="<f8").tobytes()).hexdigest()
                                  for name, value in operands.items()},
            "fit_ids": fit["sample_ids"], "evaluate_ids": evaluate["sample_ids"]}


def prediction_delta(prediction, expected, sample_ids):
    actual, oracle = (np.asarray(value["values"], dtype=np.float64) for value in (prediction, expected))
    if (prediction["name"] != "prediction" or prediction["sample_ids"] != sample_ids or expected["sample_ids"] != sample_ids
            or actual.ndim != 2 or actual.shape != oracle.shape or actual.shape[0] != len(sample_ids)
            or not np.isfinite(actual).all() or not np.isfinite(oracle).all()):
        raise ValueError("Affine predictions must be finite and aligned with the archived held-out rows")
    return float(np.max(np.abs(actual - oracle)))


def chart_prediction(primary, cpp, chart, runtime):
    """Bind the executed recipe, ordered held-out rows and measured prediction to the original archives."""
    params = archived_parameters(primary, cpp)
    expected, = cpp["result"]["outputs"]
    data = primary["dataset"]["evaluate"]
    ids, values = data["sample_ids"], np.asarray(data["x"], dtype="<f8")
    digest = hashlib.sha256(values.tobytes()).hexdigest()
    result, = chart["record"]["procedure_results"]
    controller, = chart["controllers"]
    step, = chart["recipe"]["dsl"]["steps"]
    library = cpp["run"]["runtime"]
    dataset = chart["artifacts"]["input.dataset"]["identity"]
    query = chart["artifacts"]["input.procedure-x"]["identity"]
    version, revision = library["methods_version"], library["methods_revision"]
    linkage, host = runtime.get("methods_binding_linkage"), runtime["hostModuleSha256"]
    octave = runtime.get("engine") == "dag-ml-octave-procedure-chart"
    controller_id = CONTROLLER
    native = runtime.get("methodsWasmSha256")
    if octave:
        native, controller_id = runtime.get("native_library_sha256"), OCTAVE_CONTROLLER
        if native != library["methods_library_sha256"] or not runtime.get("octave_version"):
            raise ValueError(f"{primary['run']['scenario']}: the Octave affine chart used another library")
    if linkage is not None:
        native, controller_id = runtime.get("native_library_sha256"), RUST_CONTROLLER
        effective = chart["artifacts"]["effective_input"]["identity"]
        if (linkage not in {"linked", "dynamic"} or native != library["methods_library_sha256"]
                or effective["fingerprint"] != effective_input_digest(ids, values)):
            raise ValueError(f"{primary['run']['scenario']}: the Rust affine chart used another library or dataset")
    signed = f"n4m-abi-{version.split('+abi.')[1]}+methods-{version}"
    if not octave:
        signed += f"+rev.{revision}"
    signed += f"+lib-sha256.{native}+host-procedures-sha256.{host}"
    if (not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in (native, host))
            or runtime["methods_version"] != version or runtime["methods_revision"] != revision
            or runtime["input_archive_sha256"] != primary["sha256"] or runtime["cpp_archive_sha256"] != cpp["sha256"]
            or runtime["dataset_sha256"] != dataset["fingerprint"] or dataset["fingerprint"] != primary["datasetSha256"]
            or dataset["fingerprint_profile"] != "sha256.raw.v1"
            or controller["controller_id"] != controller_id or controller["controller_version"] != signed
            or step["metadata"]["controller_id"] != controller_id or step["terminal_procedures"] != [
                {"name": "prediction", "operator": OPERATOR, "input_port": "x", "params": params}]
            or (result["operator"], result["input_port"], result["params"]) != (OPERATOR, "x", params)
            or result["phase"] != "REFIT" or result["result_fingerprint"] != runtime["result_fingerprint"]
            or [item["data_content_fingerprint"] for item in chart["record"]["input_data_identities"]] != [dataset["fingerprint"]]
            or chart["recipe"]["training_envelope"]["data_content_fingerprint"] != dataset["fingerprint"]
            or query != {"owner": "nirs4all-methods", "schema": "nirs4all-methods.pipeline-qualification.f64le",
                         "schema_version": 1, "fingerprint_profile": "sha256.raw.v1", "fingerprint": digest}
            or any(item["kind"] not in {"dataset", "recipe", "result"} for item in chart["artifacts"].values())
            or chart["training_sample_ids"] != ids or chart["record"]["training_sample_ids"] != ids
            or result["sample_ids"] != ids or expected["sample_ids"] != ids):
        raise ValueError(f"{primary['run']['scenario']}: the affine chart does not attest the archived recipe and rows")
    fields = {item["name"]: item for item in result["outputs"]}
    prediction = fields["prediction"]
    if (len(fields) != len(result["outputs"]) or fields.keys() != {"coefficients", "intercept", "prediction"}
            or prediction["kind"] != "double_matrix"
            or np.asarray(prediction["values"]).shape != (prediction["rows"], prediction["cols"])):
        raise ValueError(f"{primary['run']['scenario']}: the affine chart returned malformed predictions")
    output = {"name": "prediction", "sample_ids": ids, "values": prediction["values"]}
    return output, prediction_delta(output, expected, ids)


def verify_affine_host(primary, cpp, record, chart_path):
    """Reopen the original Core archive beneath an indexed comparison before projecting it."""
    run, recipe = record["run"], record["recipe"]
    runtime = run["runtime"]
    chart = read_chart(chart_path, runtime["host_chart_sha256"])
    prediction, delta = chart_prediction(primary, cpp, chart, runtime)
    if runtime.get("engine") == "dag-ml-octave-procedure-chart":
        language = "Octave"
    else:
        language = "Rust" if runtime.get("methods_binding_linkage") else "JavaScript"
    if (run["role"] != "binding" or recipe["language"] != language or recipe["profile"] != PROFILE
            or run["mode"] != "in-n4a" or runtime["cold_replay"] is not True
            or primary["datasetSha256"] != record["datasetSha256"]
            or recipe["dag_recipe"] != chart["recipe"] or record["result"]["outputs"] != [prediction]
            or recipe["pipeline"][:-1] != primary["recipe"]["pipeline"][:-1]
            or recipe["pipeline"][-1]["params"] != primary["recipe"]["pipeline"][-1]["params"]):
        raise ValueError(f"{run['scenario']}: the affine comparison omits its exact Core execution")
    return delta


def verify_r_affine_host(primary, cpp, record):
    """Match the R SDK execution and the data seen by its controller to the archived C++ recipe."""
    parameters = archived_parameters(primary, cpp)
    cpp_runtime = cpp["run"]["runtime"]
    run, recipe = record["run"], record["recipe"]
    runtime = run["runtime"]
    candidate, = record["result"]["outputs"]
    baseline, = cpp["result"]["outputs"]
    stage = recipe["pipeline"][-1]
    if (run["role"] != "binding" or recipe["language"] != "R" or recipe["profile"] != R_PROFILE
            or run["mode"] != "in-n4a" or runtime["cold_replay"] is not True
            or runtime["sdk"] != "nirs4all" or runtime["engine"] != "nirs4all-r-sdk"
            or runtime["entrypoint"] != "nirs4all_fit+nirs4all_predict"
            or primary["datasetSha256"] != record["datasetSha256"] or runtime["dataset_sha256"] != primary["datasetSha256"]
            or recipe["pipeline"][:-1] != primary["recipe"]["pipeline"][:-1]
            or stage["operator"] != f"n4m:{METHOD}" or stage["params"] != primary["recipe"]["pipeline"][-1]["params"]
            or recipe["sdk_calls"] != ["nirs4all::nirs4all_fit", "nirs4all::nirs4all_predict"]
            or runtime["methods_version"] != cpp_runtime["methods_version"]
            or runtime["methods_revision"] != cpp_runtime["methods_revision"]
            or runtime["native_library_sha256"] != cpp_runtime["methods_library_sha256"]
            or runtime["input_archive_sha256"] != primary["sha256"] or runtime["cpp_archive_sha256"] != cpp["sha256"]
            or runtime["inputs"] != input_fingerprints(primary["dataset"])
            or runtime["source_training_samples"] != parameters["source_training_samples"]
            or not all(runtime.get(key) for key in ("r_version", "n4m_version", "sdk_version"))
            or not all(re.fullmatch(r"[0-9a-f]{64}", runtime[key]) for key in (
                "hostModuleSha256", "sdkPackageSha256", "bindingSharedSha256"))):
        raise ValueError(f"{run['scenario']}: the R SDK record does not attest the archived affine pipeline")
    return prediction_delta(candidate, baseline, primary["dataset"]["evaluate"]["sample_ids"])
