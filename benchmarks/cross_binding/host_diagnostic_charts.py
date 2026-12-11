# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Manage the shared operands, records and comparisons of the diagnostic qualification."""

import hashlib
import json
import shutil
from math import prod
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np

from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    staged_cpp_reference,
    verified_external_comparisons,
)
from benchmarks.cross_binding.diagnostic_procedure_routes import (
    BY_BINDING,
    ENGINE,
    EXECUTION_API,
    HOST_PROFILE,
    MULTIBLOCK_METHODS,
    ON_PLS,
    ROUTES,
    matched_baseline,
)
from benchmarks.cross_binding.diagnostics_live_evidence import unbundle
from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_diagnostic_outputs,
    read_archives,
)
from benchmarks.cross_binding.procedure_chart_attestation import (
    effective_input_digest,
    read_chart,
)
from benchmarks.cross_binding.replay_evidence import read_output
from benchmarks.cross_binding.run_r_diagnostic_cohort import comparison, same_seed_edges
from benchmarks.cross_binding.sdk_diagnostic_supplements import COX
from benchmarks.cross_binding.affine_stack_host_evidence import METHOD as AFFINE, OPERATOR as AFFINE_OPERATOR

LINEAR_SHAP = "diagnostics.explain.linear_shap"
MODEL_AGNOSTIC = "diagnostics.explain.model_agnostic"
FANOVA_METHOD = "model_selection.fanova"
MIXED_EFFECTS_METHOD = "model_selection.mixed_effects"
OPTIONAL_ANALYSIS_METHODS = (FANOVA_METHOD, MIXED_EFFECTS_METHOD)
# The terminal chart returns held-out risk. It must not replace the registered learner.
PLS_COX_CHART = "qualification.pls_cox_linear_risk"
DEFAULT_METHODS = ("diagnostics.preflight_qualification", "diagnostics.explain.tree_shap")
METHODS = (*DEFAULT_METHODS, LINEAR_SHAP, MODEL_AGNOSTIC, COX, AFFINE, *MULTIBLOCK_METHODS, *OPTIONAL_ANALYSIS_METHODS)
CONTROLLER_IDS = {"js_wasm": "controller:methods.wasm.diagnostic-chart",
                  "octave": "controller:methods.octave.diagnostic-chart",
                  "rust_dynamic": "controller:methods.rust.diagnostic-chart",
                  "rust_linked": "controller:methods.rust.diagnostic-chart"}
OWNER = "nirs4all-methods"
RAW_PROFILE = "sha256.raw.v1"
X_SCHEMA = "nirs4all-methods.pipeline-qualification.f64le"


def read_json(path: Path) -> Any:
    return json.loads(path.read_bytes())


def chart_method(method: str, binding: str) -> str:
    """Keep Octave on its signed catalog route and use a separate chart ID elsewhere."""
    if method == AFFINE:
        return AFFINE_OPERATOR.removeprefix("n4m:")
    if method in MULTIBLOCK_METHODS and binding != "octave":
        return f"qualification.{method.rsplit('.', 1)[-1]}_observation"
    return PLS_COX_CHART if method == COX and binding != "octave" else method


def multiblock_input(dataset: dict, step: dict, method: str) -> tuple[str, list[str], np.ndarray, dict]:
    """Keep calibration operands separate from the requested observation rows."""
    operation = step["operation"]
    allowed = ("block_reconstruction_0",) if method == ON_PLS else ("calibration_fitted", "heldout_predict")
    if operation not in allowed:
        raise ValueError(f"{method}: unsupported observation {operation!r}")
    partition = "evaluate" if operation == "heldout_predict" else "fit"
    fit, query = dataset["fit"], dataset[partition]
    samples = query["sample_ids"]
    values = np.asarray(query["x"], dtype="<f8")
    train = np.asarray(fit["x"], dtype="<f8")
    if (values.ndim != 2 or train.ndim != 2 or values.shape != (len(samples), train.shape[1])
            or train.shape[0] != len(fit["sample_ids"]) or sum(step["blocks"]) != train.shape[1]):
        raise ValueError(f"{method}: block widths and sample IDs must align with the archived matrices")
    params = {**step["params"], "entry": method, "operation": operation, "blocks": step["blocks"]}
    if method != ON_PLS:
        target = np.asarray(fit["y"], dtype="<f8").reshape(len(train), -1)
        params.update(fit_y=target.ravel().tolist(), target_cols=target.shape[1])
    if partition == "evaluate":
        params["fit_x"] = train.ravel().tolist()
    return partition, samples, values, params


def chart_input(dataset: dict, step: dict, method: str | None = None) -> tuple[str, list[str], np.ndarray, dict]:
    """Select the rows and all auxiliary operands exercised by this diagnostic."""
    if method == AFFINE:
        query = dataset["evaluate"]
        values = np.asarray(query["x"], dtype=np.float32).astype("<f8")
        params = {**step["params"], "entry": AFFINE, "source_training_samples": len(dataset["fit"]["sample_ids"])}
        return "evaluate", query["sample_ids"], values, params
    if method in MULTIBLOCK_METHODS:
        return multiblock_input(dataset, step, method)
    partition = "evaluate" if step["entry"] in ("tree_shap", COX) else "fit"
    selection = dataset[partition]
    tensor = selection["x"]
    samples = selection["sample_ids"]
    values = np.asarray(tensor["values"], dtype="<f8").reshape(tensor["shape"])
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != len(samples) or values.shape[1] == 0:
        raise ValueError(f"{step['entry']}: archived data must have one matrix row per sample ID")
    aux = dataset.get("auxiliary", {})
    params = {**step["parameters"], "entry": step["entry"], **{key: value["values"] for key, value in aux.items()}}
    if "reference" in aux:
        params["reference_cols"] = aux["reference"]["shape"][1]
    if step["entry"] == LINEAR_SHAP:
        params["coefficient_cols"] = aux["target"]["shape"][1]
    if step["entry"] == MODEL_AGNOSTIC and params["model"] == "ridge":
        params.update(ridge_alpha=1.0, ridge_center_x=True, ridge_center_y=True, ridge_scale_x=False)
    if step["entry"] == COX:
        fit = dataset["fit"]
        rows = len(fit["sample_ids"])
        if fit["x"]["shape"] != [rows, values.shape[1]] or fit["y"]["shape"] != [rows, 2]:
            raise ValueError("PLS-Cox requires the same fit and evaluation feature width and a time/event target")
        params.update(fit_x=fit["x"]["values"], fit_y=fit["y"]["values"])
    elif method in OPTIONAL_ANALYSIS_METHODS:
        params["fit_y"] = selection["y"]["values"]
        if method == FANOVA_METHOD:
            evaluation = dataset["evaluate"]
            params.update(validation_x=evaluation["x"]["values"], validation_y=evaluation["y"]["values"],
                          num_trees=16, min_samples_leaf=1, max_depth=8)
        else:
            params.update(group_cols=aux["group_matrix"]["shape"][1], max_evaluations=3000, tolerance=1e-10)
    return partition, samples, values, params


def chart_cases(source: Path, methods: tuple[str, ...], methods_version: str | None):
    if methods_version is not None:
        from benchmarks.cross_binding.qualification_fixture_inventory import read_record

        for case in read_json(source / "manifest.json")["scenarios"]:
            method = case["method"]
            operation = "multiblock" if method in MULTIBLOCK_METHODS else "prediction" if method == AFFINE else "diagnostics"
            if method not in methods or case["operation"] != operation:
                continue
            route = next(route for route in case["routes"] if route["route"] == "methods")
            digest = route["dataset"]["sha256"]
            identity = {
                "owner": OWNER,
                "schema": f"{OWNER}.pipeline-qualification.dataset",
                "schema_version": 1,
                "fingerprint_profile": RAW_PROFILE,
                "fingerprint": digest,
            }
            yield (method, case["scenario"], read_record(source, route["dataset"]),
                   read_record(source, route["recipe"]), identity, f"fixture:{digest}", methods_version)
        return
    index = read_json(source / "index.json")
    for method in dict.fromkeys(methods):
        for case in index[method]["cases"]:
            with ZipFile(source / case["native"]) as bundle:
                manifest = json.loads(bundle.read("manifest.json"))
                dataset, recipe = (json.loads(bundle.read(f"{name}.json")) for name in ("dataset", "recipe"))
                runtime = json.loads(bundle.read("run.json"))["runtime"]
                identity = next(row["identity"] for row in manifest["artifacts"] if row["id"] == "dataset")
                if identity["fingerprint"] != hashlib.sha256(bundle.read("dataset.json")).hexdigest():
                    raise ValueError(f"{case['id']}: dataset bytes differ from the archive identity")
                yield method, case["id"], dataset, recipe, identity, manifest["container_id"], runtime["methods_version"]


def workload(preview: Path, out: Path, dag_scripts: Path, binding: str = "js_wasm",
             methods: tuple[str, ...] = DEFAULT_METHODS, *, methods_version: str | None = None) -> list[dict]:
    """Bind the host recipe and the binary64 inputs to an existing qualification dataset."""
    from benchmarks.cross_binding.diagnostic_dag_source import use_dag_source

    use_dag_source(dag_scripts.parent)
    from benchmarks.cross_binding.qualify_raw_procedures_python import (
        build_dsl,
        canonical,
        dag_ml,
        relations,
    )

    jobs = []
    for method, case, dataset, recipe, identity, container_id, version in chart_cases(preview, methods, methods_version):
        step = recipe["pipeline"][-1]
        partition, samples, values, params = chart_input(dataset, step, method)
        raw = values.tobytes()
        binary = f"{case}.f64le"
        (out / binary).write_bytes(raw)
        training = relations(samples)
        envelope = {
            "schema_version": 1,
            "schema_fingerprint": canonical({"artifact_schema": identity["schema"],
                                              "schema_version": identity["schema_version"],
                                              "field": f"{partition}.x",
                                              "dtype": dataset[partition].get("x_dtype") or dataset[partition]["x"]["dtype"],
                                              "width": values.shape[1]}),
            "plan_fingerprint": canonical({"container_id": container_id, "member": "dataset.json",
                                            "view": f"{partition}.x"}),
            "relation_fingerprint": dag_ml.sample_relation_set_fingerprint_json(json.dumps(training)),
            "coordinator_relations": training,
            "data_content_fingerprint": identity["fingerprint"],
            "target_content_fingerprint": None,
        }
        dsl = build_dsl(envelope, chart_method(method, binding), params)
        dsl["steps"][0]["metadata"]["controller_id"] = CONTROLLER_IDS[binding]
        jobs.append({"method": method, "id": case, "input": binary, "width": values.shape[1],
                     "sha": hashlib.sha256(raw).hexdigest(), "dataset": identity, "ids": samples,
                     "methods_version": version, "dsl": json.dumps(dsl, allow_nan=False),
                     "envelope": json.dumps(envelope)})
    return jobs


def typed_fields(outputs: list[dict], baseline: dict) -> dict:
    """Recover the declared scalar, vector and matrix fields from the DAG record."""
    if {field["name"] for field in outputs} != baseline["fields"].keys():
        raise ValueError("The chart's output fields differ from the archived diagnostic")
    fields = {}
    for field in outputs:
        name, kind = field["name"], field["kind"]
        template = baseline["fields"][name]
        shape = template["shape"]
        if kind == "double_matrix" and template["dtype"] == "float64":
            dimensions = [shape[0], prod(shape[1:])] if len(shape) >= 2 else [1, *shape]
            if [field["rows"], field["cols"]] != dimensions:
                raise ValueError(f"{name}: the chart returned a different matrix shape")
            values = [None if value == "NaN" else value for row in field["values"] for value in row]
        elif kind == "int64_vector" and template["dtype"] == "int64":
            values = [int(value) for value in field["values"]]
        elif kind == "scalar" and not shape and template["dtype"] == "float64":
            values = [field["value"]]
        else:
            raise ValueError(f"{name}: the chart returned a different result kind")
        if len(values) != len(template["values"]):
            raise ValueError(f"{name}: the chart returned a different number of values")
        fields[name] = {**template, "values": values}
    return {**baseline, "fields": fields}


def chart_output(outputs: list[dict], baseline: dict, ids: list[str]) -> dict:
    """Project a typed chart result onto the archived observation and its row identities."""
    if "fields" in baseline:
        return typed_fields(outputs, baseline)
    if "shape" not in baseline:
        [field] = [result for result in outputs if result["name"] == "prediction"]
        values = np.asarray(field["values"], dtype=np.float64)
        if ids != baseline["sample_ids"] or values.shape != np.shape(baseline["values"]) or not np.isfinite(values).all():
            raise ValueError("The affine prediction differs from the archived output contract")
        return {**baseline, "values": values.tolist()}
    field, = outputs
    expected_shape = baseline["shape"]
    values = field["values"]
    if (ids != baseline["sample_ids"] or field["name"] != baseline["name"] or field["kind"] != "double_matrix"
            or [field["rows"], field["cols"]] != expected_shape
            or np.asarray(values, dtype=np.float64).shape != tuple(expected_shape)
            or not np.isfinite(np.asarray(values, dtype=np.float64)).all()):
        raise ValueError("The chart observation differs from the archived output contract")
    return {**baseline, "values": values}


def host_comparisons(output: dict, primary: dict, reference: dict, route, case: dict) -> list[dict]:
    """Compare a host result with the archived binding and the scientific reference."""
    result = []
    for label, operand in (("binding", primary), ("reference", reference)):
        other, = operand["result"]["outputs"]
        right_id = f"python-sdk-{label}"
        kind = f"{route.kind}_vs_python_sdk_{label}"
        if case["kind"] == "spectra":
            runs = {route.run_id: {"outputs": [output]}, right_id: operand["result"]}
            checks = [edge(runs, route.run_id, right_id, kind,
                           {"atol": 0.0 if label == "binding" else case["tolerance"], "rtol": 0.0})]
        else:
            checks = comparison(output, other, kind, route.run_id, right_id)
        result.extend(dict(check, right_archive_sha256=operand["sha256"]) for check in checks)
    return result


def matrix_identity(digest: str) -> dict:
    """Owner identity of the actual row-major binary64 matrix routed to the binding."""
    return {"owner": OWNER, "schema": X_SCHEMA, "schema_version": 1,
            "fingerprint_profile": RAW_PROFILE, "fingerprint": digest}


def signed_controller_version(binding: str, version: str, runtime: dict) -> str:
    _, abi = version.split("+abi.")
    signed = f"n4m-abi-{abi}+methods-{version}"
    if binding == "js_wasm":
        signed += f"+rev.{runtime['methods_revision']}+lib-sha256.{runtime['methodsWasmSha256']}"
    else:
        if binding.startswith("rust_"):
            signed += f"+rev.{runtime['methods_revision']}"
        signed += f"+lib-sha256.{runtime['native_library_sha256']}"
    return f"{signed}+host-procedures-sha256.{runtime['hostModuleSha256']}"


def verified_chart_output(chart: dict, primary: dict, runtime: dict) -> dict:
    """Recover the measured fields only after checking the DAG recipe, runtime and every operand."""
    run = primary["run"]
    binding = ROUTES[runtime["route_id"]].binding
    operator = f"n4m:{chart_method(run['method'], binding)}"
    step, = primary["recipe"]["pipeline"]
    _, ids, X, params = chart_input(primary["dataset"], step, run["method"])
    result, = chart["record"]["procedure_results"]
    controller, = chart["controllers"]
    chart_step, = chart["recipe"]["dsl"]["steps"]
    request, = chart_step["terminal_procedures"]
    version = run["runtime"]["methods_version"]
    revision = run["runtime"].get("methods_revision") or run["runtime"]["library_revision"]
    controller_id, signed = CONTROLLER_IDS[binding], signed_controller_version(binding, version, runtime)
    dataset_identity = (chart["artifacts"].get("input.dataset") or {}).get("identity", {})
    observed_matrix = (chart["artifacts"].get("input.procedure-x") or {}).get("identity")
    if binding.startswith("rust_"):
        effective = chart["artifacts"].get("effective_input", {}).get("identity", {}).get("fingerprint")
        if effective != effective_input_digest(ids, X):
            raise ValueError(f"{run['scenario']}: the Rust chart used different effective input rows")
    digest = primary["datasetSha256"]
    if (run["method"] not in METHODS or version != runtime["methods_version"]
            or runtime["methods_revision"] != revision
            or signed != controller["controller_version"] or controller["controller_id"] != controller_id
            or chart_step["metadata"]["controller_id"] != controller_id
            or chart["training_sample_ids"] != ids or chart["record"]["training_sample_ids"] != ids
            or result["sample_ids"] != ids or result["phase"] != "REFIT"
            or request != {"name": "diagnostic", "operator": operator, "input_port": "x", "params": params}
            or (result["operator"], result["input_port"], result["params"]) != (operator, "x", params)
            or result["result_fingerprint"] != runtime["result_fingerprint"]
            or chart["recipe"]["training_envelope"]["data_content_fingerprint"] != digest
            or [item["data_content_fingerprint"] for item in chart["record"]["input_data_identities"]] != [digest]
            or dataset_identity.get("fingerprint_profile") != RAW_PROFILE or dataset_identity.get("fingerprint") != digest
            or observed_matrix != matrix_identity(hashlib.sha256(X.tobytes()).hexdigest())):
        raise ValueError(f"{run['scenario']}: the sealed {binding} chart differs from its runtime or archived operands")
    baseline, = primary["result"]["outputs"]
    return chart_output(result["outputs"], baseline, ids)


def collect_receipts(preview: Path, out: Path, core: Path, node: str, jobs: list[dict], binding: str,
                     host_runtime: dict) -> None:
    """Package the verified comparisons while retaining every original owner archive."""
    route = BY_BINDING[binding]
    sdk = core / "src/index.js"
    index = read_json(preview / "index.json")
    cases = [next(case for case in index[job["method"]]["cases"] if case["id"] == job["id"]) for job in jobs]
    operands = iter(read_archives([preview / case[key] for case in cases for key in ("native", "reference")], sdk, node))
    methods = {}
    owner_archives = []
    target = out / "comparison-receipts"
    target.mkdir()
    for job, case in zip(jobs, cases, strict=True):
        method, identifier = job["method"], job["id"]
        primary, reference = next(operands), next(operands)
        with ZipFile(preview / case["native"]) as bundle:
            data = bundle.read("dataset.json")
        if hashlib.sha256(data).hexdigest() != primary["datasetSha256"]:
            raise ValueError(f"{identifier}: dataset does not match the sealed Python SDK result")
        primary["dataset"] = json.loads(data)
        archive = out / "initial-archives" / f"{identifier}.n4a"
        chart = read_chart(archive)
        result, = chart["record"]["procedure_results"]
        source = primary["run"]["runtime"]
        matched = matched_baseline(primary, reference)
        runtime = {**host_runtime, "route_id": route.run_id, "execution_api": EXECUTION_API,
                   "methods_version": source["methods_version"], "methods_revision": matched["methods_revision"],
                   "host_chart_sha256": chart["sha256"], "result_fingerprint": result["result_fingerprint"],
                   "checks": {"cold_replay": True},
                   "matched_python_sdk": matched}
        output = verified_chart_output(chart, primary, runtime)
        fields = output["fields"] if "fields" in output else (output["name"],)
        runtime["field_projection"] = {key: key for key in fields}
        edges = host_comparisons(output, primary, reference, route, case)
        recipe = {"language": route.language, "profile": HOST_PROFILE, "engine": ENGINE, "dag_recipe": chart["recipe"],
                  "pipeline": [{"id": "diagnostic", "kind": "chart", "operator": result["operator"],
                                "implementation": route.implementation, "role": "binding", "parameters": result["params"]}]}
        run = {"id": route.run_id, "mode": "in-n4a", "role": "binding", "runtime": runtime, "outputs": [output],
               "recipe": recipe}
        methods.setdefault(method, []).append({"id": identifier, "inputs": primary["dataset"],
                                               "runs": [run], "comparisons": edges})
        owner_archives.append((archive, target / method / identifier / f"{route.run_id}-owner.n4a"))
    for method, measured in methods.items():
        collect({"method_id": method, "cases": measured}, "diagnostic", target / method, sdk, node)
    for archive, destination in owner_archives:
        shutil.copyfile(archive, destination)


def direct_output(cli, receipt, dataset, step, baseline, identifier):
    """Verify every distinct native input before reading the standalone outputs."""
    if receipt["scenario"]["parameters"] != step["parameters"]:
        raise ValueError(f"{identifier}: the standalone protocol does not apply")
    operands = {"X": dataset["fit"]["x"]}
    if step["entry"] == "tree_shap":
        operands = {"X": dataset["evaluate"]["x"], "train_X": dataset["fit"]["x"], "train_Y": dataset["fit"]["y"]}
    operands.update(dataset.get("auxiliary", {}))
    for key, tensor in operands.items():
        saved = read_output(cli, receipt["scenario"]["inputs"][key])
        expected = np.asarray(tensor["values"], dtype=tensor["dtype"]).reshape(tensor["shape"])
        if saved.shape != expected.shape or not np.array_equal(saved, expected, equal_nan=True):
            raise ValueError(f"{identifier}: the standalone run used different {key} values")
    unpacked = unbundle(cli, receipt["operands"]["native_c_abi"])
    fields = {}
    for name, template in baseline["fields"].items():
        values = unpacked[name].astype(template["dtype"]).reshape(template["shape"]).ravel().tolist()
        fields[name] = {**template, "values": [None if np.isnan(value) else value for value in values]}
    return {**baseline, "fields": fields}


def independently_compare(preview: Path, cli: Path | None, out: Path, jobs: list[dict],
                          core_sdk: Path, node: str) -> list[dict]:
    """Check cold replay and recompute the comparisons against the binding, C++ and reference."""
    index = read_json(preview / "index.json")
    if any(job["method"] in DEFAULT_METHODS for job in jobs):
        if cli is None:
            raise ValueError("A verified native diagnostic evidence directory is required for Preflight and Tree SHAP")
        direct_path = cli / "diagnostics-live-evidence-v1.json"
        checked = read_json(cli / "verified.json")
        if checked["status"] != "checked" or checked["sha256"] != hashlib.sha256(direct_path.read_bytes()).hexdigest():
            raise ValueError("The native diagnostic receipt must pass its independent verifier")
        admitted = set(checked["direct_reference_scenario_ids"])
        direct = {cell["scenario"]["id"]: cell for cell in read_json(direct_path)["cells"]
                  if cell["scenario"]["id"] in admitted}
    measurements, replays = (read_json(out / f"initial-{mode}.json") for mode in ("run", "replay"))
    if measurements != replays:
        raise ValueError("The cold diagnostic chart replay differs from the original output")
    rows = []
    for job, run in zip(jobs, measurements, strict=True):
        method, identifier = job["method"], job["id"]
        if (run["method"], run["id"]) != (method, identifier):
            raise ValueError("The diagnostic chart driver returned another scenario")
        case, = (value for value in index[method]["cases"] if value["id"] == identifier)
        chart = read_chart(out / "initial-archives" / f"{identifier}.n4a", run["archive_sha256"])
        record, = chart["record"]["procedure_results"]
        if (chart["training_sample_ids"] != job["ids"]
                or record["sample_ids"] != job["ids"]
                or chart["recipe"] != {"dsl": json.loads(job["dsl"]), "training_envelope": json.loads(job["envelope"])}
                or chart["artifacts"]["input.dataset"]["identity"] != job["dataset"]
                or not chart["controllers"]
                or any(c["controller_version"] != run["controller_version"] for c in chart["controllers"])
                or record["outputs"] != run["outputs"]):
            raise ValueError(f"{identifier}: the sealed chart differs from the run or its input")
        with ZipFile(preview / case["native"]) as bundle:
            dataset, recipe, binding = (json.loads(bundle.read(f"{name}.json"))
                                        for name in ("dataset", "recipe", "result"))
        with ZipFile(preview / case["reference"]) as bundle:
            reference, = json.loads(bundle.read("result.json"))["outputs"]
        baseline, = binding["outputs"]
        actual = chart_output(run["outputs"], baseline, job["ids"])
        expected = {"binding": baseline, "reference": reference}
        if method == LINEAR_SHAP:
            primary, cpp = read_archives(
                [preview / case["native"], preview / case["cppReference"]["archive"]], core_sdk, node,
            )
            primary["dataset"] = dataset
            _, evidence = staged_cpp_reference(method, case, primary, cpp)
            if evidence != {key: value for key, value in case["cppReference"].items() if key != "archive"}:
                raise ValueError(f"{identifier}: the staged C++ comparison differs from its archives")
            expected["cpp"], = cpp["result"]["outputs"]
        elif method in (MODEL_AGNOSTIC, COX, *OPTIONAL_ANALYSIS_METHODS):
            if cpp_receipt := case.get("cppNative"):
                primary, cpp, external = read_archives(
                    [preview / name for name in (case["native"], cpp_receipt["archive"], case["reference"])],
                    core_sdk, node,
                )
                primary["dataset"] = dataset
                verified_external_comparisons(
                    method, case, primary, cpp, external, primary["run"]["runtime"]["methods_revision"],
                )
                expected["cpp"], = cpp["result"]["outputs"]
        elif method not in MULTIBLOCK_METHODS:
            step, = recipe["pipeline"]
            scenario = f"{method}/{step['entry']}/{step['label']}"
            expected["cpp"] = direct_output(cli, direct[scenario], dataset, step, baseline, identifier)
        if method in MULTIBLOCK_METHODS:
            comparisons = {
                name: [edge({"host": {"outputs": [actual]}, name: {"outputs": [output]}},
                            "host", name, "multiblock_observation",
                            {"atol": case["tolerance"] if name == "reference" else 0.0, "rtol": 0.0})]
                for name, output in expected.items()
            }
        else:
            comparisons = {
                name: (same_seed_edges(actual, output) if name != "reference" and "attribution_standard_error" in output["fields"]
                       else compare_diagnostic_outputs(actual, output))
                for name, output in expected.items()
            }
        rows.append({"method": method, "case": identifier, "checks": comparisons, "chart": chart["sha256"],
                     "dataset": job["dataset"]["fingerprint"]})
    return rows
