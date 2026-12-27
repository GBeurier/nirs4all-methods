# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify sealed R SDK and GNU Octave DAG-ML classification runs against the Python SDK archive of the same scope.

Each host drives one real DAG-ML pipeline on the dataset of an archived classifier case: ``FIT_CV`` on three
stratified folds, a ``REFIT`` on the calibration rows and a direct ``PREDICT`` of the held-out rows by a target-free
controller. The R SDK (``nirs4all_dag_role_adapter``) and the DAG-ML Octave Methods controller seal a results-only
archive (dataset, recipe, run, result) under the DAG-ML host classification wire. ``read_archives`` reads it under
that wire only when the host receipt names it for a run of an R or Octave host. This module holds the structural
contract of such a run before its per-field comparison with the portable Python SDK pipeline is displayed:

* the archive holds the exact dataset bytes of the portable archive, the method and parameters of its recipe, the
  class order of its dataset and the Methods build and revision of its run, and records a clean DAG-ML commit and,
  for the R SDK, a clean R SDK commit;
* the result holds the same fields as the portable archive, in the same order, for the same held-out identities and
  class order: labels with their class ids, then one column per class for every score field;
* the host's own observations (explicit class ids, target-free cold predict on the held-out rows by identifier,
  calibration rows refit in order) hold;
* the lane's cold replay of the archive, which re-ran the saved recipe in a fresh host process and reproduced its
  outputs, observations and DAG CV scores, names exactly this archive.

It computes nothing new: fields are compared with ``classification_check``. These are host results-only runs. They
are not Archive V2 model packages and prove no fitted-state replay, and the cold replay is the lane's record, not a
run of this verifier.
"""

from __future__ import annotations

import math
import re

from benchmarks.cross_binding import wasm_replay_runtimes
from benchmarks.cross_binding.pipeline_qualification import (
    DAG_CLASSIFICATION_WIRE,
    METHODS_WIRE,
    classification_check,
    classification_delta,
    describe_classification,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    read_archives,
)

BINDING_TOLERANCE = 1e-12
HOSTS = ("r", "octave")
RUN_IDS = {f"{host}-dag-binding": host for host in HOSTS}
RUST_RUNS = {f"rust-core-{linkage}-dev-release": linkage for linkage in ("linked", "dynamic")}
LANGUAGES = {"r": "R", "octave": "GNU Octave"}
DISPLAY_LANGUAGES = {"r": "R", "octave": "Octave"}
FIELD_PORTS = {"prediction_labels": "oof", "decision_scores": "decision_scores",
               "prediction_probabilities": "probabilities"}
HEX40, HEX64 = re.compile(r"[0-9a-f]{40}"), re.compile(r"[0-9a-f]{64}")
OBSERVATIONS = ("refit_rows_are_calibration_rows_in_order", "cold_predict_rows_are_heldout_rows_by_id",
                "cold_predict_never_fits")
REPLAY_KEYS = {"archive_sha256", "host", "method", "outputs_identical", "observations_identical",
               "dag_cv_scores_identical", "pass"}
OCTAVE_ENTRYPOINTS = ("cvRefitPredict.m", "initialFullRefit.m", "predictInitialFullRefit.m")


def _package(runtime: dict, name: str) -> str | None:
    """The version of an R package listed by ``r_packages`` as ``<name> <version> <path>``."""
    for line in runtime.get("r_packages") or ():
        parts = str(line).split()
        if parts[:1] == [name] and len(parts) >= 2:
            return parts[1]
    return None


def _r_version(runtime: dict) -> str | None:
    match = next((re.match(r"R version (\S+)", str(line)) for line in runtime.get("r_packages") or ()
                  if str(line).startswith("R version ")), None)
    return match.group(1) if match else None


def verify_dag_classification_run(label: str, method: str, host: dict, run: dict, record: dict, portable: dict,
                                  comparison: dict, operand_sha: str, replay: dict | None,
                                  *, supplemental_ports: bool = False) -> dict:
    """Check one sealed DAG-ML host classification run against the portable Python SDK archive of its case.

    ``record`` and ``portable`` are Core-verified records, ``host`` the host receipt case, ``run`` its run,
    ``comparison`` its one recorded comparison and ``operand_sha`` the digest of the portable archive. Returns the
    facts a displayed row states.
    """
    where = f"{label}/{run['id']}"

    def need(condition, message):
        if not condition:
            raise ValueError(f"{where}: incompatible DAG-ML host classification run ({message})")

    need(run["id"] in RUN_IDS, "unknown host run")
    name = RUN_IDS[run["id"]]
    archived, recipe, result = record["run"], record["recipe"], record["result"]
    runtime, base = archived["runtime"], portable["run"]["runtime"]
    base_recipe = portable["recipe"]
    step = base_recipe["pipeline"][-1]

    # The wire is the host's own and only an R or Octave host run may declare it.
    need(run.get("wire") == DAG_CLASSIFICATION_WIRE and record.get("wire") == DAG_CLASSIFICATION_WIRE,
         "archive wire")
    need(run["role"] == "binding" and run["mode"] == "in-n4a" and run["runtime"] == runtime, "role, mode or runtime")
    need((archived["method"], archived["scenario"], archived["mode"], archived["role"], archived.get("host"))
         == (method, host["id"], "in-n4a", "binding", name), "run identity")
    need(portable["run"]["role"] == "binding" and base_recipe["language"] == "python", "primary is not a Python SDK binding")
    need(record["datasetSha256"] == portable["datasetSha256"] and record["dataset"] == portable["dataset"],
         "dataset differs from the portable archive")
    dataset = portable["dataset"]
    ids, classes = dataset["evaluate"]["sample_ids"], dataset["classes"]

    # Which build and which host stack ran it.
    need(bool(HEX64.fullmatch(str(runtime.get("native_library_sha256"))))
         and runtime["native_library_sha256"] == base.get("native_library_sha256"), "Methods library differs")
    need(bool(runtime.get("methods_revision")) and runtime["methods_revision"] == base.get("library_revision"),
         "Methods revision differs")
    need(bool(HEX40.fullmatch(str(runtime.get("dag_source_commit")))) and runtime.get("dag_source_dirty") is False,
         "the DAG-ML commit is not recorded clean")
    need(str(runtime.get("dag_cli_version", "")).startswith("dag-ml-cli ")
         and all(bool(HEX64.fullmatch(str(runtime.get(key)))) for key in ("dag_cli_sha256", "dag_ml_extension_sha256",
                                                                          "lane_driver_sha256")),
         "the DAG-ML runtime is not identified")
    need(recipe.get("host") == name and recipe.get("language") == LANGUAGES[name]
         and str(recipe.get("controller", "")).startswith(f"controller:methods.{name}."), "host recipe")
    if name == "r":
        need(bool(HEX40.fullmatch(str(runtime.get("r_sdk_commit")))) and runtime.get("r_sdk_dirty") is False
             and bool(HEX64.fullmatch(str(runtime.get("r_sdk_controller_sha256")))), "the R SDK commit is not recorded clean")
        versions = {"R": _r_version(runtime), **{package: _package(runtime, package)
                                                 for package in ("nirs4all", "n4m", "dagml")}}
    else:
        octave = str(runtime.get("octave_version", ""))
        need(octave.startswith("GNU Octave, version ") and set(runtime.get("dag_octave_binding") or ()) == set(OCTAVE_ENTRYPOINTS)
             and all(bool(HEX64.fullmatch(str(value))) for value in (runtime.get("dag_octave_binding") or {}).values())
             and all(bool(HEX64.fullmatch(str(runtime.get(key))))
                     for key in ("role_pipeline_mex_sha256", "dag_octave_adapter_sha256", "dag_octave_helper_sha256")),
             "the Octave controller is not identified")
        versions = {"GNU Octave": octave.removeprefix("GNU Octave, version ")}
    need(all(versions.values()), "an unrecorded host package version")

    # The recipe: the portable case's method and parameters, its class order, and the DAG-ML ports of each field.
    fields = [output["name"] for output in portable["result"]["outputs"]]
    if supplemental_ports:
        outputs = [output["name"] for output in result["outputs"]]
        need(outputs == [name for name in FIELD_PORTS if name in outputs]
             and set(fields).issubset(outputs), "unsupported or missing supplemental ports")
        fields = outputs
    need(recipe.get("compute_dtype") == "float64" and recipe.get("task") == "classification"
         and recipe.get("method") == method and recipe.get("params") == step["params"]
         and recipe.get("operator") == {"type": "N4mRolePipeline",
                                        "steps": [{"methodId": method, "params": step["params"]}]},
         "method or parameters differ from the portable recipe")
    need(recipe.get("class_order") == classes and recipe.get("target_name") == "class", "class order")
    need(recipe.get("field_ports") == FIELD_PORTS
         and recipe.get("prediction_ports") == [FIELD_PORTS[field] for field in fields], "prediction ports")
    need((recipe.get("source_case") or {}).get("dataset_sha256") == portable["datasetSha256"]
         and HEX64.fullmatch(str((recipe.get("source_case") or {}).get("cpp_reference_archive_sha256"))),
         "recipe names another dataset or no C++ reference")
    dag = recipe.get("dag_cv") or {}
    refit = recipe.get("refit_holdout") or {}
    need(dag.get("folds") == 3 and "run-process-dsl-cv-refit-replay" in str(dag.get("entrypoint"))
         and refit.get("persistent_raw_bridge") is True and refit.get("replay_targets") is None,
         "DAG-ML fit, refit and cold predict entrypoints")

    # The result: the portable fields, identities and class order; class ids and one column per class.
    outputs = result["outputs"]
    need([output["name"] for output in outputs] == fields, "fields differ from the portable archive")
    for output in outputs:
        need(output["sample_ids"] == ids and output["classes"] == classes
             and output.get("dag_port") == FIELD_PORTS[output["name"]], f"{output['name']} identities or DAG port")
        if output["name"] == "prediction_labels":
            need(output.get("target_names") == ["class"] and len(output["values"]) == len(ids)
                 and all(value in classes for value in output["values"])
                 and output.get("class_ids") == [classes.index(value) for value in output["values"]],
                 "labels and their class ids")
        else:
            need(output.get("columns") == [f"class:{value}" for value in classes] and len(output["values"]) == len(ids)
                 and all(len(row) == len(classes) and all(
                     isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                     for value in row) for row in output["values"]),
                 f"{output['name']} columns")

    # The host's own observations.
    observed = result["observations"]
    ordered = list(range(len(classes)))
    need(observed.get("class_order") == classes and observed.get("refit_fit_class_ids") == ordered
         and observed.get("cold_hydrate_class_ids") == ordered
         and observed.get("refit_inputs_equal_cpp_effective_inputs") == {"x_train": True, "y_train_class_ids": True}
         and all(observed.get(key) is True for key in OBSERVATIONS), "host observations")
    cross = observed.get("dag_cv") or {}
    need(cross.get("fit_cv_result_count") == 3 and cross.get("refit_result_count") == 1
         and cross.get("oof_ids_cover_calibration") is True, "DAG-ML fold scope")

    # The shared per-field comparison with the portable pipeline, as the Rust hosts are compared.
    expected = classification_check(result, portable["result"], BINDING_TOLERANCE, run["id"], comparison["right"])
    need(comparison["right_archive_sha256"] == operand_sha and comparison["dataset_sha256"] == portable["datasetSha256"]
         and comparison["tolerance"] == BINDING_TOLERANCE
         and {key: comparison[key] for key in ("left", "right", "fields", "tolerance", "status")}
         == {key: expected[key] for key in ("left", "right", "fields", "tolerance", "status")},
         "the recorded comparison differs from the archives")

    # The lane's cold replay of this exact archive.
    need(replay is not None and set(replay) == REPLAY_KEYS and replay["archive_sha256"] == record["sha256"]
         and replay["host"] == name and replay["method"] == method
         and all(replay[key] is True for key in REPLAY_KEYS - {"archive_sha256", "host", "method"}),
         "the recorded cold replay does not name this archive and reproduce it exactly")
    return {"host": name, "run": run["id"], "fields": expected["fields"], "status": expected["status"],
            "versions": versions, "replay": replay,
            "dag_commit": runtime["dag_source_commit"], "dag_cli": runtime["dag_cli_version"]}


def dag_host_row(record: dict, facts: dict, methods_version: str, delta: dict) -> tuple[str, dict]:
    """The displayed binding row of a verified DAG-ML host classification run and its binding route."""
    runtime = record["run"]["runtime"]
    name = facts["host"]
    stack = (f"nirs4all {facts['versions']['nirs4all']} R SDK ({runtime['r_sdk_commit'][:8]}) · R {facts['versions']['R']} · "
             f"n4m R {facts['versions']['n4m']} · dagml R {facts['versions']['dagml']}" if name == "r"
             else f"GNU Octave {facts['versions']['GNU Octave']} · role-pipeline MEX sha256 "
                  f"{runtime['role_pipeline_mex_sha256'][:12]}")
    return name, {
        "name": "R SDK · DAG-ML" if name == "r" else "Octave MEX via DAG-ML",
        "symbol": " → ".join(step["methodId"] for step in record["recipe"]["operator"]["steps"]),
        "version": methods_version,
        "note": (f"{stack} · {facts['dag_cli']} (DAG-ML {facts['dag_commit'][:8]}) · Methods library sha256 "
                 f"{runtime['native_library_sha256'][:12]}, the portable SDK pipeline's · FIT_CV on three stratified "
                 "folds, REFIT on the calibration rows and a target-free direct PREDICT of the held-out rows, "
                 "class ids 0..k-1 in the archived class order · A cold replay recorded by the lane re-ran the saved "
                 "recipe in a fresh host process and reproduced outputs, observations and DAG CV scores; this stage "
                 "did not re-run it · Results-only archive: no Archive V2 fitted-state replay is claimed"),
        "language": DISPLAY_LANGUAGES[name], "implementationType": "binding", "bindingRoute": name,
        "status": "measured", "nativeCheck": facts["status"], "nativeDelta": delta,
    }


def project_classification_hosts(root, methods):
    """Verify recorded hosts on the original classifier inputs and selected SDK reference."""
    core, yaml = root / "runtime/core/src/index.js", root / "runtime/yaml/index.js"
    packaged = None
    for method, entry in methods.items():
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        for case in entry["cases"]:
            if hosts := case.get("classificationHostRuns"):
                if packaged is None:
                    packaged = wasm_replay_runtimes.load(root, True)
                _project_hosts(root, method, case, scenarios[case["id"]], hosts, core, yaml, packaged)


def verify_rust_classifier(record, portable, native, match):
    """Verify a Rust classifier archive against the C++ pipeline and the recorded fresh replay."""
    run_id = match["id"]
    linkage = RUST_RUNS[run_id]
    saved = record["run"]
    runtime = saved["runtime"]
    cpp_run = native["run"]
    cpp = cpp_run["runtime"]
    method = saved["method"]
    step = portable["recipe"]["pipeline"][-1]
    rust = record["recipe"]
    attestation = runtime["runtime_attestation"]
    mapping = runtime["loaded_libn4m"]
    image = attestation["library_path"]
    requested = attestation["source_library_path"]
    checks = {
        "C++ SDK scenario": (is_cpp_pipeline_method(native["recipe"], cpp_run)
                             or is_cpp_pipeline_reference(native["recipe"], cpp_run))
        and (cpp_run["method"], cpp_run["scenario"]) == (method, saved["scenario"]),
        "Python SDK archive": cpp["source_archive_sha256"] == portable["sha256"] == runtime["input_archive_sha256"],
        "dataset identity": cpp["dataset_sha256"] == native["datasetSha256"] == portable["datasetSha256"]
        == record["datasetSha256"] == runtime["dataset_sha256"],
        "Rust pipeline": rust["language"] == "Rust" and rust["engine"] == "nirs4all-core-role-pipeline"
        and rust["pipeline"] == [{"id": "learner", "operator": f"n4m:{method}", "params": step["params"]}],
        "Methods build": runtime["build_profile"] == cpp["build_profile"] == "dev-release"
        and runtime["library_revision"] == cpp["library_revision"]
        and runtime["native_library_sha256"] == cpp["native_library_sha256"] == attestation["library_sha256"],
        "effective input matrices": runtime["effective_input_raw_f64le_sha256"] == cpp["effective_input_raw_f64le_sha256"],
        "library linkage": runtime["core_feature"] == f"methods-{linkage}"
        and runtime["methods_binding_linkage"] == attestation["linkage"] == linkage
        and mapping["source"] == "/proc/self/maps" and mapping["after_run"] == [image]
        and mapping["before_first_call"] == ([requested] if linkage == "linked" else [])
        and (image == requested) == (linkage == "linked"),
        "Rust executable": HEX40.fullmatch(runtime["core_revision"]) and HEX64.fullmatch(runtime["rust_executable_sha256"]),
        "replay": runtime["fitted_state_replay_exact"] is True
        and match["replay"] == {"archiveSha256": record["sha256"], "exactReplay": True},
    }
    if failures := [check for check, ok in checks.items() if not ok]:
        raise ValueError(f"{method}/{saved['scenario']}/{run_id}: invalid Rust classifier evidence: {', '.join(failures)}")
    return f"rust_{linkage}"


def _project_hosts(root, method, case, scenario, hosts, core, yaml, packaged):
    cpp = case.get("cppNative") or case.get("cppReference")
    if case["kind"] != "classification" or not cpp:
        raise ValueError(f"{method}/{case['id']}: exported classifier hosts need the C++ pipeline")
    variants = scenario["variants"]
    routes = {row.get("bindingRoute") for row in variants}
    names = [host["id"] for host in hosts]
    if len(set(names)) != len(names) or not set(names) <= {*RUN_IDS, *RUST_RUNS, "wasm-core-sdk"}:
        raise ValueError(f"{method}/{case['id']}: invalid classifier host identifiers")
    # A cold replay attests its original operands even when the publication
    # replaces an analytical control with the canonical C++ result.
    replay_reference = case.get("scientificControl", {}).get("archive", case["reference"])
    operands = [case["native"], cpp["archive"], case["reference"]]
    if replay_reference != case["reference"]:
        operands.append(replay_reference)
    names = [*operands, *(host["archive"] for host in hosts)]
    paths = [(root / name).resolve() for name in names]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError("Classifier archive path leaves the evidence directory")
    wires = [METHODS_WIRE] * len(operands)
    wires.extend(DAG_CLASSIFICATION_WIRE if host["id"] in RUN_IDS else METHODS_WIRE for host in hosts)
    portable, native, reference, *records = read_archives(paths, core, "node", packaged_yaml=yaml, wires=wires)
    original_reference = records.pop(0) if len(operands) == 4 else reference
    if original_reference["datasetSha256"] != native["datasetSha256"]:
        raise ValueError(f"{method}/{case['id']}: cold replay used a different reference dataset")
    tolerance = (BINDING_TOLERANCE if reference["sha256"] == native["sha256"]
                 else max((field["atol"] for field in case["classOutputs"] if "atol" in field), default=0.0))
    for match, record in zip(hosts, records, strict=True):
        run_id = match["id"]
        label = f"{method}/{case['id']}/{run_id}"
        if (match["archive"] != f"{method}/{case['id']}/hosts/{run_id}.n4a" or record["sha256"] != match["sha256"]
                or record["datasetSha256"] != native["datasetSha256"]
                or reference["datasetSha256"] != native["datasetSha256"]
                or (record["run"]["method"], record["run"]["scenario"], record["run"]["mode"], record["run"]["role"])
                != (method, case["id"], "in-n4a", "binding")):
            raise ValueError(f"{label}: classifier host archive differs from its declared scope")
        binding = classification_check(record["result"], portable["result"], BINDING_TOLERANCE, run_id, "portable")
        oracle = classification_check(record["result"], reference["result"], tolerance, run_id, "reference")
        against_cpp = classification_check(record["result"], native["result"], BINDING_TOLERANCE, run_id, "native-cpp")
        runtime = record["run"]["runtime"]
        version = portable["run"]["runtime"]["methods_version"]
        if run_id in RUN_IDS:
            if record["recipe"]["source_case"]["cpp_reference_archive_sha256"] != native["sha256"]:
                raise ValueError(f"{label}: DAG-ML recipe names another native pipeline")
            comparison = {**binding, "right_archive_sha256": portable["sha256"], "dataset_sha256": portable["datasetSha256"]}
            facts = verify_dag_classification_run(
                label, method, case, {"id": run_id, "role": "binding", "mode": "in-n4a", "wire": DAG_CLASSIFICATION_WIRE,
                                      "runtime": runtime}, record, portable, comparison, portable["sha256"], match["replay"],
                supplemental_ports=True,
            )
            route, row = dag_host_row(record, facts, version, classification_delta(against_cpp))
        elif run_id in RUST_RUNS:
            route = verify_rust_classifier(record, portable, native, match)
            row = {"name": f"Core Rust SDK ({RUST_RUNS[run_id]})", "symbol": f"n4m:{method}", "version": version,
                   "language": "Rust", "implementationType": "binding", "bindingRoute": route, "status": "measured",
                   "note": "The stored calibration fit and ordered held-out class outputs reproduced in a fresh Rust process."}
        else:
            step = portable["recipe"]["pipeline"][-1]
            expected_inputs = native["run"]["runtime"]["effective_input_raw_f64le_sha256"]
            if (match["replay"] != {"archiveSha256": record["sha256"], "exactReplay": True}
                    or record["recipe"]["pipeline"] != [{"class": f"n4m:{method}", "params": step["params"]}]
                    or record["recipe"]["language"] != "JavaScript" or runtime["sdk"] not in {"nirs4all JavaScript", "N4mRolePipeline"}
                    or runtime["methods_revision"] != portable["run"]["runtime"]["library_revision"]
                    or not HEX64.fullmatch(str(runtime.get("methodsWasmSha256")))
                    or runtime["effective_input_raw_f64le_sha256"] != expected_inputs
                    or runtime["source_archive_sha256"] != portable["sha256"]
                    or runtime["native_archive_sha256"] != native["sha256"]
                    or runtime["reference_archive_sha256"] != original_reference["sha256"]):
                raise ValueError(f"{label}: WASM replay does not identify the measured classifier and inputs")
            route = "js_wasm"
            runtime_ids = packaged.candidates(runtime)
            if not runtime_ids:
                raise ValueError(f"{label}: no packaged runtime reproduces the measured WASM build")
            if None not in runtime_ids:
                case["wasmRuntime"] = runtime_ids[0]
            row = {"name": "Core WASM SDK", "symbol": f"n4m:{method}", "version": version,
                   "language": "JavaScript", "implementationType": "binding", "bindingRoute": route,
                   "status": "measured", "note": "Core WASM reproduced the archived classifier outputs on cold replay."}
            case["wasmReplay"] = match["archive"]
        if route in routes or any(check["status"] != "pass" for check in (binding, oracle, against_cpp)):
            raise ValueError(f"{label}: duplicate binding or failed comparison ({describe_classification(oracle)})")
        routes.add(route)
        row.update(nativeCheck=against_cpp["status"], nativeDelta=classification_delta(against_cpp),
                   referenceCheck=oracle["status"], referenceDelta=classification_delta(oracle))
        variants.append(row)
        case.setdefault("variantArchives", []).append({"label": row["name"], "path": match["archive"]})
