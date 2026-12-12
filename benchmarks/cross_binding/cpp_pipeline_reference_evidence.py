# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Verify and project portable C++ runs from executed SDK pipelines."""

import json
import shutil
from hashlib import sha256
from itertools import islice

import numpy as np

from benchmarks.cross_binding.matched_route_evidence import edge, recompute
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_CLASSIFICATION_OPERATOR,
    CPP_DOMAIN_CONTROLLERS,
    CPP_ENCODER_CONTROLLER,
    CPP_FOLDS_OPERATOR,
    CPP_RETENTION_OPERATOR,
    CPP_RIDGE_STACK_OPERATOR,
    ENCODER_KINDS,
    ENCODER_METHOD,
    GCU_REFERENCE,
    IN_N4A_SDK_ENGINES,
    LVSE_REFERENCE,
    MIXED_CALIBRATION,
    SDK_MIXTURE_CAPTURE,
    classification_check,
    classification_delta,
    compare_diagnostic_outputs,
    compare_fold_outputs,
    compare_retention,
    compare_selection,
    describe_classification,
    graph_shape,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    is_cpp_selection_pipeline,
    prediction_runtime_identity,
    raw_f64le_sha256,
    read_archives,
)
from benchmarks.cross_binding.r_external_transform_evidence import is_adopted_reference
from benchmarks.cross_binding.reference_identity_proof import verify_receipt
from benchmarks.cross_binding.sdk_cpu_build_evidence import compare_build_outputs
from benchmarks.cross_binding.stack_host_evidence import (
    LINEAR,
    check_campaigns,
    stack_deltas,
)

PYTHON_SDK_IDENTITY = ("sdk", "sdk_version", "sdk_git_commit", "python", "numpy")
CLASS_LABELS = "Different predicted class labels"
ORIGINAL_WORKFLOWS = {
    "aom_pop.aom_chain_screen_refit": "dag-ml-staged-selection",
    "aom_pop.aom_staged_chain_campaign": "dag-ml-staged-selection",
    "aom_pop.linear_ridge_stack": "native-ridge-fits-and-affine-compression",
    "aom_pop.linear_stack_compress": "native-affine-compression",
}
ORIGINAL_WORKFLOW_TOLERANCE = 1e-12
FITTED_AXIS_RTOL = 2e-15


def _classification(case):
    return case.get("kind") == "classification"


def _declared_tolerance(case):
    """The campaign tolerance of the declared per-class field; labels are always exact."""
    return max((field["atol"] for field in case["classOutputs"] if "atol" in field), default=0.0)


def _raw_inputs(dataset):
    return {"x_train": raw_f64le_sha256(dataset["fit"]["x"]), "y_train": raw_f64le_sha256(dataset["fit"]["y"]),
            "x_eval": raw_f64le_sha256(dataset["evaluate"]["x"])}


def _prediction(case):
    return (case.get("kind") in {None, "prediction"}
            and case.get("comparison", {}).get("metric") in {"rmse_rel", "max_abs"})


def spectral_node(recipe):
    pipeline = recipe["pipeline"]
    if len(pipeline) == 3 and pipeline[0].get("operator") in {"sample_augmentation", "qualification_mix_calibration"}:
        return "augmenter"
    if len(pipeline) == 1 and pipeline[0].get("id") == "observer":
        return "observer"
    return "domain-transform" if pipeline[0].get("controller") in CPP_DOMAIN_CONTROLLERS else "transform"


def spectral_comparison(results, left, right, kind, tolerance, *, axis_rtol=0.0, binary32_right=False):
    a_output, b_output = (results[name]["outputs"][0] for name in (left, right))
    mixed = a_output.get("partition") == MIXED_CALIBRATION
    fields = ("partition", "input_partition", "origin_ids", "origin_sample_indices", "parent_ids")
    for key in fields if mixed else (*fields, "y"):
        if a_output.get(key) != b_output.get(key):
            raise ValueError(f"{left} vs {right}: different {key}")
    compared = results
    aliased = mixed and a_output["sample_ids"] != b_output["sample_ids"]
    if aliased:
        # Generated row labels are assigned by the host. The full ordered
        # parent pairs above identify the rows across the two executions.
        for output in (a_output, b_output):
            if not len(set(output["sample_ids"])) == len(output["sample_ids"]) == len(output["parent_ids"]):
                raise ValueError(f"{left} vs {right}: ambiguous generated mixture rows")
        compared = {**results, right: {"outputs": [{**b_output, "sample_ids": a_output["sample_ids"]}]}}
    check = edge(compared, left, right, kind, tolerance, binary32_right=binary32_right)
    if aliased:
        check["comparison_scope"] = "generated mixed calibration spectra, parent IDs, weights and targets"
    if mixed:
        for field in ("y", "parent_weights"):
            a = np.asarray(a_output[field], dtype=np.float64)
            b = np.asarray(b_output[field], dtype=np.float64)
            if a.size == 0 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"{left} vs {right}: invalid mixture {field}")
            error = float(np.max(np.abs(a - b)))
            check[f"max_{field}_error"] = error
            if error > tolerance["atol"]:
                check["status"] = "fail"
    observed, expected = a_output.get("raw_fitted_axis"), b_output.get("raw_fitted_axis")
    if observed is not None or expected is not None:
        a = np.asarray(observed, dtype=np.float64)
        b = np.asarray(expected, dtype=np.float64)
        if a.ndim != 1 or a.size == 0 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"{left} vs {right}: invalid fitted axes")
        check["raw_axis_max_abs_error"] = float(np.max(np.abs(a - b)))
        check["raw_axis_rtol"] = axis_rtol
        if not np.allclose(a, b, atol=0.0, rtol=axis_rtol):
            check["status"] = "fail"
    return check



def _verify_cpp(method, case, primary, cpp, revision, receipt, as_reference):
    run, recipe = cpp["run"], cpp["recipe"]
    runtime = run["runtime"]
    recognized = is_cpp_pipeline_reference if as_reference else is_cpp_pipeline_method
    prediction = _prediction(case)
    stack = case.get("kind") == "stack"
    source = primary["run"]["runtime"]
    if prediction:
        source = prediction_runtime_identity(source)
    selection = case.get("kind") == "selection"
    folds = case.get("kind") == "folds"
    retention = not as_reference and case.get("kind") == "retention"
    diagnostics = case.get("kind") == "diagnostics"
    classification = _classification(case)
    r_selection = selection and recipe["language"] == "R"
    node = ("model" if r_selection else "test" if selection or folds or retention or classification
            else "learner" if prediction or stack else "diagnostic" if diagnostics else spectral_node(recipe))
    position = 1 if node in {"model", "learner", "augmenter"} or classification else 0
    r_host = recipe["language"] == "R"
    library = "native_sha256" if r_host else "methods_library_sha256" if diagnostics else "native_library_sha256"
    parameters = "steps" if r_selection else "parameters" if diagnostics else "params"
    source_revision = "methods_revision" if diagnostics else "library_revision"
    if (
        not revision or not recognized(recipe, run) or run["method"] != method or primary["run"]["method"] != method
        or run["scenario"] != (primary["run"]["scenario"] if as_reference else case["id"])
        or (not r_host and source.get(source_revision) != revision)
        or runtime.get("library_revision") != revision
        or not source.get(library) or runtime.get(library) != source[library]
        or primary["sha256"] != runtime["source_archive_sha256"]
        or runtime["source_archive_sha256"] != receipt["sourceArchiveSha256"]
        or cpp["datasetSha256"] != primary["datasetSha256"] or runtime["dataset_sha256"] != primary["datasetSha256"]
        or graph_shape(primary["recipe"], node) != graph_shape(
            {key: value for key, value in recipe.items() if key != "dag_campaigns"} if stack else recipe, node)
        or primary["recipe"]["pipeline"][position][parameters] != recipe["pipeline"][position][parameters]
        or (node == "domain-transform" and
            primary["recipe"]["pipeline"][0]["controller"] != recipe["pipeline"][0]["controller"])
        or (method == ENCODER_METHOD and (
            recipe["pipeline"][0].get("controller") != CPP_ENCODER_CONTROLLER
            or type(recipe["pipeline"][0].get("encoding_kind")) is not int
            or recipe["pipeline"][0]["encoding_kind"] != ENCODER_KINDS.get(primary["recipe"]["pipeline"][0]["operator"])
        ))
        or (node == "observer" and any(primary["recipe"]["pipeline"][0][key] != recipe["pipeline"][0][key]
                                       for key in ("operation", "blocks")))
    ):
        raise ValueError(f"{method}/{case['id']}: C++ run has different source, inputs or pipeline")
    if r_selection and not is_cpp_selection_pipeline(recipe, run):
        raise ValueError(f"{method}/{case['id']}: expected a native C++ selection pipeline")
    if folds:
        split = recipe["pipeline"][position]
        original = primary["recipe"]["pipeline"][position]
        if (split["operator"] != CPP_FOLDS_OPERATOR or split["adapter"] != original["adapter"]
                or split["method"] != f"splitters.{original['method']}"):
            raise ValueError(f"{method}/{case['id']}: C++ splitter used a different method or adapter")
    if classification and (recipe["pipeline"][position]["operator"] != CPP_CLASSIFICATION_OPERATOR
                           or any(recipe["pipeline"][position][key] != primary["recipe"]["pipeline"][position][key]
                                  for key in ("method", "operand", "observation"))
                           or runtime.get("effective_input_raw_f64le_sha256") != _raw_inputs(primary["dataset"])):
        raise ValueError(f"{method}/{case['id']}: expected the C++ classifier on the archived SDK graph and inputs")
    if retention and (recipe["pipeline"][position]["operator"] != CPP_RETENTION_OPERATOR
                      or primary["recipe"]["pipeline"][position]["method"] != method):
        raise ValueError(f"{method}/{case['id']}: expected a native C++ exclusion pipeline")
    if diagnostics:
        from benchmarks.cross_binding.diagnostics_live_evidence import profile

        original, candidate = primary["recipe"]["pipeline"][0], recipe["pipeline"][0]
        if (any(original[key] != candidate[key] for key in ("entry", "label"))
                or runtime["build_profile"] != profile(original["entry"])
                or any(runtime.get(key) != source.get(key) for key in
                       ("route", "methods_build_info", "methods_version", "entrypoint"))):
            raise ValueError(f"{method}/{case['id']}: different diagnostic route, operator or build")
    environment = (("sdk", "sdk_version", "sdk_revision", "sdk_source_sha256", "language_version", "n4m")
                   if r_host else PYTHON_SDK_IDENTITY)
    if diagnostics:
        environment = ("python", "sdk", "sdk_version", "sdk_revision", "sdk_source_dirty")
    if not stack and any(runtime.get(key) != source.get(key) for key in environment):
        raise ValueError(f"{method}/{case['id']}: C++ run used a different SDK environment")
    if stack:
        if (not as_reference or method != LINEAR or recipe["pipeline"][1]["operator"] != CPP_RIDGE_STACK_OPERATOR
                or runtime.get("original_workflow") != "dag-ml-nested-ridge-stack"
                or runtime.get("host") != "cpp" or runtime.get("sdk") != "dag-ml" or not runtime.get("sdk_version")
                or runtime.get("cold_replay") is not True or not runtime.get("dag_cli_sha256")
                or runtime.get("role_worker_sha256") != runtime["native_probe_sha256"]):
            raise ValueError(f"{method}/{case['id']}: missing the cold-replayed C++ stack schedule")
        check_campaigns(cpp)
    if prediction:
        inputs = runtime.get("effective_input_sha256")
        expected = source.get("effective_input_sha256")
        replay = runtime.get("input_replay", {})
        matched = inputs == expected if expected else replay.get("sourceArchiveSha256") == primary["sha256"]
        if not matched or not inputs or set(inputs) != {"x_train", "y_train", "x_eval"}:
            raise ValueError(f"{method}/{case['id']}: C++ prediction used different effective inputs")
        if workflow := runtime.get("original_workflow"):
            if not as_reference or workflow != ORIGINAL_WORKFLOWS.get(method):
                raise ValueError(f"{method}/{case['id']}: unexpected original C++ workflow {workflow}")
            if workflow == "dag-ml-staged-selection" and not (
                recipe["pipeline"][-1].get("dag_recipe", {}).get("method_id") == method
                and runtime.get("dag_result", {}).get("winner")
            ):
                raise ValueError(f"{method}/{case['id']}: missing named DAG execution evidence")
    return {"name": "n4m", "language": "C++", "executionHost": "C++" if stack else recipe["language"], "symbol": method,
            "version": runtime["library_version"], "status": "measured", "executionRoute": "native_c_abi"}


def native_comparison(case, binding, cpp, *, workflow=None):
    """Compare the archived binding to a C++ reference executed on the same recipe."""
    outputs = binding["outputs"], cpp["outputs"]
    kind = case.get("kind")
    if kind == "classification":
        # Every binding field, labels included, must be reproduced exactly.
        check = classification_check(cpp, binding, 0.0, "cpp", "binding")
        return check, CLASS_LABELS, check["fields"][0]["different_labels"]
    if kind == "stack":
        tolerance = case["tolerance"]
        fields = [
            {"output": name, "metric": "max_abs", "value": value, "tolerance": tolerance,
             "status": "pass" if value <= tolerance else "fail"}
            for name, value in stack_deltas({"result": binding}, {"result": cpp}).items()
        ]
        maximum = max(field["value"] for field in fields)
        check = {"status": "pass" if maximum <= tolerance else "fail", "tolerance": tolerance, "fields": fields}
        return check, "Maximum absolute prediction difference", maximum
    if _prediction(case):
        tolerance = (ORIGINAL_WORKFLOW_TOLERANCE
                     if workflow in {"dag-ml-staged-selection", "native-ridge-fits-and-affine-compression"} else 0.0)
        check = recompute({"left": "binding", "right": "cpp", "metric": "max_abs", "tolerance": tolerance},
                          {"binding": binding, "cpp": cpp})
        return check, "Maximum absolute prediction difference", check["value"]
    if kind in {"selection", "folds", "diagnostics"}:
        check = compare_build_outputs(kind, *outputs)
        if kind == "selection":
            check["status"] = "pass" if outputs[0] == outputs[1] else "fail"
            return check, "Selected columns changed", check["membership_differences"]
        if kind == "folds":
            return check, "Fold assignments changed", check["membership_differences"]
        # Two hosts using the same build must reproduce all typed values exactly.
        check["status"] = "pass" if outputs[0] == outputs[1] else "fail"
        return check, "Maximum absolute diagnostic difference", check["max_abs_error"]
    check = spectral_comparison({"binding": binding, "reference": cpp},
                                "binding", "reference", "pipeline_vs_native_cpp", {"atol": 0.0, "rtol": 0.0})
    return check, "Max absolute spectral difference", check["max_abs_error"]


def staged_cpp_reference(method, case, primary, cpp):
    """The operand and receipt of a C++ SDK reference sealed beside its binding run and staged with it."""
    receipt = {"sourceArchiveSha256": primary["sha256"]}
    revision_key = "methods_revision" if case.get("kind") == "diagnostics" else "library_revision"
    operand = _verify_cpp(method, case, primary, cpp, primary["run"]["runtime"][revision_key], receipt, True)
    comparison, _, _ = native_comparison(case, primary["result"], cpp["result"],
                                          workflow=cpp["run"]["runtime"].get("original_workflow"))
    return operand, {**receipt, "comparison": comparison}


def _rebase_classification_library(method, case, row, record, cpp, tolerance, against="the n4m C++ pipeline", operand="n4m-cpp-pipeline"):
    """Recompute a third-party classifier row against the C++ run that becomes the canonical reference.

    The matched projection compared the package with the portable pipeline, which this case proves identical to the
    C++ run. A row keeps no check from an edge against another operand, so the sealed third-party archive is compared
    with the C++ result itself at the declared tolerance of the field, labels exact.
    """
    if (record["run"]["method"] != method or record["run"]["role"] != "third_party"
            or record["datasetSha256"] != cpp["datasetSha256"]):
        raise ValueError(f"{method}/{case['id']}: the third-party archive is not a run of the C++ scope's dataset")
    check = classification_check(cpp["result"], record["result"], tolerance, operand, record["run"]["scenario"])
    if len(check["fields"]) == 1:
        delta = {"metric": f"{CLASS_LABELS} vs {against}", "value": check["fields"][0]["different_labels"]}
    else:
        delta = {"metric": f"Maximum per-class output difference vs {against}",
                 "value": check["max_absolute_difference"]}
    if check["status"] == "pass":
        row.update(referenceCheck="pass", externalWarning=False)
    else:
        row["referenceCheck"] = "informational" if row.get("externalWarning") else "fail"
    # A documented external difference keeps its numeric row and the tolerance the field was measured against.
    delta["tolerance"] = tolerance
    row["referenceDelta"] = delta
    row["note"] = f"{row['note']} · Compared with {against} run: {describe_classification(check)}"


def _rebase_prediction_library(method, case, row, record, cpp):
    """Recompute a prediction library row against the C++ run that becomes the canonical reference.

    The slot compared the library with the archived Python reference, which this case proves equal to the C++
    run only within its tolerance. The row keeps the profile's own warning and note: only the check and the delta
    are measured again, against the canonical operand.
    """
    from benchmarks.cross_binding.prediction_library_evidence import (
        block_widths,
        compare_library,
    )

    if (record["run"]["method"] != method or record["run"]["role"] != "third_party"
            or record["datasetSha256"] != cpp["datasetSha256"]):
        raise ValueError(f"{method}/{case['id']}: the third-party archive is not a run of the C++ scope's dataset")
    learner = record["recipe"]["pipeline"][-1]
    (left,), (right,) = record["result"]["outputs"], cpp["result"]["outputs"]
    if "operator" in learner:
        delta, status = compare_library(method, left, right, learner["operator"],
                                        block_widths(record["recipe"], record["dataset"]))
    else:
        # An R SDK library archive names its package call and its row already carries the warning of its profile.
        delta, status = compare_library(method, left, right, warned=bool(row.get("externalWarning")))
    if status == "informational" and not row.get("externalWarning"):
        raise ValueError(f"{method}/{case['id']}: the profile warns but the row does not")
    row.update(referenceCheck=status, referenceDelta=delta)


def _rebase_diagnostic_library(method, case, row, record, cpp):
    """Compare the archived alternative with the typed fields of the canonical C++ result."""
    run = record["run"]
    if (run["method"] != method or run["scenario"] != cpp["run"]["scenario"]
            or run["role"] not in {"reference", "third_party"} or record["datasetSha256"] != cpp["datasetSha256"]):
        raise ValueError(f"{method}/{case['id']}: unmatched diagnostic alternative")
    (alternative,), (canonical,) = (operand["result"]["outputs"] for operand in (record, cpp))
    checks = compare_diagnostic_outputs(alternative, canonical)
    passed = all(check["status"] == "pass" for check in checks)
    warning = bool(row.get("externalWarning")) and not passed
    status = "pass" if passed else "informational" if warning else "fail"
    row.update(referenceCheck=status, externalWarning=warning,
               referenceDelta={"metric": "Largest absolute diagnostic field difference",
                               "value": max(check["max_absolute_error"] for check in checks)})


def _project(method, case, scenario, primary, reference, revision, related=None, libraries=()):
    # The declared field tolerance is read before the staged class outputs are replaced by the C++ comparison.
    library_tolerance = _declared_tolerance(case) if _classification(case) and libraries else None
    scenario_reference = _verify_cpp(method, case, primary, reference, revision, case["cppReference"], True)
    workflow = reference["run"]["runtime"].get("original_workflow")
    comparison, metric, value = native_comparison(case, primary["result"], reference["result"], workflow=workflow)
    if comparison != case["cppReference"]["comparison"]:
        raise ValueError(f"{method}/{case['id']}: C++ reference comparison differs from its archives")
    native = scenario["native"]
    previous_reference = case["reference"]
    previous_scenario = case.pop("referenceScenario", None)
    if previous_reference != case["cppReference"]["archive"]:
        control = {"archive": previous_reference, "comparison": case["comparison"], "measurement": scenario["reference"]}
        if previous_scenario is not None:
            control["referenceScenario"] = previous_scenario
        case["scientificControl"] = control
    # The verified C++ operand uses the primary run's scenario.
    case["reference"] = case["cppReference"]["archive"]
    case.pop("standaloneControl", None)
    case["tolerance"] = comparison["tolerance"] if workflow else 0.0
    case.pop("relativeTolerance", None)
    delta = {"metric": metric, "value": value, "tolerance": case["tolerance"]}
    case["comparison"] = {"metric": "max_abs" if _prediction(case) else metric,
                          "value": value, "status": comparison["status"]}
    if _classification(case):
        case["classOutputs"] = comparison["fields"]
    if case.get("kind") == "stack":
        case["stackOutputs"] = comparison["fields"]
    scenario["reference"] = scenario_reference
    if comparison["status"] == "pass" and primary["result"]["outputs"] == reference["result"]["outputs"]:
        scenario["portableMatchesCpp"] = True
    scenario["status"] = native["referenceCheck"] = comparison["status"]
    native["referenceDelta"] = delta
    for row in [*scenario["variants"], *scenario["libraries"]]:
        if row.get("referenceArchiveSha256") != reference["sha256"]:
            row.pop("referenceCheck", None)
            row.pop("referenceDelta", None)
    if libraries:
        if len(libraries) != len(scenario["libraries"]):
            raise ValueError(
                f"{method}/{case['id']}: {len(scenario['libraries'])} library rows and {len(libraries)} archives")
        for row, record in zip(scenario["libraries"], libraries, strict=True):
            if _classification(case):
                _rebase_classification_library(method, case, row, record, reference, library_tolerance)
            elif case.get("kind") == "diagnostics":
                _rebase_diagnostic_library(method, case, row, record, reference)
            else:
                _rebase_prediction_library(method, case, row, record, reference)
    if related is not None:
        if (related["run"]["method"] != method or related["run"]["role"] != "reference"
                or related["datasetSha256"] != reference["datasetSha256"]
                or graph_shape(related["recipe"], "learner") != graph_shape(reference["recipe"], "learner")):
            raise ValueError(f"{method}/{case['id']}: different third-party dataset, recipe or operation")
        difference = recompute({"left": "library", "right": "cpp", "metric": "rmse_rel", "tolerance": 0.0},
                               {"library": related["result"], "cpp": reference["result"]})
        measurement = dict(case.pop("scientificControl")["measurement"],
                           referenceCheck="informational",
                           referenceDelta={"metric": "Relative RMSE", "value": difference["value"]})
        scenario["libraries"].append(measurement)
        case.setdefault("libraryArchives", []).append({"path": previous_reference, "label": "multiblock archive"})
    scenario["basisNote"] = {
        "dag-ml-staged-selection": "DAG-ML scheduled the archived stages and the n4m C++ controller executed the fits.",
        "native-ridge-fits-and-affine-compression": "The SDK ran the archived stack schedule with n4m C++ Ridge fits and affine compression.",
        "native-affine-compression": "The SDK ran the n4m C++ affine compression procedure.",
        "dag-ml-nested-ridge-stack": "DAG-ML scheduled the calibration and held-out predictions with native C++ fits.",
    }.get(workflow, "The SDK pipeline executed the n4m C++ probe on the same inputs as the binding.")


def _matched_local_mixup(primary, reference):
    """Match one complete SDK augmentation batch to the independent LocalMixup controller."""
    if primary["run"]["method"] != "augmentation.mixup.local_mixup":
        return False
    native, independent = primary["recipe"], reference["recipe"]
    if any(recipe["language"] != "Python" or recipe["engine"] not in IN_N4A_SDK_ENGINES or len(recipe["pipeline"]) != 3
           for recipe in (native, independent)) or native.get("compute_dtype") != "float64":
        return False
    control, method, observer = native["pipeline"]
    external_control, oracle, external_observer = independent["pipeline"]
    return (
        control == {"id": "sample-control", "operator": "sample_augmentation",
                    "params": {"count": 1, "selection": "all", "variation_scope": "batch"}}
        and external_control == {"id": "sample-control", "operator": "qualification_mix_calibration"}
        and observer == {"id": "observer", "operator": SDK_MIXTURE_CAPTURE}
        and external_observer == {"id": "observer", "operator": "qualification_capture_mixed_calibration"}
        and method["id"] == oracle["id"] == "augmenter"
        and method["method"] == oracle["method"] == primary["run"]["method"]
        and method["operator"] == "n4m.roles.LocalMixup" and oracle["operator"] == "scipy_reference.PCG64Mixup"
        and method["params"] == oracle["params"] and type(method["params"].get("seed")) is int
    )


def external_comparisons(case, primary, cpp, reference, *, matched_final_refit=False):
    """Measure portable C++ against both its binding and the scientific reference."""
    prediction = _prediction(case)
    selection = case.get("kind") == "selection"
    folds = case.get("kind") == "folds"
    retention = case.get("kind") == "retention"
    diagnostics = case.get("kind") == "diagnostics"
    r_selection = selection and primary["recipe"]["language"] == "R"
    node = ("model" if r_selection else "test" if selection or folds or retention or _classification(case)
            else "learner" if prediction else "diagnostic" if diagnostics else spectral_node(primary["recipe"]))
    source_scenario = primary["run"]["scenario"]
    reference_scenario = case.get("referenceScenario", source_scenario) if _classification(case) else source_scenario
    # A stock R SDK run adopted as the reference is an R-native graph: its structure was verified against the scope's graph when
    # it was staged, so only a graph of the same language is compared by shape. Its binary64 rows are compared at the
    # binary32 storage of the C++ operand, as the staged comparison of the Methods operand declares.
    adopted = is_adopted_reference(reference)
    if (
        reference["run"]["role"] != "reference" or reference["run"]["mode"] != "in-n4a"
        or reference["run"]["method"] != primary["run"]["method"]
        or reference["run"]["scenario"] != reference_scenario
        or reference["datasetSha256"] != primary["datasetSha256"]
        or (not adopted and not matched_final_refit
            and graph_shape(primary["recipe"], node) != graph_shape(reference["recipe"], node)
            and not (case.get("partition") == MIXED_CALIBRATION and _matched_local_mixup(primary, reference)))
        or (node == "observer" and any(primary["recipe"]["pipeline"][0][key] != reference["recipe"]["pipeline"][0][key]
                                       for key in ("operation", "blocks")))
        or (prediction and primary["run"]["runtime"].get("effective_input_sha256")
            != reference["run"]["runtime"].get("effective_input_sha256"))
    ):
        raise ValueError(f"{case['id']}: external archive has a different operation, method or input")
    if primary["run"]["method"] == ENCODER_METHOD:
        original, comparator = (record["recipe"]["pipeline"][0] for record in (primary, reference))
        kind = ENCODER_KINDS.get(original["operator"])
        if (kind not in {0, 1} or comparator["operator"] != (LVSE_REFERENCE if kind == 0 else GCU_REFERENCE)
                or comparator.get("controller") != CPP_ENCODER_CONTROLLER or original["params"] != comparator["params"]):
            raise ValueError(f"{case['id']}: the reference ran different spectral encoding settings")
    results = {"cpp": cpp["result"], "reference": reference["result"], "binding": primary["result"]}
    if _classification(case):
        return {
            "referenceComparison": classification_check(cpp["result"], reference["result"],
                                                        _declared_tolerance(case), "cpp", "reference"),
            "bindingComparison": classification_check(cpp["result"], primary["result"], 0.0, "cpp", "binding"),
        }
    if diagnostics:
        original, comparator = primary["recipe"]["pipeline"][0], reference["recipe"]["pipeline"][0]
        if any(original[key] != comparator[key] for key in ("entry", "label", "parameters")):
            raise ValueError(f"{case['id']}: diagnostic reference has different parameters")
        (actual,), (expected,), (binding,) = (results[name]["outputs"] for name in ("cpp", "reference", "binding"))
        checks = compare_diagnostic_outputs(actual, expected)
        conformance = {"status": "pass" if actual == binding else "fail"}
        if original["entry"] == "diagnostics.explain.model_agnostic" and original["parameters"]["model"] == "ridge":
            binding_checks = compare_diagnostic_outputs(actual, binding)
            conformance = {"status": "pass" if all(edge["status"] == "pass" for edge in binding_checks) else "fail",
                           "max_abs_error": max(edge["max_absolute_error"] for edge in binding_checks),
                           "fields": binding_checks,
                           "basis": "C++ n4m Ridge and Python sklearn Ridge predictors with the same fit inputs and alpha"}
        return {
            "referenceComparison": {
                "status": "pass" if all(check["status"] == "pass" for check in checks) else "fail",
                "max_abs_error": max(check["max_absolute_error"] for check in checks),
                "fields": checks,
            },
            "bindingComparison": conformance,
        }
    if r_selection:
        from benchmarks.cross_binding.run_selection_pipeline_qualification import (
            check_projection,
            compare_runs,
        )

        dataset = primary["dataset"]
        runs = {name: {"id": name, **result} for name, result in results.items()}
        if not all(check_projection(run, dataset)["passed"] for run in runs.values()):
            raise ValueError(f"{case['id']}: invalid held-out spectral projection")
        comparisons = {}
        for right in ("reference", "binding"):
            rows = {row["kind"]: row for row in compare_runs(
                runs["cpp"], runs[right], dataset["evaluate"]["sample_ids"])}
            difference = rows["prediction"]["max_absolute_difference"]
            tolerance = case["predictionTolerance"] if right == "reference" else 0.0
            comparisons[f"{right}Comparison"] = {
                "status": "pass" if rows["selection"]["passed"] and rows["selection_order"]["passed"]
                and difference <= tolerance else "fail",
                "value": rows["selection"]["membership_differences"],
                "selectionOrderEqual": rows["selection_order"]["passed"],
                "predictionDifference": difference,
                "predictionTolerance": tolerance,
            }
        return comparisons
    if folds:
        outputs = results["cpp"]["outputs"]
        comparisons = {}
        for right in ("reference", "binding"):
            target = results[right]["outputs"]
            outcome = compare_fold_outputs(outputs, target)
            passed = outcome["passed"] if right == "reference" else outputs == target
            comparisons[f"{right}Comparison"] = {
                "status": "pass" if passed else "fail", "value": outcome["membership_differences"],
                "orderDifferences": outcome["order_differences"],
            }
        return comparisons
    if selection or retention:
        (output,) = results["cpp"]["outputs"]
        (binding,) = results["binding"]["outputs"]
        (control,) = results["reference"]["outputs"]
        compare = compare_retention if retention else compare_selection
        outcome = compare(output, control)
        conformance = compare(output, binding)
        return {
            "referenceComparison": {"status": "pass" if outcome["passed"] else "fail",
                                    "value": outcome["membership_differences"]},
            "bindingComparison": {"status": "pass" if output == binding else "fail",
                                  "value": conformance["membership_differences"]},
        }
    (output,) = results["cpp"]["outputs"]
    for operand in ("reference", "binding"):
        (compared,) = results[operand]["outputs"]
        if any(output.get(key) != compared.get(key) for key in ("name", "partition")):
            raise ValueError(f"{case['id']}: C++ and {operand} expose different output roles")
    if prediction:
        metric = case["comparison"]["metric"]
        tolerance = case["comparison"]["tolerance"]
        return {
            "referenceComparison": recompute({"left": "cpp", "right": "reference", "metric": metric,
                                               "tolerance": tolerance}, results),
            "bindingComparison": recompute({"left": "cpp", "right": "binding", "metric": "max_abs",
                                             "tolerance": 0.0}, results),
        }
    rule = {"atol": case["tolerance"], "rtol": case.get("relativeTolerance", 0.0)}
    return {
        "referenceComparison": spectral_comparison(results, "cpp", "reference", "cpp_pipeline_vs_reference",
                                                   rule, axis_rtol=FITTED_AXIS_RTOL, binary32_right=adopted),
        "bindingComparison": spectral_comparison(results, "cpp", "binding", "cpp_pipeline_vs_binding",
                                                 {"atol": 0.0, "rtol": 0.0}),
    }


def verified_external_comparisons(method, case, primary, cpp, reference, revision, *, matched_final_refit=False):
    """Verify the sealed C++ and external computations of the same SDK scenario."""
    receipt = case["cppNative"]
    row = _verify_cpp(method, case, primary, cpp, revision, receipt, False)
    if reference["sha256"] != receipt["referenceArchiveSha256"]:
        raise ValueError(f"{method}/{case['id']}: C++ run lacks the matched external SDK reference")
    if (_prediction(case) and not primary["run"]["runtime"].get("effective_input_sha256")
            and cpp["run"]["runtime"].get("input_replay", {}).get("referenceArchiveSha256") != reference["sha256"]):
        raise ValueError(f"{method}/{case['id']}: reference input replay does not match the archive")
    measured = external_comparisons(case, primary, cpp, reference, matched_final_refit=matched_final_refit)
    if any(receipt[key] != value for key, value in measured.items()):
        raise ValueError(f"{method}/{case['id']}: C++ comparisons differ from their archives")
    return row, measured


def _project_external(method, case, scenario, primary, cpp, reference, revision, *, matched_final_refit=False):
    if scenario["reference"].get("standaloneControl"):
        raise ValueError(f"{method}/{case['id']}: C++ run lacks the matched external SDK reference")
    row, measured = verified_external_comparisons(
        method, case, primary, cpp, reference, revision, matched_final_refit=matched_final_refit,
    )
    external, conformance = measured["referenceComparison"], measured["bindingComparison"]
    metric = case["comparison"]["metric"]
    if _classification(case):
        delta = classification_delta(external, primary["recipe"]["pipeline"][-1].get("observation"))
        row["note"] = ("The native role runner fits each SDK fold and the full calibration. "
                       f"{describe_classification(external)} (absolute and relative tolerance {external['tolerance']:g}).")
    elif case.get("kind") == "diagnostics":
        delta = {"metric": "Max absolute diagnostic difference", "value": external["max_abs_error"]}
        row["note"] = "Field-specific tolerances apply. The diagnostic archive records the typed outputs."
        if basis := conformance.get("basis"):
            row["note"] += f" {basis}."
        if conformance["status"] == "pass":
            scenario["native"]["referenceDelta"] = delta.copy()
    elif case.get("kind") == "folds":
        delta = {"metric": metric, "value": external["value"], "tolerance": 0}
        row["note"] = (f"Within-fold order differences against the reference: {external['orderDifferences']}. "
                       "The validation checks train and validation membership by sample ID.")
    elif case.get("kind") == "retention":
        delta = {"metric": metric, "value": external["value"], "tolerance": 0}
        row["note"] = "The C++ filter supplies the calibration keep mask and the SDK verifies the untouched test partition."
    elif case.get("kind") == "selection":
        delta = {"metric": metric, "value": external["value"], "tolerance": 0}
        if "selectionOrderEqual" in external:
            row["score"] = {"metric": "Held-out RMSE", "value": cpp["result"]["metrics"]["rmse"]}
            rank = "matches" if external["selectionOrderEqual"] else "differs"
            row["note"] = (f"Selection order {rank}. Maximum held-out prediction difference "
                           f"{external['predictionDifference']:.2g} (tolerance {external['predictionTolerance']:g}).")
        else:
            row["note"] = "The C++ selector fits the calibration partition and the SDK projects the selected held-out columns."
    elif _prediction(case):
        delta = {"metric": metric, "value": external["value"], "tolerance": external["tolerance"]}
        scores = cpp["result"]["metrics"]
        score = scores.get("heldout_rmse", scores.get("rmse"))
        if score is not None:
            row["score"] = {"metric": "Held-out RMSE", "value": score}
        row["note"] = "The native probe fits on the calibration supplied by the SDK and predicts its requested rows."
    else:
        delta = {"metric": metric, "value": external["max_abs_error"]}
        if external["rtol"]:
            row["note"] = (f"Elementwise agreement uses |Δ| ≤ {external['atol']} + "
                           f"{external['rtol']} × |reference|.")
        else:
            delta["tolerance"] = external["atol"]
        if "raw_axis_max_abs_error" in external:
            row["note"] = (f"Maximum raw-axis difference {external['raw_axis_max_abs_error']:.3g}. "
                           f"Relative axis tolerance {external['raw_axis_rtol']:g}.")
        if "max_parent_weights_error" in external:
            row["note"] = (f"Both parent identities match. Maximum weight difference "
                           f"{external['max_parent_weights_error']:.3g} and target difference "
                           f"{external['max_y_error']:.3g}.")
    row.update(referenceCheck=external["status"], referenceDelta=delta)
    primary_row = scenario["native"]
    primary_row["cppCheck"] = conformance["status"]
    # The published binding checks already compare each host to the primary output.
    # The same delta applies to C++ only when it produced exactly those stored values.
    if conformance["status"] == "pass" and primary["result"]["outputs"] == cpp["result"]["outputs"]:
        scenario["portableMatchesCpp"] = True
        for binding in scenario["variants"]:
            if (binding.get("implementationType") == "binding" and binding.get("nativeDelta") is not None
                    and binding.get("nativeCheck") in {"pass", "fail"}):
                binding["cppCheck"] = binding["nativeCheck"]
    if (external["status"] == "fail" and conformance["status"] == "pass"
            and case["comparison"]["status"] == "fail" and case.get("reviewedLimit")
            and case["reviewedLimit"] == scenario.get("reviewedLimit")):
        row["reviewedReferenceLimit"] = case["reviewedLimit"]
    variants = scenario["variants"]
    links = case.setdefault("variantArchives", [])
    link = {"path": case["cppNative"]["archive"], "label": "n4m C++ pipeline archive"}
    # Stock-reference adoption reuses the C++ run and replaces the comparison.
    for index, (previous, archive) in enumerate(zip(variants, links, strict=True)):
        if archive["path"] == link["path"]:
            if previous.get("executionRoute") != "native_c_abi":
                raise ValueError(f"{method}/{case['id']}: conflicting use of the C++ archive")
            variants[index] = row
            links[index] = link
            return
    variants.append(row)
    links.append(link)


def stage_cpp_pipeline_replays(root, entries, campaigns):
    """Attach separately measured C++ operands to their unchanged primary and reference archives."""
    cases = {(method, case["id"]): case for method, entry in entries.items() for case in entry["cases"]}
    copied = 0
    for campaign in campaigns:
        source = campaign.resolve()
        index = json.loads((source / "index.json").read_bytes())
        for method, entry in index.items():
            for earlier in entry["cases"]:
                fields = [key for key in ("cppReference", "cppNative") if key in earlier]
                if not fields:
                    continue
                (key,) = fields
                case = cases[method, earlier["id"]]
                receipt = earlier[key]
                if case.get(key) == receipt:
                    continue
                if "cppReference" in case or "cppNative" in case:
                    raise ValueError(f"{method}/{case['id']}: a different C++ operand is already staged")
                anchors = {"native": receipt["sourceArchiveSha256"]}
                if key == "cppNative":
                    anchors["reference"] = receipt["referenceArchiveSha256"]
                for role, expected in anchors.items():
                    archive = (root / case[role]).resolve()
                    if not archive.is_relative_to(root) or sha256(archive.read_bytes()).hexdigest() != expected:
                        raise ValueError(f"{method}/{case['id']}: the {role} archive changed since the C++ run")

                relative = receipt["archive"]
                archive, target = (source / relative).resolve(), (root / relative).resolve()
                if (not archive.is_relative_to(source / method) or not target.is_relative_to(root / method)
                        or archive.suffix != ".n4a"):
                    raise ValueError(f"{method}/{case['id']}: invalid staged C++ archive path {relative}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open("rb") as payload, target.open("xb") as destination:
                    shutil.copyfileobj(payload, destination)
                if "referenceIdentity" in earlier:
                    identity = earlier["referenceIdentity"]
                    proof, target_proof = (source / identity["proof"]).resolve(), (root / identity["proof"]).resolve()
                    if not proof.is_relative_to(source / method) or not target_proof.is_relative_to(root / method):
                        raise ValueError(f"{method}/{case['id']}: invalid staged reference proof path")
                    content = proof.read_bytes()
                    if (sha256(content).hexdigest() != identity["sha256"]
                            or (target_proof.exists() and target_proof.read_bytes() != content)):
                        raise ValueError(f"{method}/{case['id']}: incompatible reference identity proof")
                    if not target_proof.exists():
                        target_proof.write_bytes(content)
                    case["referenceIdentity"] = identity
                case[key] = receipt
                copied += 1
    return copied


def apply_cpp_pipeline_runs(root, entries, revision, *, node="node"):
    """Install matched C++ operands, using each verified pair's revision for a local preview."""
    jobs = []
    sdk = root / "runtime/core/src/index.js"
    yaml = root / "runtime/yaml/index.js"
    for method, entry in entries.items():
        scenarios = {row["id"]: row for row in entry["scenarios"]}
        for case in entry["cases"]:
            if case.get("cppReference") and case.get("cppNative"):
                raise ValueError(f"{method}/{case['id']}: conflicting C++ operand roles")
            if case.get("cppReference") or case.get("cppNative"):
                if case.get("referenceIdentity"):
                    verify_receipt(root, method, case)
                jobs.append((method, case, scenarios[case["id"]]))
    pending = iter(jobs)
    while batch := list(islice(pending, 8)):
        paths = []
        for method, case, scenario in batch:
            receipt = case.get("cppReference") or case["cppNative"]
            names = [case["native"], receipt["archive"]]
            if "cppNative" in case or (scenario.get("reference") or {}).get("externalWarning"):
                names.append(case["reference"])
            if "cppReference" in case and (_classification(case) or _prediction(case) or case.get("kind") == "diagnostics"):
                names.extend(link["path"] for link in case.get("libraryArchives", ()))
            for name in names:
                path = (root / name).resolve()
                if not path.is_relative_to(root) or path.suffix != ".n4a":
                    raise ValueError(f"{method}/{case['id']}: invalid SDK archive path {name}")
                paths.append(path)
        records = iter(read_archives(paths, sdk, node, packaged_yaml=yaml))
        for method, case, scenario in batch:
            primary, cpp = next(records), next(records)
            expected_revision = revision or cpp["run"]["runtime"]["library_revision"]
            if "cppNative" in case:
                _project_external(method, case, scenario, primary, cpp, next(records), expected_revision)
            else:
                related = next(records) if (scenario.get("reference") or {}).get("externalWarning") else None
                third = ([next(records) for _ in case.get("libraryArchives", ())]
                         if _classification(case) or _prediction(case) or case.get("kind") == "diagnostics" else [])
                _project(method, case, scenario, primary, cpp, expected_revision, related, third)
