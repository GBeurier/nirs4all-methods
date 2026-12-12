# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run portable C++ as the tested node of matched SDK pipelines."""

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from benchmarks.cross_binding.classification_library_evidence import RECORD_KEYS
from benchmarks.cross_binding.cpp_pipeline_prediction import (
    replay_prediction,
    run_prediction,
)
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    PYTHON_SDK_IDENTITY,
    external_comparisons,
    native_comparison,
    spectral_node,
)
from benchmarks.cross_binding.cpp_pipeline_spectral import (
    RESAMPLER_OPERATOR,
    missing_resampler_options,
    run_spectral_pipeline,
    uses_specialized_spectral_adapter,
)
from benchmarks.cross_binding.diagnostic_live_cases import SO_PLS_HOLDOUT_CONTROL
from benchmarks.cross_binding.matched_classification_evidence import (
    expose_discriminant_reference,
)
from benchmarks.cross_binding.matched_route_evidence import read_runs
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_CLASSIFICATION_OPERATOR,
    CPP_DOMAIN_CONTROLLERS,
    CPP_ENCODER_CONTROLLER,
    CPP_EXTERNAL_PARAMETER_CONTROLLER,
    CPP_FOLDS_OPERATOR,
    CPP_METHOD_BASIS,
    CPP_MULTIBLOCK_OBSERVATIONS,
    CPP_PREDICTION_OPERATOR,
    CPP_REFERENCE_BASIS,
    CPP_RETENTION_OPERATOR,
    CPP_SELECTION_ENTRYPOINT,
    CPP_SELECTION_OPERATOR,
    ENCODER_KINDS,
    ENCODER_METHOD,
    LVSE_REFERENCE,
    MIXED_CALIBRATION,
    SDK_MIXTURE_CAPTURE,
    classification_check,
    collect,
    path_key,
    prediction_runtime_identity,
    read_archive,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.reference_identity_proof import PROOF_NAME, proven_cases
from benchmarks.cross_binding.run_r_prediction_qualification import (
    MBPLS_PROFILES,
)
from benchmarks.cross_binding.run_r_prediction_qualification import (
    run_r as run_r_prediction,
)
from benchmarks.cross_binding.run_selection_pipeline_qualification import (
    r_environment,
    run_r,
)
from benchmarks.cross_binding.run_transform_qualification import (
    missing_splice_options,
    runtime_versions,
)


def _eligible(case, archive, revision):
    source = archive["run"]["runtime"]
    if case.get("kind") in {None, "prediction"}:
        if archive["recipe"]["language"] == "R":
            return (archive["run"]["method"] in MBPLS_PROFILES
                    and bool(source.get("effective_input_sha256")))
        source = prediction_runtime_identity(source)
    same_build = source.get("library_revision") == revision
    executed = archive["run"]["mode"] == "in-n4a" and archive["run"]["role"] in {"binding", "methods"}
    if not same_build or not executed or case.get("exploratory") or len(archive["result"]["outputs"]) != 1:
        return False
    pipeline = archive["recipe"].get("pipeline", [])
    if case.get("kind") in {None, "prediction"}:
        return (len(pipeline) == 2 and pipeline[-1].get("id") == "learner"
                and pipeline[-1].get("operator", "").startswith("n4m.roles.")
                and pipeline[-1].get("qualification_route") in {None, "sdk"}
                and not pipeline[-1].get("sdk_adapter")
                and archive["recipe"].get("compute_dtype") == "float64"
                and bool(source.get("effective_input_sha256") or source.get("sdk_git_commit")))
    if case.get("partition") in {"generated_calibration", MIXED_CALIBRATION}:
        observers = ({"qualification_capture_mixed_calibration", SDK_MIXTURE_CAPTURE}
                     if case["partition"] == MIXED_CALIBRATION else {"qualification_capture_augmented_calibration"})
        return (spectral_node(archive["recipe"]) == "augmenter"
                and pipeline[1].get("id") == "augmenter"
                and pipeline[1].get("operator", "").startswith("n4m.roles.")
                and pipeline[2].get("operator") in observers
                and (case["partition"] == MIXED_CALIBRATION or archive["recipe"].get("compute_dtype") == "float64"))
    if spectral_node(archive["recipe"]) == "observer":
        return (archive["run"]["method"], pipeline[0].get("operator"),
                pipeline[0].get("operation")) in CPP_MULTIBLOCK_OBSERVATIONS
    if len(pipeline) != 2 or pipeline[1].get("operator") != "qualification_capture_spectra":
        return False
    step = pipeline[0]
    operator = step.get("operator", "")
    if step.get("controller") == CPP_EXTERNAL_PARAMETER_CONTROLLER:
        return (step.get("id") == "domain-transform" and archive["run"]["method"] == "preprocessing.orthogonalization.epo"
                and operator == "n4m.domain_adaptation.orthogonalization.EPO")
    if step.get("controller") == CPP_ENCODER_CONTROLLER:
        return (step.get("id") == "domain-transform" and archive["run"]["method"] == ENCODER_METHOD
                and operator in ENCODER_KINDS and pipeline[1].get("output") == "component_scores")
    if step.get("controller") in CPP_DOMAIN_CONTROLLERS:
        return step.get("id") == "domain-transform" and operator.startswith("n4m.roles.")
    # A splice archive that leaves native options implicit cannot attest what the
    # SDK ran, so it stays outside the profile instead of inheriting defaults.
    explicit_splice = operator == "MethodsSdkSplice" and not missing_splice_options(step.get("params", {}))
    # The SDK resampler controller hands over its stored binary32 matrices instead of
    # a float64 view; the run checks that those bits equal the archived inputs.
    explicit_resampler = operator == RESAMPLER_OPERATOR and not missing_resampler_options(step.get("params", {}))
    return (step.get("id") == "transform" and "controller" not in step
            and (operator.startswith("n4m.roles.") or explicit_splice or explicit_resampler)
            and (archive["recipe"].get("compute_dtype") == "float64" or explicit_resampler))


def _measure_case(method, case, primary, reference, inputs, build, sdk_runtime):
    as_reference = reference is None
    runtime = primary["run"]["runtime"]
    if case.get("kind") in {None, "prediction"}:
        runtime = prediction_runtime_identity(runtime)
    if runtime.get("native_library_sha256") != build["metadata"]["library_sha256"]:
        raise ValueError(f"{method}/{case['id']}: SDK and C++ runs use different library builds")
    cpp = (run_prediction(method, primary, reference, inputs, build, sdk_runtime) if case.get("kind") in {None, "prediction"}
           else run_spectral_pipeline(method, primary, inputs, build, sdk_runtime, as_reference=as_reference))
    if as_reference:
        return _measure_cpp_reference(case, primary, cpp)

    measured = external_comparisons(case, primary, {"result": cpp}, reference)
    if uses_specialized_spectral_adapter(primary) and measured["bindingComparison"]["status"] != "pass":
        raise ValueError(f"{method}/{case['id']}: C++ and the matched spectral binding differ")
    verdict = measured["referenceComparison"]["status"]
    if (verdict == "fail" and case.get("reviewedLimit") and case["comparison"]["status"] == "fail"
            and measured["bindingComparison"]["status"] == "pass"):
        verdict = "reviewed_limit"
    return cpp, {"sourceArchiveSha256": primary["sha256"], **measured,
                 "referenceArchiveSha256": reference["sha256"]}, verdict


def _measure_cpp_reference(case, primary, cpp):
    cpp.update(role="reference", id="cpp-sdk-reference")
    cpp["runtime"]["evidence_basis"] = CPP_REFERENCE_BASIS
    comparison, _, _ = native_comparison(case, primary["result"], cpp)
    return cpp, {"sourceArchiveSha256": primary["sha256"], "comparison": comparison}, comparison["status"]


def _r_cpp_environment(args, library, source):
    if not (args.r_sdk_source and args.cpp_role_runner):
        raise ValueError("R C++ pipelines require --r-sdk-source and --cpp-role-runner")
    env = r_environment(library, args.r_sdk_source, source["sdk_revision"])
    env["N4M_QUALIFICATION_CPP_ROLE_RUNNER"] = str(args.cpp_role_runner)
    if env["N4M_QUALIFICATION_R_SDK_HASH"] != source["sdk_source_sha256"]:
        raise ValueError("The pinned R SDK source differs from the matched archive")
    return env


def _selection_runtime(args, library, source):
    env = _r_cpp_environment(args, library, source)
    driver = SimpleNamespace(
        rscript=args.rscript, native_sha256=source["native_sha256"],
        r_sdk_version=source["sdk_version"], r_sdk_revision=source["sdk_revision"],
        sdk_hash=source["sdk_source_sha256"],
    )
    return driver, env


def _python_selection(scenario, dataset, recipe, build):
    from benchmarks.cross_binding.run_selector_qualification import sdk_select

    metadata = build["metadata"]
    probe = {
        "executable": str(build["probe"]), "library": str(build["library_path"]),
        "revision": metadata["library_revision"], "version": metadata["library_version"],
    }
    output, engine, _ = sdk_select(scenario, dataset, recipe, native_probe=probe)
    return output, engine


def _selection_case(args, method, case, primary, reference, build, sdk_runtime):
    source = primary["run"]["runtime"]
    r_host = primary["recipe"]["language"] == "R"
    metadata = build["metadata"]
    fingerprint = "native_sha256" if r_host else "native_library_sha256"
    if source.get(fingerprint) != metadata["library_sha256"]:
        raise ValueError(f"{method}/{case['id']}: SDK and C++ runs use different library builds")
    recipe = copy.deepcopy(primary["recipe"])
    scenario, dataset = case["id"], primary["dataset"]
    plan = {"id": "cpp-sdk-method", "role": "methods", "recipe": recipe}
    if r_host:
        driver, env = _selection_runtime(args, build["library_path"], source)
        recipe["pipeline"][1]["entrypoint"] = CPP_SELECTION_ENTRYPOINT
        (cpp,) = run_r(driver, env, dataset, [plan], method, scenario)
    else:
        if any(source.get(field) != value for field, value in sdk_runtime.items()):
            raise ValueError(f"{method}/{scenario}: C++ selection requires the archived Python SDK environment")
        recipe["pipeline"][0]["operator"] = CPP_SELECTION_OPERATOR
        output, engine = _python_selection(scenario, dataset, recipe, build)
        cpp = {**plan, "mode": "in-n4a", "outputs": [output], "runtime": {
            **sdk_runtime, **metadata, "engine_receipt": engine, "evidence_basis": CPP_METHOD_BASIS,
            "implementation_language": "C++", "build_profile": "dev-release",
            "native_library_sha256": metadata["library_sha256"],
        }}
    return _matched_measurement(method, case, primary, reference, cpp)


def _matched_measurement(method, case, primary, reference, cpp):
    cpp["runtime"].update(source_archive_sha256=primary["sha256"], dataset_sha256=primary["datasetSha256"])
    if reference is None:
        return _measure_cpp_reference(case, primary, cpp)
    measured = external_comparisons(case, primary, {"result": cpp}, reference)
    if measured["bindingComparison"]["status"] != "pass":
        raise ValueError(f"{method}/{case['id']}: C++ and the matched binding produced different outputs")
    return (cpp, {"sourceArchiveSha256": primary["sha256"], "referenceArchiveSha256": reference["sha256"],
                   **measured}, measured["referenceComparison"]["status"])


def _r_prediction_case(args, method, case, primary, reference, build):
    source = primary["run"]["runtime"]
    if source.get("native_sha256") != build["metadata"]["library_sha256"]:
        raise ValueError(f"{method}/{case['id']}: R SDK and C++ runs use different library builds")
    env = _r_cpp_environment(args, build["library_path"], source)
    recipe = copy.deepcopy(primary["recipe"])
    recipe["pipeline"][-1].update(call=CPP_PREDICTION_OPERATOR, method=method)
    plan = [{"id": "cpp-sdk-method", "role": "methods", "recipe": recipe}]
    (cpp,) = run_r_prediction(args.rscript, env, primary["dataset"], plan, method, case["id"])
    runtime = cpp["runtime"]
    fields = ("sdk", "sdk_version", "language_version", "sdk_revision", "sdk_source_sha256",
              "n4m", "native_sha256", "effective_input_sha256")
    if (any(runtime.get(field) != source.get(field) for field in fields)
            or runtime.get("library_revision") != build["metadata"]["library_revision"]):
        raise ValueError(f"{method}/{case['id']}: R C++ run has a different runtime or input")
    cpp["runtime"].update(evidence_basis=CPP_METHOD_BASIS, implementation_language="C++", build_profile="dev-release")
    return _matched_measurement(method, case, primary, reference, cpp)


def _replay_r_prediction(args, record, build, route):
    run = record["run"]
    runtime = run["runtime"]
    env = _r_cpp_environment(args, build["library_path"], runtime)
    plan = [{"id": route, "role": run["role"], "recipe": record["recipe"]}]
    (fresh,) = run_r_prediction(args.rscript, env, record["dataset"], plan, run["method"], run["scenario"])
    if (any(fresh["runtime"][key] != runtime[key] for key in fresh["runtime"])
            or any(fresh[key] != record["result"][key] for key in ("outputs", "metrics"))):
        raise ValueError(f"{run['method']}/{run['scenario']}: the C++ R prediction archive failed exact replay")


def _run_discrete(kind, scenario, dataset, recipe, runner):
    if kind == "retention":
        from benchmarks.cross_binding.run_filter_qualification import sdk_filter

        output, engine, _ = sdk_filter(scenario, dataset, recipe, native_runner=runner)
        return [output], engine
    from benchmarks.cross_binding.run_splitter_qualification import sdk_split

    outputs, engine, _ = sdk_split(scenario, dataset, recipe, native_runner=runner)
    return outputs, engine


def _discrete_case(kind, method, case, primary, reference, build, sdk_runtime):
    source = primary["run"]["runtime"]
    metadata = build["metadata"]
    scenario = case["id"]
    if source.get("native_library_sha256") != metadata["library_sha256"]:
        raise ValueError(f"{method}/{scenario}: SDK and C++ runs use different library builds")
    if any(source.get(field) != value for field, value in sdk_runtime.items()):
        raise ValueError(f"{method}/{scenario}: C++ run requires the archived Python SDK environment")
    recipe = copy.deepcopy(primary["recipe"])
    operator = CPP_FOLDS_OPERATOR if kind == "folds" else CPP_RETENTION_OPERATOR
    recipe["pipeline"][0].update(method=method, operator=operator)
    outputs, engine = _run_discrete(kind, scenario, primary["dataset"], recipe, build["role_runner"])
    cpp = {"id": "cpp-sdk-method", "role": "methods", "mode": "in-n4a", "recipe": recipe, "outputs": outputs,
           "runtime": {**sdk_runtime, **metadata, "engine_receipt": engine, "evidence_basis": CPP_METHOD_BASIS,
                       "implementation_language": "C++", "build_profile": "dev-release",
                       "native_library_sha256": metadata["library_sha256"],
                       "native_probe_sha256": build["role_runner_sha256"]}}
    return _matched_measurement(method, case, primary, reference, cpp)


def _replay_discrete(kind, record, build):
    run = record["run"]
    outputs, engine = _run_discrete(kind, run["scenario"], record["dataset"], record["recipe"], build["role_runner"])
    if outputs != record["result"]["outputs"] or engine != run["runtime"]["engine_receipt"]:
        raise ValueError(f"{run['method']}/{run['scenario']}: the C++ {kind} archive failed exact replay")


def _classification_run(scenario, dataset, recipe, fields, build):
    from benchmarks.cross_binding.pipeline_qualification import raw_f64le_sha256
    from benchmarks.cross_binding.run_classification_qualification import (
        QualifiedClassifier,
        sdk_classify,
    )

    outputs, engine, _ = sdk_classify(scenario, dataset, recipe, fields, native_runner=build["role_runner"])
    observed = {key: raw_f64le_sha256(value) for key, value in QualifiedClassifier.effective_inputs.items()}
    expected = {"x_train": raw_f64le_sha256(dataset["fit"]["x"]), "y_train": raw_f64le_sha256(dataset["fit"]["y"]),
                "x_eval": raw_f64le_sha256(dataset["evaluate"]["x"])}
    if observed != expected:
        raise ValueError(f"{scenario}: the SDK full refit gave C++ other inputs than the archived matrices")
    return outputs, engine, observed


def _classification_case(method, case, primary, reference, build, sdk_runtime):
    """The archived SDK classification graph with the standalone C ABI role runner as its classifier."""
    source = primary["run"]["runtime"]
    metadata = build["metadata"]
    scenario = primary["run"]["scenario"]
    if source.get("native_library_sha256") != metadata["library_sha256"]:
        raise ValueError(f"{method}/{case['id']}: SDK and C++ runs use different library builds")
    if any(source.get(field) != sdk_runtime.get(field) for field in PYTHON_SDK_IDENTITY):
        raise ValueError(f"{method}/{case['id']}: C++ run requires the archived Python SDK environment")
    fields = tuple(output["name"] for output in primary["result"]["outputs"][1:])
    outputs, engine, inputs = _classification_run(scenario, primary["dataset"], primary["recipe"], fields, build)
    if source.get("effective_input_raw_f64le_sha256", inputs) != inputs or engine != source["engine_receipt"]:
        raise ValueError(f"{method}/{case['id']}: C++ received other inputs or ran another SDK engine")
    recipe = copy.deepcopy(primary["recipe"])
    recipe["pipeline"][-1].update(method=method, operator=CPP_CLASSIFICATION_OPERATOR)
    cpp = {"id": "cpp-sdk-method", "role": "methods", "mode": "in-n4a", "recipe": recipe, "outputs": outputs,
           "runtime": {**sdk_runtime, **metadata, "engine": recipe["engine"], "engine_receipt": engine,
                       "evidence_basis": CPP_METHOD_BASIS, "implementation_language": "C++",
                       "build_profile": "dev-release", "native_library_sha256": metadata["library_sha256"],
                       "native_probe_sha256": build["role_runner_sha256"],
                       "symbol": "n4m_estimator_fit + n4m_estimator_classes + n4m_estimator_predict_labels",
                       "effective_input_raw_f64le_sha256": inputs}}
    return _matched_measurement(method, case, primary, reference, cpp)


def _replay_classification(record, build):
    run = record["run"]
    fields = tuple(output["name"] for output in record["result"]["outputs"][1:])
    outputs, engine, inputs = _classification_run(run["scenario"], record["dataset"], record["recipe"], fields, build)
    if (outputs != record["result"]["outputs"] or engine != run["runtime"]["engine_receipt"]
            or inputs != run["runtime"]["effective_input_raw_f64le_sha256"]):
        raise ValueError(f"{run['method']}/{run['scenario']}: the C++ classification archive failed exact replay")


def _replay_selection(args, record, build, route):
    run = record["run"]
    if record["recipe"]["language"] != "R":
        output, engine = _python_selection(run["scenario"], record["dataset"], record["recipe"], build)
        if [output] != record["result"]["outputs"] or engine != run["runtime"]["engine_receipt"]:
            raise ValueError(f"{run['method']}/{run['scenario']}: the C++ Python SDK archive failed exact replay")
        return
    driver, env = _selection_runtime(args, build["library_path"], run["runtime"])
    plan = [{"id": route, "role": run["role"], "recipe": record["recipe"]}]
    (fresh,) = run_r(driver, env, record["dataset"], plan, run["method"], run["scenario"])
    expected_runtime = {key: value for key, value in run["runtime"].items()
                        if key not in {"source_archive_sha256", "dataset_sha256"}}
    if (fresh["outputs"] != record["result"]["outputs"] or fresh["metrics"] != record["result"]["metrics"]
            or fresh["runtime"] != expected_runtime):
        raise ValueError(f"{run['method']}/{run['scenario']}: the C++ R SDK archive failed exact replay")



def _with_proven_operand(scenario, identity):
    """The scenario with the canonical operand a verified identity proof establishes for its sealed reference."""
    return {**scenario, "canonicalReferenceOperand": "reference"} if identity else scenario


def _select(case, scenario, as_reference, kind, *, relabel=False, include_secondary=False):
    """Whether the case still lacks the C++ operand its canonical reference needs.

    ``relabel`` also takes a case that holds an operand in the opposite role. The new
    C++ run is measured again against the selected comparison.
    """
    if (case.get("partition") and not (kind == "spectra" and case["partition"] in {"generated_calibration", MIXED_CALIBRATION})
            or case.get("cppReference") and (as_reference or not relabel)
            or case.get("cppNative") and (not as_reference or not relabel)):
        return False
    if kind == "selection":
        if as_reference:
            return case.get("kind") == kind and case["language"] == "Python"
        return (case.get("kind") == kind and case["language"] in {"Python", "R"}
                and scenario.get("canonicalReferenceOperand") == "reference")
    if kind == "classification":
        return (case.get("kind") == kind and case["language"] == "Python" and not case.get("exploratory")
                and (as_reference or scenario.get("canonicalReferenceOperand") == "reference"))
    if case["language"] != "Python" and not (kind == "prediction" and case["language"] == "R"):
        return False
    if kind in {"folds", "retention", "diagnostics"}:
        return (case.get("kind") == kind and not case.get("exploratory")
                and (kind != "retention" if as_reference else
                     scenario.get("canonicalReferenceOperand") == "reference" or include_secondary))
    if kind == "prediction":
        comparison = case["comparison"]
        return (case.get("kind") in {None, "prediction"} and not case.get("exploratory")
                and comparison["metric"] in {"rmse_rel", "max_abs"} and "tolerance" in comparison
                and (as_reference or scenario.get("canonicalReferenceOperand") == "reference"))
    if case.get("kind") != "spectra":
        return False
    if as_reference:
        return not scenario.get("libraries")
    holdout_control = (
        case.get("outputKind") == "heldout_response_values"
        and (scenario.get("reference") or {}).get("symbol") == SO_PLS_HOLDOUT_CONTROL
    )
    lvse_control = (case.get("outputKind") == "component_scores"
                    and (scenario.get("reference") or {}).get("symbol") == LVSE_REFERENCE)
    return ((scenario.get("canonicalReferenceOperand") == "reference" or holdout_control or lvse_control or include_secondary)
            and "tolerance" in case
            and case["comparison"]["metric"] in {"Max absolute spectral difference", "Max absolute feature difference"})



def _refresh_classification_reference(args, stage, method, case, target, fresh, record):
    """Keep the matched third-party comparison bound to the exact C++ archive it compares."""
    if "matchedReceipt" not in case:
        return
    path = stage / case["matchedReceipt"]
    receipt = json.loads(path.read_bytes())
    comparisons = [(host, row) for host in receipt["hosts"] for row in host["comparisons"]
                   if row.get("comparison_kind") == "third_party_vs_cpp_reference"]
    if not comparisons:
        return
    old_sha = hashlib.sha256(target.read_bytes()).hexdigest()
    previous = read_archive(target, args.core_sdk, args.node)
    if any(previous[key] != record[key] for key in ("datasetSha256", "recipe", "result")):
        raise ValueError(f"{method}/{case['id']}: refreshed C++ reference changes the matched operand")
    new_sha = hashlib.sha256(fresh.read_bytes()).hexdigest()
    for host, row in comparisons:
        _, records = read_runs(stage / method, method, host, args.core_sdk, args.node)
        library_record = records[row["right"]]
        check = classification_check(record["result"], library_record["result"], row["tolerance"],
                                     row["left"], row["right"])
        if (row["cpp_reference_archive_sha256"] != old_sha
                or library_record["datasetSha256"] != record["datasetSha256"]
                or {key: row[key] for key in RECORD_KEYS} != check):
            raise ValueError(f"{method}/{case['id']}: stored comparison differs from the verified archives")
        row["cpp_reference_archive_sha256"] = new_sha
    temporary = path.with_suffix(".json.tmp")
    write_json(temporary, receipt)
    temporary.replace(path)


def campaign(args):
    source = args.preview.resolve()
    index = json.loads((source / "index.json").read_bytes())
    catalog = {row["id"]: row for row in json.loads(args.composition.read_bytes())["methods"]
               if row.get("canonicalReference")}
    methods = set(catalog)
    if args.method:
        methods &= set(args.method)
    if args.kind == "diagnostics":
        from benchmarks.cross_binding import cpp_pipeline_diagnostics
        build, sdk_runtime = {}, {}
    else:
        build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
        sdk_runtime = runtime_versions(build["library_path"])[1]
    if args.kind != "diagnostics" and (args.cpp_role_runner or args.kind == "retention"):
        executable = build["probe"] if args.kind == "retention" else args.cpp_role_runner
        build["role_runner"] = {
            "executable": str(executable), "library": str(build["library_path"]),
            "revision": args.revision, "version": build["metadata"]["library_version"],
        }
        build["role_runner_sha256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
    counts = Counter()
    methods_run = set()
    external_counts = Counter()
    outside_profile = Counter()
    witness_only = Counter()
    execution_errors = []
    with TemporaryDirectory(dir=args.out.parent) as work_dir:
        work = Path(work_dir)
        stage = work / "preview"
        copy_file = os.link if source.stat().st_dev == work.stat().st_dev else shutil.copy2
        shutil.copytree(source, stage, copy_function=copy_file)
        for method in sorted(methods & index.keys()):
            entry = index[method]
            metadata = catalog[method]
            as_reference = metadata["canonicalReference"]["kind"] == "native"
            measurements, published = [], []
            by_id = {scenario["id"]: scenario for scenario in metadata.get("pipelineScenarios", [])}
            canonical = metadata["canonicalReference"].get("measurement", {})
            if args.kind == "classification" and args.relabel_native and not as_reference and canonical.get("composition"):
                # The older owner-reference row hid the sealed R reference. Re-check
                # the actual archived callable and versions before changing the C++ role.
                prior = [case for case in entry["cases"] if case.get("cppReference")
                         and (not args.case or case["id"] in args.case)]
                refs = read_archives([source / case["reference"] for case in prior], args.core_sdk, args.node)
                for case, ref in zip(prior, refs, strict=True):
                    observed = {}
                    expose_discriminant_reference(observed, method, ref["recipe"], ref["run"]["runtime"])
                    if (ref["run"]["role"] == "reference" and all(
                        observed.get(key) == canonical[key] for key in ("composition", "version", "language")
                    )):
                        by_id[case["id"]] = {**by_id.get(case["id"], {}), "canonicalReferenceOperand": "reference"}
            # A sealed reference is the canonical operand although its archived label differs only when its own SDK run
            # attests the canonical callable and package versions that a fresh proof also reproduced exactly. A proof
            # without that attestation is a standalone witness: the case keeps its control and is reported, not closed.
            # The proofs are re-verified against the archives.
            witnessed = (proven_cases(args.reference_identity, source, method)
                         if args.reference_identity and args.kind == "spectra" and not as_reference else {})
            proven = {case_id: receipt for case_id, receipt in witnessed.items() if receipt["attested"]}
            witness_only[method] += len(witnessed) - len(proven)
            candidates = [case for case in entry["cases"]
                          if (not args.case or case["id"] in args.case)
                          and _select(case, _with_proven_operand(by_id.get(case["id"], {}), proven.get(case["id"])),
                                      as_reference, args.kind, relabel=args.relabel_native,
                                      include_secondary=args.include_secondary)]
            paths = [source / case["native"] for case in candidates]
            if not as_reference:
                paths.extend(source / case["reference"] for case in candidates)
            archives = read_archives(paths, args.core_sdk, args.node)
            primary_by_case = {case["id"]: archive for case, archive in zip(candidates, archives[:len(candidates)], strict=True)}
            for i, (case, archive) in enumerate(zip(candidates, archives[:len(candidates)], strict=True)):
                if args.kind in {"spectra", "prediction"} and not _eligible(case, archive, args.revision):
                    outside_profile[method] += 1
                    continue
                if args.kind == "spectra" and any(
                    archive["run"]["runtime"].get(key) != sdk_runtime.get(key) for key in PYTHON_SDK_IDENTITY
                ):
                    outside_profile[method] += 1
                    continue
                if args.kind == "diagnostics":
                    [step] = archive["recipe"]["pipeline"]
                    # The probe's fixtures and the role runner's public C calls are separate native routes: HDBSCAN and
                    # PLS-Cox are measured only when the role runner is supplied, never by the probe.
                    if (cpp_pipeline_diagnostics.profile(step["entry"]) != args.diagnostic_build
                            or not cpp_pipeline_diagnostics.implemented(step["entry"], step["parameters"],
                                                                        args.cpp_role_runner)):
                        outside_profile[method] += 1
                        continue
                with ZipFile(source / case["native"]) as bundle:
                    inputs = json.loads(bundle.read("dataset.json"))
                reference = None if as_reference else archives[len(candidates) + i]
                try:
                    if args.kind == "selection":
                        cpp, receipt, verdict = _selection_case(args, method, case, archive, reference, build, sdk_runtime)
                    elif args.kind in {"folds", "retention"}:
                        cpp, receipt, verdict = _discrete_case(args.kind, method, case, archive, reference, build, sdk_runtime)
                    elif args.kind == "classification":
                        cpp, receipt, verdict = _classification_case(method, case, archive, reference, build, sdk_runtime)
                    elif args.kind == "diagnostics":
                        cpp = cpp_pipeline_diagnostics.measure(method, case, archive, args.build_root, args.revision,
                                                               args.cpp_role_runner)
                        cpp, receipt, verdict = _matched_measurement(method, case, archive, reference, cpp)
                    elif args.kind == "prediction" and archive["recipe"]["language"] == "R":
                        cpp, receipt, verdict = _r_prediction_case(args, method, case, archive, reference, build)
                    else:
                        cpp, receipt, verdict = _measure_case(method, case, archive, reference, inputs, build, sdk_runtime)
                except (AttributeError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                    execution_errors.append({"method": method, "scenario": case["id"],
                                             "reason": getattr(error, "stderr", None) or str(error)})
                    continue
                (counts if as_reference else external_counts)[verdict] += 1
                methods_run.add(method)
                identifier = archive["run"]["scenario"] if as_reference else path_key(case["id"])
                measurements.append({"id": identifier, "inputs": inputs, "runs": [cpp]})
                published.append((case, identifier, cpp["id"], receipt))
            if not measurements:
                continue
            package = work / method
            tested_node = (spectral_node(measurements[0]["runs"][0]["recipe"]) if args.kind == "spectra"
                           else {"prediction": "learner", "selection": "model", "classification": "test",
                                 "folds": "test", "retention": "test", "diagnostics": "diagnostic"}[args.kind])
            collect({"method_id": method, "cases": measurements}, tested_node, package, args.core_sdk, args.node,
                    language_nodes={"python": "test"} if args.kind == "selection" else None)
            fresh_paths = [package / identifier / f"{route}.n4a" for _, identifier, route, _ in published]
            fresh = read_archives(fresh_paths, args.core_sdk, args.node)
            for (case, identifier, route, receipt), path, record in zip(published, fresh_paths, fresh, strict=True):
                runtime = record["run"]["runtime"]
                if record["datasetSha256"] != runtime["dataset_sha256"]:
                    raise ValueError(f"{method}/{identifier}: the sealed C++ run holds a different dataset")
                if args.kind == "selection":
                    _replay_selection(args, record, build, route)
                elif args.kind in {"folds", "retention"}:
                    _replay_discrete(args.kind, record, build)
                elif args.kind == "classification":
                    _replay_classification(record, build)
                elif args.kind == "diagnostics":
                    cpp_pipeline_diagnostics.verify_replay(record, args.build_root, args.revision, args.cpp_role_runner)
                elif args.kind == "prediction" and record["recipe"]["language"] == "R":
                    _replay_r_prediction(args, record, build, route)
                elif args.kind == "prediction":
                    replay = replay_prediction(identifier, record["dataset"], record["recipe"], runtime,
                                               sdk_runtime, build["library_path"])
                    if any(replay[key] != record["result"][key] for key in ("outputs", "metrics")):
                        raise ValueError(f"{method}/{identifier}: the C++ prediction archive failed exact replay")
                elif args.kind == "spectra" and uses_specialized_spectral_adapter(primary_by_case[case["id"]]):
                    replay = run_spectral_pipeline(method, primary_by_case[case["id"]], record["dataset"], build,
                                  sdk_runtime, as_reference=as_reference)
                    if (replay["outputs"] != record["result"]["outputs"] or replay["recipe"] != record["recipe"]
                            or replay["runtime"]["estimator_calls"] != runtime["estimator_calls"]):
                        raise ValueError(f"{method}/{identifier}: the C++ spectra archive failed exact replay")
                relative = Path(method) / identifier / "native-cpp" / path.name
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if args.kind == "classification" and as_reference:
                    _refresh_classification_reference(args, stage, method, case, target, path, record)
                temporary = target.with_suffix(".n4a.tmp")
                shutil.copyfile(path, temporary)
                temporary.replace(target)
                if stale := case.pop("cppNative" if as_reference else "cppReference", None):
                    (stage / stale["archive"]).unlink()
                case["cppReference" if as_reference else "cppNative"] = {**receipt, "archive": relative.as_posix()}
                if case["id"] in proven:
                    document = stage / method / PROOF_NAME
                    if not document.exists():
                        shutil.copyfile(args.reference_identity / method / PROOF_NAME, document)
                    case["referenceIdentity"] = {"proof": f"{method}/{PROOF_NAME}",
                                                 "sha256": hashlib.sha256(document.read_bytes()).hexdigest()}
        temporary_index = stage / "index.tmp"
        write_json(temporary_index, index)
        temporary_index.replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"methods": sorted(methods_run), "cpp_as_reference": dict(counts),
                      "cpp_vs_external_reference": dict(external_counts),
                      "outside_supported_profile": dict(outside_profile),
                      "standalone_witness_not_attested": {method: count for method, count in witness_only.items() if count},
                      "execution_errors": execution_errors}, indent=2))
    return int(not methods_run or bool(counts["fail"] or external_counts["fail"] or execution_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "composition", "out", "build-root", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--case", action="append", help="Restrict to these scope IDs (repeatable)")
    parser.add_argument("--relabel-native", action="store_true",
                        help="Remeasure an existing C++ operand when the canonical reference changes its role")
    parser.add_argument("--include-secondary", action="store_true",
                        help="Measure the existing secondary reference of each selected spectral or diagnostic case")
    parser.add_argument("--kind", choices=("spectra", "prediction", "selection", "folds", "retention", "diagnostics",
                                           "classification"), default="spectra")
    parser.add_argument("--diagnostic-build", choices=("dev-release", "analysis-all"), default="dev-release")
    parser.add_argument("--cpp-role-runner", type=Path)
    parser.add_argument("--r-sdk-source", type=Path)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--reference-identity", type=Path,
                        help="directory of reference-identity proofs (reference_identity_proof) for --kind spectra; a case is "
                             "injected as the canonical operand only when its archive attests the execution")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the matched preview")
    if args.include_secondary and args.kind not in {"spectra", "diagnostics"}:
        parser.error("--include-secondary requires a spectral or diagnostic campaign")
    if args.reference_identity:
        if args.kind != "spectra":
            parser.error("--reference-identity applies to --kind spectra")
        args.reference_identity = args.reference_identity.resolve(strict=True)
    if args.r_sdk_source:
        args.r_sdk_source = args.r_sdk_source.resolve(strict=True)
    if args.kind in {"folds", "classification"} and not args.cpp_role_runner:
        parser.error(f"--kind {args.kind} requires --cpp-role-runner")
    if args.cpp_role_runner:
        args.cpp_role_runner = args.cpp_role_runner.resolve(strict=True)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
