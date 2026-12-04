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

import numpy as np
from n4m import roles
from sklearn.base import BaseEstimator, TransformerMixin

from benchmarks.cross_binding.cpp_pipeline_prediction import run_prediction
from benchmarks.cross_binding.cpp_pipeline_reference_evidence import (
    external_comparisons,
)
from benchmarks.cross_binding.matched_route_evidence import edge
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_FOLDS_OPERATOR,
    CPP_METHOD_BASIS,
    CPP_PREDICTION_OPERATOR,
    CPP_REFERENCE_BASIS,
    CPP_REFERENCE_OPERATOR,
    CPP_RETENTION_OPERATOR,
    CPP_SELECTION_ENTRYPOINT,
    CPP_SELECTION_OPERATOR,
    collect,
    path_key,
    prediction_runtime_identity,
    read_archives,
    write_json,
)
from benchmarks.cross_binding.qualify_spectral_variants import identify_build
from benchmarks.cross_binding.run_r_prediction_qualification import (
    STANDARDIZED_MBPLS,
)
from benchmarks.cross_binding.run_r_prediction_qualification import (
    run_r as run_r_prediction,
)
from benchmarks.cross_binding.run_selection_pipeline_qualification import (
    r_environment,
    run_r,
)
from benchmarks.cross_binding.run_transform_qualification import (
    Float64Transformer,
    runtime_versions,
    sdk_run_runtime,
    sdk_transform,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform


class CppProbeTransformer(TransformerMixin, BaseEstimator):
    """Forward calibration and transform matrices to the standalone C ABI probe."""

    def __init__(self, method, params, library, probe, revision, version, with_target=False):
        self.method = method
        self.params = params
        self.library = library
        self.probe = probe
        self.revision = revision
        self.version = version
        self.with_target = with_target

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = self.with_target
        return tags

    def fit(self, X, y=None):
        self.calibration_ = np.asarray(X, dtype=np.float64).copy()
        self.target_ = None
        if self.with_target:
            if y is None:
                raise ValueError(f"{self.method}: SDK omitted the calibration target")
            self.target_ = _target_matrix(y).copy()
            Float64Transformer._record("fit-target", self.target_)
        return self

    def transform(self, X):
        values, _ = probe_transform(
            Path(self.probe), Path(self.library), self.revision, self.version, self.method,
            self.params, self.calibration_, X, self.target_, None, False, threads=1,
        )
        return values


def _target_matrix(values):
    array = np.asarray(values, dtype=np.float64)
    return array[:, None] if array.ndim == 1 else array


def _fingerprint(matrix):
    values = np.ascontiguousarray(matrix, dtype="<f8")
    return {"shape": list(values.shape), "raw_f64le_sha256": hashlib.sha256(values.tobytes()).hexdigest()}


def _run(method, archive, inputs, build, sdk_runtime, *, as_reference=True):
    recipe = copy.deepcopy(archive["recipe"])
    tested, _ = recipe["pipeline"]
    role = getattr(roles, tested["operator"].rsplit(".", 1)[-1])
    with_target = role.input_requirements()["y"] == "required"
    target = inputs["fit"].get("y") if with_target else None
    if with_target and target is None:
        raise ValueError(f"{method}/{archive['run']['scenario']}: the role requires calibration targets")
    tested["operator"] = CPP_REFERENCE_OPERATOR
    tested["method"] = method
    metadata = build["metadata"]
    tested["library_version"] = metadata["library_version"]
    recorded_calls = []
    Float64Transformer.input_digests = recorded_calls
    try:
        output, route, elapsed = sdk_transform(
            archive["run"]["scenario"], inputs, recipe,
            estimator_factory=lambda _, params: CppProbeTransformer(
                method, params, str(build["library_path"]), str(build["probe"]),
                metadata["library_revision"], metadata["library_version"], with_target=with_target,
            ),
        )
    finally:
        Float64Transformer.input_digests = None
    fit = _fingerprint(inputs["fit"]["x"])
    if [item for item in recorded_calls if item["call"] == "fit"] != [{"call": "fit", **fit}]:
        raise ValueError(f"{method}/{archive['run']['scenario']}: SDK passed unexpected calibration rows")
    if target is not None:
        # The legacy SDK stores the numeric regression target in binary32
        # before delivering it to the float64 transformer.
        expected = {"call": "fit-target", **_fingerprint(_target_matrix(np.asarray(target, dtype=np.float32)))}
        if [item for item in recorded_calls if item["call"] == "fit-target"] != [expected]:
            raise ValueError(f"{method}/{archive['run']['scenario']}: SDK passed unexpected calibration targets")
    evaluation = _fingerprint(inputs["evaluate"]["x"])
    combined = _fingerprint(inputs["fit"]["x"] + inputs["evaluate"]["x"])
    if not any(item in recorded_calls for item in ({"call": "transform", **evaluation}, {"call": "transform", **combined})):
        raise ValueError(f"{method}/{archive['run']['scenario']}: SDK never transformed the declared held-out inputs")
    return {
        "id": "cpp-sdk-reference" if as_reference else "cpp-sdk-method",
        "mode": "in-n4a", "role": "reference" if as_reference else "methods",
        "recipe": recipe, "outputs": [output],
        "runtime": {**sdk_run_runtime(sdk_runtime, route, elapsed), **metadata,
                    "evidence_basis": CPP_REFERENCE_BASIS if as_reference else CPP_METHOD_BASIS,
                    "implementation_language": "C++",
                    "build_profile": "dev-release", "native_library_sha256": metadata["library_sha256"],
                    "source_archive_sha256": archive["sha256"], "dataset_sha256": archive["datasetSha256"],
                    "estimator_calls": recorded_calls,
                    **({"calibration_target_profile": "legacy-sdk-numeric-binary32"} if with_target else {})},
    }


def _eligible(case, archive, revision):
    source = archive["run"]["runtime"]
    if case.get("kind") in {None, "prediction"}:
        if archive["recipe"]["language"] == "R":
            return (archive["run"]["method"] == STANDARDIZED_MBPLS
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
                and not pipeline[-1].get("qualification_route")
                and archive["recipe"].get("compute_dtype") == "float64"
                and (bool(source.get("effective_input_sha256")) or (
                    bool(source.get("sdk_git_commit")) and "fit_influence" not in archive["recipe"])))
    return (len(pipeline) == 2 and pipeline[0].get("id") == "transform"
            and pipeline[0].get("operator", "").startswith("n4m.roles.")
            and "controller" not in pipeline[0]
            and pipeline[1].get("operator") == "qualification_capture_spectra"
            and archive["recipe"].get("compute_dtype") == "float64")


def _measure_case(method, case, primary, reference, inputs, build, sdk_runtime):
    as_reference = reference is None
    runtime = primary["run"]["runtime"]
    if case.get("kind") in {None, "prediction"}:
        runtime = prediction_runtime_identity(runtime)
    if runtime.get("native_library_sha256") != build["metadata"]["library_sha256"]:
        raise ValueError(f"{method}/{case['id']}: SDK and C++ runs use different library builds")
    cpp = (run_prediction(method, primary, reference, inputs, build, sdk_runtime) if case.get("kind") in {None, "prediction"}
           else _run(method, primary, inputs, build, sdk_runtime, as_reference=as_reference))
    receipt = {"sourceArchiveSha256": primary["sha256"]}
    if as_reference:
        comparison = edge({"binding": primary["result"], "reference": cpp},
                          "binding", "reference", "pipeline_vs_native_cpp", {"atol": 0.0, "rtol": 0.0})
        return cpp, {**receipt, "comparison": comparison}, comparison["status"]

    measured = external_comparisons(case, primary, {"result": cpp}, reference)
    verdict = measured["referenceComparison"]["status"]
    if (verdict == "fail" and case.get("reviewedLimit") and case["comparison"]["status"] == "fail"
            and measured["bindingComparison"]["status"] == "pass"):
        verdict = "reviewed_limit"
    return cpp, {**receipt, **measured, "referenceArchiveSha256": reference["sha256"]}, verdict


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



def _select(case, scenario, as_reference, kind):
    if case.get("partition") or case.get("cppReference") or case.get("cppNative"):
        return False
    if kind == "selection":
        return (not as_reference and case.get("kind") == kind and case["language"] in {"Python", "R"}
                and scenario.get("canonicalReferenceOperand") == "reference")
    if case["language"] != "Python" and not (kind == "prediction" and case["language"] == "R"):
        return False
    if kind in {"folds", "retention"}:
        return (not as_reference and case.get("kind") == kind and not case.get("exploratory")
                and scenario.get("canonicalReferenceOperand") == "reference")
    if kind == "prediction":
        comparison = case["comparison"]
        return (not as_reference and case.get("kind") in {None, "prediction"}
                and scenario.get("canonicalReferenceOperand") == "reference"
                and comparison["metric"] in {"rmse_rel", "max_abs"} and "tolerance" in comparison)
    if case.get("kind") != "spectra":
        return False
    if as_reference:
        return not scenario.get("libraries")
    return (scenario.get("canonicalReferenceOperand") == "reference" and "tolerance" in case
            and case["comparison"]["metric"] in {"Max absolute spectral difference", "Max absolute feature difference"})



def campaign(args):
    source = args.preview.resolve()
    index = json.loads((source / "index.json").read_bytes())
    catalog = {row["id"]: row for row in json.loads(args.composition.read_bytes())["methods"]
               if row.get("canonicalReference")}
    methods = set(catalog)
    if args.method:
        methods &= set(args.method)
    build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
    if args.kind in {"folds", "retention"}:
        executable = args.cpp_role_runner if args.kind == "folds" else build["probe"]
        build["role_runner"] = {
            "executable": str(executable), "library": str(build["library_path"]),
            "revision": args.revision, "version": build["metadata"]["library_version"],
        }
        build["role_runner_sha256"] = hashlib.sha256(executable.read_bytes()).hexdigest()
    sdk_runtime = runtime_versions(build["library_path"])[1]
    counts = Counter()
    methods_run = set()
    external_counts = Counter()
    outside_profile = Counter()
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
            candidates = [case for case in entry["cases"]
                          if _select(case, by_id.get(case["id"], {}), as_reference, args.kind)]
            paths = [source / case["native"] for case in candidates]
            if not as_reference:
                paths.extend(source / case["reference"] for case in candidates)
            archives = read_archives(paths, args.core_sdk, args.node)
            for i, (case, archive) in enumerate(zip(candidates, archives[:len(candidates)], strict=True)):
                if args.kind in {"spectra", "prediction"} and not _eligible(case, archive, args.revision):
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
            tested_node = {"prediction": "learner", "spectra": "transform", "selection": "model",
                           "folds": "test", "retention": "test"}[args.kind]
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
                elif args.kind == "prediction" and record["recipe"]["language"] == "R":
                    _replay_r_prediction(args, record, build, route)
                relative = Path(method) / identifier / "native-cpp" / path.name
                target = stage / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with path.open("rb") as source_archive, target.open("xb") as target_archive:
                    shutil.copyfileobj(source_archive, target_archive)
                case["cppReference" if as_reference else "cppNative"] = {**receipt, "archive": relative.as_posix()}
        temporary_index = stage / "index.tmp"
        write_json(temporary_index, index)
        temporary_index.replace(stage / "index.json")
        stage.rename(args.out)
    print(json.dumps({"methods": sorted(methods_run), "cpp_as_reference": dict(counts),
                      "cpp_vs_external_reference": dict(external_counts),
                      "outside_supported_profile": dict(outside_profile), "execution_errors": execution_errors}, indent=2))
    return int(not methods_run or bool(counts["fail"] or external_counts["fail"] or execution_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "composition", "out", "build-root", "core-sdk"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--method", action="append")
    parser.add_argument("--kind", choices=("spectra", "prediction", "selection", "folds", "retention"), default="spectra")
    parser.add_argument("--cpp-role-runner", type=Path)
    parser.add_argument("--r-sdk-source", type=Path)
    parser.add_argument("--rscript", default="Rscript")
    args = parser.parse_args()
    args.out = args.out.resolve()
    if args.out.exists() or args.out.is_relative_to(args.preview.resolve()):
        parser.error("--out must be a new directory outside the matched preview")
    if args.r_sdk_source:
        args.r_sdk_source = args.r_sdk_source.resolve(strict=True)
    if args.kind == "folds" and not args.cpp_role_runner:
        parser.error("--kind folds requires --cpp-role-runner")
    if args.cpp_role_runner:
        args.cpp_role_runner = args.cpp_role_runner.resolve(strict=True)
    return campaign(args)


if __name__ == "__main__":
    raise SystemExit(main())
