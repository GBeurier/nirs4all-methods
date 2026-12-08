# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Replay portable C++ and the independent reference of recorded prediction fixtures."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.matched_route_evidence import recompute
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_RIDGE_STACK_OPERATOR,
    is_cpp_pipeline_method,
    is_cpp_pipeline_reference,
    prediction_runtime_identity,
    write_json,
)
from benchmarks.cross_binding.reference_identity_proof import read_sealed

FIELD = "predictionDirectReceipt"
SCHEMA = "nirs4all-methods.standalone-prediction.v1"


def operands(root, method, case, revision):
    standalone = bool(case.get("cppReference"))
    operand = case.get("cppReference") or case["cppNative"]
    paths = [(root / rel).resolve() for rel in (operand["archive"], case["native"], case["reference"])]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError(f"{method}/{case['id']}: archive path leaves the evidence directory")
    cpp, source, other = map(read_sealed, paths)
    runtime = cpp["run"]["runtime"]
    eligible = is_cpp_pipeline_reference if standalone else is_cpp_pipeline_method
    if (cpp["run"]["method"] != method
            or cpp["run"]["scenario"] != case.get("archiveScenario", case["id"])
            or not eligible(cpp["recipe"], cpp["run"])
            or runtime["library_revision"] != revision or runtime["build_profile"] != "dev-release"
            or runtime["source_archive_sha256"] != source["sha256"]
            or len({record["dataset_sha256"] for record in (cpp, source, other)}) != 1):
        raise ValueError(f"{method}/{case['id']}: the C++ pipeline names another fixture or native build")
    reference = None if standalone else other
    if reference and reference["sha256"] != operand["referenceArchiveSha256"]:
        raise ValueError(f"{method}/{case['id']}: the C++ pipeline names another external reference")
    identity = {"nativeArchiveSha256": cpp["sha256"], "sourceArchiveSha256": source["sha256"],
                "datasetSha256": cpp["dataset_sha256"], "revision": revision,
                "librarySha256": runtime["native_library_sha256"], "probeSha256": runtime["native_probe_sha256"],
                **({"referenceArchiveSha256": reference["sha256"]} if reference else {})}
    return cpp, reference, identity


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _staged_aom(learner, runtime, x, y, test, executable, environment=None):
    """Run the standalone C++ staged campaign with its recorded folds and procedure inputs."""
    if executable is None or digest(executable) != runtime.get("cpp_executable_sha256"):
        raise ValueError("the staged campaign requires the recorded C++ executable")
    environment = os.environ if environment is None else environment
    dependencies = subprocess.check_output(["ldd", str(executable)], env=environment, text=True, timeout=30)
    libraries = {tokens[0]: Path(tokens[2]) for line in dependencies.splitlines() if
                 len(tokens := line.split()) >= 3 and tokens[1] == "=>" and tokens[2].startswith("/")}
    native, = (path for name, path in libraries.items() if name.startswith("libn4m.so"))
    dag, = (path for name, path in libraries.items() if name.startswith("libdag_ml_capi.so"))
    if digest(native) != runtime["native_library_sha256"] or digest(dag) != runtime["dag_c_api_sha256"]:
        raise ValueError("the staged campaign executable links different owner libraries")
    recipe = learner["dag_recipe"]
    with TemporaryDirectory() as work:
        folder = Path(work)
        request, calibration, holdout, prediction, outcome = (
            folder / name for name in ("request.json", "calibration.json", "holdout.json",
                                       "predictions.json", "outcome.json"))
        write_json(request, recipe)
        write_json(calibration, {"calibration_ids": recipe["fold_set"]["sample_ids"],
                                 "x": x.tolist(), "y": y.reshape(-1).tolist()})
        write_json(holdout, test.tolist())
        env = {**environment, "AOM_CALIBRATION": str(calibration), "AOM_HOLDOUT": str(holdout),
               "AOM_PREDICTIONS": str(prediction)}
        start = perf_counter()
        result = subprocess.run([executable, "--request", request, "--output", outcome],
                                env=env, text=True, capture_output=True, timeout=600, check=False)
        elapsed = (perf_counter() - start) * 1000
        if result.returncode:
            raise RuntimeError(result.stderr.strip())
        values = np.asarray(json.loads(prediction.read_bytes())).reshape(len(test), -1)
    return values, elapsed


def _role_worker(method, build, runtime, runner, *, archived_worker=True):
    from benchmarks.cross_binding.qualify_compute_variants import linked_libraries

    if runner is None:
        raise ValueError(f"{method}: the standalone C ABI role runner is required")
    runner = runner.resolve(strict=True)
    library, _ = linked_libraries(runner, build["env"])
    if (library.resolve() != build["library_path"].resolve()
            or (archived_worker and digest(runner) != runtime["native_probe_sha256"])):
        raise ValueError(f"{method}: the standalone procedure is linked to a different build")
    return {"executable": runner, "env": build["env"], "library": library.resolve(),
            "revision": runtime["library_revision"], "version": build["metadata"]["library_version"]}


def _affine_predictor(params, worker):
    from n4m._impl.linear_ridge_stack import AffinePredictor

    from benchmarks.cross_binding.run_standalone_originals import (
        mat,
        matrix_of,
        run_role_request,
    )

    method = "aom_pop.linear_stack_compress"
    options = dict(params)
    coefficients = options.pop("base_coefficients")
    options["meta_weights"] = mat(options["meta_weights"])["data"]
    result = run_role_request(
        worker,
        {"id": method, "method_id": method, "op": "procedure", "params": options, "inputs": {"X": mat(coefficients)}},
    )["result"]
    return AffinePredictor(matrix_of(result["coefficients"]["value"]), matrix_of(result["intercept"]["value"])[0])


def _ridge_stack(params, x, y, test, worker):
    """Run the recorded stack schedule outside the SDK with C++ base/meta fitting and compression."""
    from unittest.mock import patch

    from n4m._impl import linear_ridge_stack as stack
    from n4m._impl.native import _flatten_aom_chains
    from n4m._validation import _selector_fold_ids
    from n4m.model_selection import aom_calibration

    from benchmarks.cross_binding.run_standalone_originals import (
        mat,
        matrix_of,
        run_role_request,
    )

    def sweep(X, target, chains, *, ridge_lambdas, cv, fold_ids=None, heads=("ridge",),
              center_x=True, scale_x=False, center_y=True, scale_y=False):
        if heads != ("ridge",):
            raise ValueError("This stack profile requires Ridge base and meta fits")
        boundaries, kinds, offsets, values = _flatten_aom_chains(chains)
        config = {"chain_offsets": boundaries.tolist(), "op_kinds": kinds.tolist(), "param_offsets": offsets.tolist(),
                  "chain_params": values.tolist(), "cv": cv, "ridge_lambdas": list(ridge_lambdas), "heads": "ridge",
                  "center_x": center_x, "scale_x": scale_x, "center_y": center_y, "scale_y": scale_y}
        inputs = {"X": mat(X), "Y": mat(target), "fold_ids": _selector_fold_ids(len(X), cv, fold_ids).tolist()}
        result = run_role_request(worker, {"id": "ridge-stack-sweep", "op": "fit", "method_id": "aom_pop.aom_chain_sweep",
                                           "inputs": inputs, "params": config, "roles": ["fit_result"]})["fit_result"]
        return {key: matrix_of(result[key]["value"]) if result[key]["kind"] == "double_matrix" else result[key]["value"]
                for key in ("input_coefficients", "intercept", "selected_param")}

    def wide_sweep(X, target, operator, alphas, cv, fold_ids=None):
        return sweep(X, target, [[operator]], cv=cv, ridge_lambdas=alphas, fold_ids=fold_ids)

    def compress(base_coefficients, base_intercepts, meta_weights, meta_intercept):
        return _affine_predictor({"base_coefficients": base_coefficients, "meta_weights": meta_weights,
                                  "base_intercepts": np.ravel(base_intercepts).tolist(),
                                  "meta_intercept": np.ravel(meta_intercept).tolist()}, worker)

    with (patch.object(stack, "aom_chain_sweep_run", sweep),
          patch.object(aom_calibration, "_fit_single_view_ridge", wide_sweep),
          patch.object(stack, "compress_linear_stack", compress)):
        return stack.LinearRidgeStackRegressor(**params).fit(x, y).predict(test)


def _observe_stack(method, case, cpp, identity, build, role_runner):
    from sklearn.model_selection import KFold

    from benchmarks.cross_binding.run_archived_stack_dag import compare_stack_outputs

    folds, learner = cpp["recipe"]["pipeline"]
    if (method != "aom_pop.linear_ridge_stack" or learner["operator"] != CPP_RIDGE_STACK_OPERATOR
            or folds["operator"] != "sklearn.model_selection.KFold"):
        raise ValueError(f"{method}/{case['id']}: no standalone runner for this stack schedule")
    runtime = cpp["run"]["runtime"]
    worker = _role_worker(method, build, runtime, role_runner, archived_worker=False)
    dataset = cpp["dataset"]
    x, y = (np.asarray(dataset["fit"][key], dtype=np.float64) for key in ("x", "y"))
    test = np.asarray(dataset["evaluate"]["x"], dtype=np.float64)
    start = perf_counter()
    oof = np.empty(len(x))
    for training, validation in KFold(**folds["params"]).split(x):
        oof[validation] = _ridge_stack(learner["params"], x[training], y[training], x[validation], worker)
    prediction = _ridge_stack(learner["params"], x, y, test, worker)
    outputs, _ = compare_stack_outputs(
        cpp, {"oof_prediction": oof.reshape(len(x), 1), "heldout_prediction": prediction.reshape(len(test), 1)},
        case["tolerance"],
    )
    direct = {"mode": "out-n4a", "role": "direct", "recipe": {**cpp["recipe"], "language": "C++"},
              "runtime": {**runtime, "native_probe_sha256": digest(worker["executable"])}, "outputs": outputs}
    return {"schema": SCHEMA, "identity": identity, "direct": direct, "cppMilliseconds": (perf_counter() - start) * 1000,
            "host": {**execution_host(), "threads_per_cell": 1}}


def _observe(root, method, case, build, revision, aom_runner=None, role_runner=None):
    from benchmarks.cross_binding.run_matched_prediction_cli import (
        _prediction_run,
        _reference_environment,
    )
    from benchmarks.cross_binding.run_prediction_qualification import (
        materialize_prediction_dataset,
        prediction_fit_arrays,
        prediction_fit_fingerprints,
        r_latent_runtime,
        sdk_model,
    )
    from benchmarks.cross_binding.spectral_estimator_probe import probe_transform

    cpp, reference, identity = operands(root, method, case, revision)
    runtime = cpp["run"]["runtime"]
    provenance = build["metadata"]
    if identity["librarySha256"] != provenance["library_sha256"]:
        raise ValueError(f"{method}/{case['id']}: standalone C++ requires the library of the pipeline")
    if case.get("kind") == "stack":
        return _observe_stack(method, case, cpp, identity, build, role_runner)
    if cpp["recipe"].get("fit_influence"):
        raise ValueError(f"{method}/{case['id']}: requires a direct replay of the archived fit weights")
    data, _ = materialize_prediction_dataset(case["id"], cpp["dataset"], cpp["recipe"])
    arrays = prediction_fit_arrays(data)
    effective = prediction_fit_fingerprints(arrays)
    if runtime["effective_input_sha256"] != effective:
        raise ValueError(f"{method}/{case['id']}: CLI and n4a have different effective estimator inputs")
    learner = cpp["recipe"]["pipeline"][-1]
    declared = learner["params"]
    parameters = {name: value for name, value in declared.items() if name not in {"blocks", "feature_groups"}}
    extra = {argument: np.asarray(declared[name])
             for name, argument in (("blocks", "block_sizes"), ("feature_groups", "feature_groups")) if name in declared}
    target_domain = cpp["dataset"].get("target_domain") if cpp["recipe"].get("target_domain") else None
    if target_domain:
        extra["target_domain"] = np.asarray(target_domain["x"], dtype=np.float64)
    x, y, test = (arrays[name] for name in ("x_train", "y_train", "x_eval"))
    if "dag_recipe" in learner and runtime.get("cpp_executable_sha256"):
        native, native_ms = _staged_aom(learner, runtime, x, y, test, aom_runner)
        direct_probe_sha = runtime["cpp_executable_sha256"]
    elif (method, learner.get("sdk_adapter")) in {
        ("aom_pop.linear_stack_compress", "CppAffineStackCompression"),
        ("aom_pop.linear_ridge_stack", "CppRidgeStackComponents"),
    }:
        worker = _role_worker(method, build, runtime, role_runner)
        start = perf_counter()
        if method == "aom_pop.linear_stack_compress":
            native = _affine_predictor(parameters, worker).predict(test)
        else:
            native = _ridge_stack(parameters, x, y, test, worker)
        native_ms = (perf_counter() - start) * 1000
        native = native.reshape(len(test), -1)
        direct_probe_sha = runtime["native_probe_sha256"]
    else:
        native, native_ms = probe_transform(build["probe"], build["library_path"], revision, provenance["library_version"],
                                            method, parameters, x, test, y, None, False, env=build["env"],
                                            threads=1, role="predict", **extra)
        direct_probe_sha = provenance["native_probe_sha256"]
    sample_ids = cpp["dataset"]["evaluate"]["sample_ids"]
    measured = _prediction_run("direct", "direct", "C++", learner, native,
                               {**runtime, "native_probe_sha256": direct_probe_sha}, sample_ids)
    result = {"schema": SCHEMA, "identity": identity, "direct": measured, "cppMilliseconds": native_ms,
              "host": {**execution_host(), "threads_per_cell": 1}}
    if reference:
        node = reference["recipe"]["pipeline"][-1]
        versions = _reference_environment(node["operator"])
        ref_runtime = prediction_runtime_identity(reference["run"]["runtime"])
        if versions and "r_latent_reference" in versions:
            archived = ref_runtime.get("r_latent_reference", {})
            required = versions["r_latent_reference"]
            if archived.keys() > required.keys():
                versions["r_latent_reference"] = r_latent_runtime(set(archived) - {"r"})
        if versions is None or any(ref_runtime.get(key) != value for key, value in versions.items()):
            raise ValueError(f"{method}/{case['id']}: the external comparison requires its archived package versions")
        # Older archives carry the effective-input proof on the C++ run, after
        # replaying and attesting both original SDK refits.
        if (ref_runtime.get("effective_input_sha256") != effective
                and runtime.get("input_replay", {}).get("referenceArchiveSha256") != reference["sha256"]):
            raise ValueError(f"{method}/{case['id']}: no verified shared fit inputs for the reference")
        fit_options = {"X_target": extra["target_domain"]} if target_domain else {}
        start = perf_counter()
        prediction = sdk_model(node).fit(x, y, **fit_options).predict(test)
        result["referenceMilliseconds"] = (perf_counter() - start) * 1000
        result["reference"] = _prediction_run("reference", "reference", "Python", node,
                                              np.asarray(prediction).reshape(len(test), -1), versions, sample_ids)
    return result


def verify(root, method, case, revision, receipt):
    cpp, reference, identity = operands(root, method, case, revision)
    if (receipt["schema"], receipt["identity"]) != (SCHEMA, identity):
        raise ValueError(f"{method}/{case['id']}: direct prediction names a different experiment")
    comparisons = {"direct": (receipt["direct"], cpp)}
    runtime = cpp["run"]["runtime"]
    fresh = receipt["direct"]
    if case.get("kind") == "stack":
        from benchmarks.cross_binding.run_archived_stack_dag import (
            compare_stack_outputs,
        )

        if (reference or fresh["recipe"] != {**cpp["recipe"], "language": "C++"}
                or (fresh["mode"], fresh["role"]) != ("out-n4a", "direct")
                or any(fresh["runtime"][key] != runtime[key] for key in
                       ("library_revision", "build_profile", "native_library_sha256"))):
            raise ValueError(f"{method}/{case['id']}: standalone stack names another build or schedule")
        observed = {output["name"]: output["values"] for output in fresh["outputs"]}
        outputs, _ = compare_stack_outputs(cpp, observed, case["tolerance"])
        if outputs != fresh["outputs"]:
            raise ValueError(f"{method}/{case['id']}: standalone stack output identities differ")
        return None
    if ((fresh["mode"], fresh["role"], fresh["recipe"]["language"]) != ("out-n4a", "direct", "C++")
            or fresh["recipe"]["pipeline"] != cpp["recipe"]["pipeline"][-1:]
            or any(fresh["runtime"][key] != runtime[key] for key in
                   ("effective_input_sha256", "library_revision", "build_profile", "native_library_sha256"))):
        raise ValueError(f"{method}/{case['id']}: recorded direct C++ names another call or build")
    if reference:
        fresh = receipt["reference"]
        if ((fresh["mode"], fresh["role"], fresh["recipe"]["language"]) != ("out-n4a", "reference", "Python")
                or fresh["recipe"]["pipeline"] != reference["recipe"]["pipeline"][-1:]
                or any(prediction_runtime_identity(reference["run"]["runtime"]).get(key) != value
                       for key, value in fresh["runtime"].items())):
            raise ValueError(f"{method}/{case['id']}: recorded direct reference names another call or version")
        comparisons["reference"] = fresh, reference
    for label, (fresh, record) in comparisons.items():
        [expected], [values] = record["result"]["outputs"], fresh["outputs"]
        if (values["sample_ids"] != expected["sample_ids"]
                or not np.array_equal(np.asarray(values["values"]), np.asarray(expected["values"]),
                                      equal_nan=False)):
            raise ValueError(f"{method}/{case['id']}: direct {label} does not reproduce the archived predictions")
    if not reference:
        return None
    return recompute({"left": "direct", "right": "reference", "metric": case["comparison"]["metric"],
                      "tolerance": case["comparison"].get("tolerance", case["tolerance"])},
                     {name: run for name, (run, _) in comparisons.items()})


def main():
    from benchmarks.cross_binding.qualify_spectral_variants import identify_build

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("preview", "build-root", "out", "worklist"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--aom-runner", type=Path, help="The standalone staged AOM campaign executable")
    parser.add_argument("--role-runner", type=Path, help="The standalone C ABI role runner")
    args = parser.parse_args()
    root = args.preview.resolve(strict=True)
    worklist = json.loads(args.worklist.read_bytes())["alignment"]["methods"]
    if args.out.exists() or args.out.resolve().is_relative_to(root):
        parser.error("--out must be a new directory outside the measured preview")
    index = json.loads((root / "index.json").read_bytes())
    build = identify_build(args.build_root, "native_c_abi", "dev-release", args.revision)
    refused, selected, status = [], {}, Counter()
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "preview"
        stage.mkdir()
        link = os.link if root.stat().st_dev == stage.stat().st_dev else shutil.copy2
        for method, entry in index.items():
            missing = set(worklist.get(method, {}).get("missing", ()))
            for case in entry["cases"]:
                if (case["id"] not in missing or case.get("kind") not in {None, "prediction", "stack"}
                        or not (case.get("cppNative") or case.get("cppReference"))):
                    continue
                try:
                    receipt = _observe(root, method, case, build, args.revision, args.aom_runner, args.role_runner)
                    comparison = verify(root, method, case, args.revision, receipt)
                except (ImportError, KeyError, OSError, RuntimeError, subprocess.SubprocessError,
                        TypeError, ValueError) as error:
                    refused.append({"method": method, "case": case["id"], "reason": str(error)})
                    continue
                if method not in selected:
                    shutil.copytree(root / method, stage / method, copy_function=link)
                    selected[method] = entry
                path = Path(method) / case["id"] / "prediction-direct.json"
                write_json(stage / path, receipt)
                case[FIELD] = path.as_posix()
                verdict = comparison["status"] if comparison else "portable_match"
                status[verdict] += 1
                print(f"{method}/{case['id']}: {verdict}", flush=True)
        if selected:
            write_json(stage / "index.json", selected)
            stage.rename(args.out)
    print(json.dumps({"comparisons": status, "refused": refused}, indent=2))
    return int(bool(refused) or not selected)


if __name__ == "__main__":
    raise SystemExit(main())
