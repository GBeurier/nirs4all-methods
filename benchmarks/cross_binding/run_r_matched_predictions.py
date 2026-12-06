"""Run archived portable regression cases through the public nirs4all R SDK."""

import argparse
import json
import subprocess
import zipfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from benchmarks.cross_binding.cpp_pipeline_prediction import replay_sdk_prediction_source
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    prediction_runtime_identity,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE, encode_array
from benchmarks.cross_binding.run_r_prediction_qualification import r_environment
from benchmarks.cross_binding.run_sdk_prediction_variants import compare
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

DRIVER = Path(__file__).with_name("qualification_drivers") / "role_transform.R"
PORTABLE_RUN = "python-dev-release"
R_RUN = "r-sdk-prediction"


def sha(data):
    return sha256(data).hexdigest()


def plan_case(args, method, case, work, sdk_runtime=None, source_digest=None):
    archive = (args.preview / case["native"]).resolve()
    if not archive.is_relative_to(args.preview.resolve()):
        raise ValueError(f"{case['id']}: source archive leaves the preview")
    source = read_archive(archive, args.core_sdk, args.node)
    if (source_digest is not None and source_digest != source["sha256"]
            or source["run"]["method"] != method or source["run"]["mode"] != "in-n4a"
            or source["run"]["role"] != "binding" or source["recipe"]["language"] != "Python"):
        raise ValueError(f"{case['id']}: different source SDK operand")
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read("dataset.json")
    if sha(raw) != source["datasetSha256"]:
        raise ValueError(f"{case['id']}: dataset bytes differ from the Core archive")
    data = json.loads(raw)
    fit, evaluate = data["fit"], data["evaluate"]
    targets = np.asarray(fit["y"], dtype="<f4").astype("<f8")
    if targets.ndim != 2 or targets.shape[0] != len(fit["sample_ids"]) or not targets.shape[1]:
        raise ValueError("The R SDK role recipe requires a numeric calibration response matrix")
    pipeline = source["recipe"]["pipeline"]
    if (len(pipeline) != 2 or pipeline[0].get("operator") != "sklearn.model_selection.KFold"
            or not pipeline[-1].get("operator", "").startswith("n4m.roles.")):
        raise ValueError("Expected the archived final fit of a single Methods role after fold selection")
    runtime = prediction_runtime_identity(source["run"]["runtime"])
    arrays = {"x_train": np.asarray(fit["x"], dtype="<f8"), "y_train": targets,
              "x_eval": np.asarray(evaluate["x"], dtype="<f8")}
    finite = all(np.all(np.isfinite(values)) for values in arrays.values())
    allow_missing = (not finite and method == "models.specialized.missing_aware_nipals"
                     and np.all(np.isfinite(targets))
                     and not any(np.any(np.isinf(arrays[key])) for key in ("x_train", "x_eval")))
    if not finite and not allow_missing:
        raise ValueError("The R SDK role recipe requires finite spectra and calibration targets")
    if any(fit.get(key) is not None for key in ("sample_weight", "sample_weights", "weights")):
        raise ValueError("The R SDK qualification requires an attested sample-influence policy")
    effective = {key: sha(encode_array(values)) for key, values in arrays.items()}
    if runtime.get("native_library_sha256") != args.native_sha:
        raise ValueError("The archived Python operand used a different Methods library")
    attested = runtime.get("effective_input_sha256")
    refit = None
    if attested is None and sdk_runtime:
        fresh = replay_sdk_prediction_source(source, data, sdk_runtime)
        attested = fresh["effective_input_sha256"]
        refit = {"source_archive_sha256": source["sha256"], "sdk_git_commit": sdk_runtime["sdk_git_commit"],
                 "dataset_sha256": source["datasetSha256"], "effective_input_sha256": attested}
    if attested != effective:
        raise ValueError("The archive did not record the same model inputs or Methods library")
    label = f"{method}--{case['id']}"
    folder = work / label
    folder.mkdir()
    write_json(folder / "inputs.json", {**data, "fit": {**fit, "y": targets.tolist()}})
    parameters = dict(pipeline[-1]["params"])
    fit_inputs = {name: parameters.pop(name) for name in ("blocks", "feature_groups") if name in parameters}
    weight_replay = None
    if source["recipe"].get("fit_influence"):
        from benchmarks.cross_binding.run_prediction_qualification import archived_refit_sample_weight

        fit_inputs["sample_weight"], weight_replay = archived_refit_sample_weight(source, data)
    inputs_sha = {name: sha(np.asarray(values, dtype="<f8").tobytes()) for name, values in fit_inputs.items()}
    if source["recipe"].get("target_domain"):
        domain = data["target_domain"]
        domain_ids = domain["sample_ids"]
        target_x = np.asarray(domain["x"], dtype="<f8")
        if (len(set(domain_ids)) != len(domain_ids) or set(domain_ids) & set(fit["sample_ids"] + evaluate["sample_ids"])
                or target_x.shape != (len(domain_ids), arrays["x_train"].shape[1]) or not np.all(np.isfinite(target_x))):
            raise ValueError("Target-domain calibration rows have invalid sample IDs or features")
        fit_inputs["X_target"] = "target_domain"
        inputs_sha["X_target"] = sha(target_x.tobytes())
    steps = [{"class": f"n4m:{method}", "params": parameters}]
    write_json(folder / "recipe.json", {"pipeline": steps})
    job = {"id": label, "recipe": str(folder / "recipe.json"), "dataset": str(folder / "inputs.json"),
           "operation": "predict", "fit_inputs": fit_inputs, "allow_missing": allow_missing}
    job["source_run"] = archive.stem
    if refit:
        job["python_refit_replay"] = refit
    return job, data, source, steps, arrays, effective, inputs_sha, weight_replay


def verified_run(args, host, row, plan):
    planned, data, source, steps, arrays, effective, inputs_sha, weight_replay = plan
    identifier = source["run"]["scenario"]
    sample_ids = data["evaluate"]["sample_ids"]
    shape = [len(sample_ids), arrays["y_train"].shape[1]]
    if (row["sample_ids"] != sample_ids or row["shape"] != shape
            or row["effective_input_raw_f64le_sha256"] != {key: sha(v.tobytes()) for key, v in arrays.items()}
            or row["effective_input_shapes"] != {key: list(v.shape) for key, v in arrays.items()}
            or (row["fit_input_raw_f64le_sha256"] or {}) != inputs_sha
            or row["fitted_state_replay_exact"] is not True
            or [step["method_id"] for step in row["steps"]] != [steps[0]["class"].removeprefix("n4m:")]):
        raise ValueError(f"{identifier}: R used different inputs, method, or model state")
    values = np.asarray(row["values"], dtype="<f8").reshape(shape)
    if sha(values.tobytes()) != row["terminal_prediction_raw_f64le_sha256"]:
        raise ValueError(f"{identifier}: converting R decimal observations did not preserve their values")
    primary = prediction_runtime_identity(source["run"]["runtime"])
    runtime = {**host, "build_profile": "dev-release", "engine": "nirs4all-r-sdk",
               "library_revision": primary["library_revision"], "native_library_sha256": args.native_sha,
               "input_archive_sha256": source["sha256"], "dataset_sha256": source["datasetSha256"],
               "effective_input_sha256": effective, "driver_sha256": args.driver_sha,
               "scope": "calibration final fit and ordered held-out prediction"}
    for key in ("effective_input_raw_f64le_sha256", "effective_input_shapes", "fitted_state_replay_exact",
                "fitted_envelope_sha256"):
        runtime[key] = row[key]
    recipe = {"language": "R", "pipeline": [{"id": "learner", **steps[0]}]}
    if inputs_sha:
        recipe["fit_inputs"] = planned["fit_inputs"]
        runtime["fit_input_raw_f64le_sha256"] = inputs_sha
    if weight_replay:
        if inputs_sha["sample_weight"] != weight_replay["sample_weight_sha256"]:
            raise ValueError(f"{identifier}: the R fit used different weights from the verified Python replay")
        runtime["weight_refit_replay"] = weight_replay
    if "python_refit_replay" in planned:
        runtime["python_refit_replay"] = planned["python_refit_replay"]
    run = {"id": R_RUN, "role": "binding", "mode": "in-n4a", "runtime": runtime,
           "recipe": recipe,
           "outputs": [{"name": "prediction", "sample_ids": sample_ids, "values": values.tolist()}]}
    comparison = compare(run, source["result"], BINDING_TOLERANCE, R_RUN, planned["source_run"])
    return {"id": f"{identifier}-r-sdk", "inputs": data, "runs": [run],
            "comparisons": [{**comparison, "right_archive_sha256": source["sha256"],
                             "dataset_sha256": source["datasetSha256"]}]}


def source_cases(args, index):
    requested = set(args.case or ())
    if args.matrix is None:
        for method, entry in index.items():
            if not args.method or method in args.method:
                for case in entry["cases"]:
                    if (case.get("kind") == "prediction" and Path(case["native"]).stem == PORTABLE_RUN
                            and (not requested or f"{method}/{case['id']}" in requested)):
                        yield method, case, None
        return
    matrix = json.loads(args.matrix.read_bytes())
    if matrix["errors"] or matrix["release_sha"] != args.revision:
        raise ValueError("Expected an audited release matrix for the candidate revision")
    for method, entry in sorted(matrix["methods"].items()):
        if args.method and method not in args.method:
            continue
        by_id = {case["id"]: case for case in index.get(method, {}).get("cases", ())}
        for scope in entry["scopes"]:
            if scope["operation"] != "prediction" or scope["host"] != "Python" or (
                scope["bindings"]["r"]["status"] != "missing"
            ):
                continue
            scope_id = scope["id"]
            if requested and f"{method}/{scope_id}" not in requested:
                continue
            case = by_id.get(scope_id)
            if case is None:
                raise ValueError(f"{method}/{scope_id}: no matching case in the SDK preview")
            if case["native"] != scope["primary"]["path"]:
                raise ValueError(f"{method}/{case['id']}: different source archive from the matrix")
            yield method, case, scope["primary"]["sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preview", "r-sdk-source", "native-library", "core-sdk", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--r-sdk-revision", required=True)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument("--node", default="node")
    parser.add_argument("--matrix", type=Path, help="Replay the missing R predictions in this audited matrix")
    parser.add_argument("--revision", help="Methods revision required when qualifying additional matrix cases")
    parser.add_argument("--method", action="append", help="Restrict to these method IDs (repeatable)")
    parser.add_argument("--case", action="append", help="Restrict to these METHOD/SCENARIO pairs (repeatable)")
    args = parser.parse_args()
    args.native_library = args.native_library.resolve(strict=True)
    args.native_sha = sha(args.native_library.read_bytes())
    args.driver_sha = sha(DRIVER.read_bytes())
    sdk_runtime = None
    if args.matrix:
        if not args.revision:
            parser.error("--matrix requires --revision")
        runtime, sdk_runtime = runtime_versions(args.native_library)
        if runtime["library_revision"] != args.revision or runtime["native_library_sha256"] != args.native_sha:
            raise ValueError("The Python qualification environment loaded a different Methods library")
    work = args.out / "work"
    work.mkdir(parents=True)
    index = json.loads((args.preview / "index.json").read_bytes())
    plans, rejected = {}, []
    for method, case, digest in source_cases(args, index):
        try:
            plan = plan_case(args, method, case, work, sdk_runtime, digest)
        except (KeyError, ValueError, RuntimeError) as error:
            rejected.append({"method": method, "case": case["id"], "reason": str(error)})
            continue
        plans[plan[0]["id"]] = (method, plan)
    if not plans:
        raise ValueError("No eligible portable regression archives")
    path = work / "plan.json"
    write_json(path, [plan[0] for _, plan in plans.values()])
    env = r_environment(args.native_library, args.r_sdk_source.resolve(strict=True), args.r_sdk_revision)
    with (work / "r-results.json").open("w") as output, (work / "r.log").open("w") as errors:
        subprocess.run([args.rscript, "--vanilla", str(DRIVER), str(path)], env=env,
                       stdout=output, stderr=errors, check=True)
    results = json.loads((work / "r-results.json").read_bytes())
    if args.matrix:
        replay = subprocess.check_output([args.rscript, "--vanilla", str(DRIVER), str(path)], env=env)
        if json.loads(replay) != results:
            raise ValueError("A fresh R process did not reproduce the archived predictions or their refusals")
    runtime = results["runtime"]
    if runtime["native_sha256"] != args.native_sha or Path(runtime["loaded_libn4m"]) != args.native_library:
        raise ValueError("R did not run with the specified Methods library")
    runtime["loaded_libn4m"] = args.native_library.name
    observed = results["results"]
    if [row["id"] for row in observed] != list(plans):
        raise ValueError("The R output does not match the ordered case plan")
    cohorts = defaultdict(list)
    failures = []
    for row in observed:
        method, plan = plans[row["id"]]
        if "refusal" in row:
            rejected.append({"method": method, "case": row["id"], "reason": row["refusal"]})
            continue
        case = verified_run(args, runtime, row, plan)
        check, = case["comparisons"]
        cohorts[method].append(case)
        if check["status"] != "pass":
            failures.append({"method": method, "case": case["id"], "comparison": check})
    for method, cases in cohorts.items():
        collect({"method_id": method, "cases": cases}, "learner", args.out / method, args.core_sdk, args.node)
    compared = sum(map(len, cohorts.values()))
    summary = {"compared": compared, "passed": compared - len(failures), "methods": sorted(cohorts),
               "refusals": rejected, "failures": failures}
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 1 if failures or not cohorts else 0


if __name__ == "__main__":
    raise SystemExit(main())
