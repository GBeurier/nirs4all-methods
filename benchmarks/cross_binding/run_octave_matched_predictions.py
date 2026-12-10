# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run archived portable regression cases through the DAG-ML Octave RolePipeline controller.

Each eligible Python SDK archive (single Methods role after fold selection) is
refitted on its calibration rows by DAG REFIT in one GNU Octave worker, then
replayed target-free on its held-out rows in a fresh worker. The controller
attests the binary64 matrices it received; they must equal the archive's
effective inputs. Cases whose inputs the owner route cannot carry are recorded
as refusals with the owner's own message where it raises one.
"""

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from dag_ml import _dag_ml as dag_native

from benchmarks.cross_binding.archived_prediction_sources import (
    PORTABLE_RUN,
    archived_cases,
    attest_effective_inputs,
)
from benchmarks.cross_binding.execution_host import execution_host
from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    prediction_runtime_identity,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.qualify_predict import BINDING_TOLERANCE, encode_array
from benchmarks.cross_binding.run_octave_dag_prediction_qualification import (
    OWNER_ADAPTER,
    OWNER_DRIVER,
    SOURCE,
    file_sha256,
    owner_adapter,
    run_dag_octave,
)
from benchmarks.cross_binding.run_sdk_prediction_variants import compare

OCTAVE_RUN = "octave-dag-sdk-prediction"
ARCHIVED_FIT_KEYS = {"x", "x_dtype", "y", "sample_ids"}
# The owner's Python driver raises AssertionError from require(); Octave error frames
# arrive as RuntimeError, wrapped by DAG-ML as DagMlRuntimeError when raised inside a
# phase callback. Anything else is a defect of this runner or the route.
OWNER_REFUSALS = (AssertionError, RuntimeError, dag_native.DagMlRuntimeError)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def refusal(method, case, stage, reason):
    return {"method": method, "case": case, "stage": stage, "reason": reason}


def owner_input_refusal(adapter, args, arrays, data, target_names):
    """Ask the owner's controller preparation to accept matrices it cannot carry."""
    fit = data["fit"]
    width = arrays["x_train"].shape[1]
    source = {SOURCE: {"sample_ids": fit["sample_ids"], "rows": arrays["x_train"].tolist(),
                       "feature_names": [f"x{i}" for i in range(width)]}}
    targets = {"sample_ids": fit["sample_ids"], "values": arrays["y_train"].tolist()}
    with TemporaryDirectory(prefix="octave-refusal-", dir=args.out) as temp:
        try:
            options = {} if target_names == ("y",) else {"target_names": target_names}
            adapter.prepare_octave(args.octave, Path(temp), "probe", source, {}, targets, **options)
        except AssertionError as error:
            return str(error)
    raise ValueError("The owner controller accepted inputs this runner expected it to refuse")


def plan_case(args, adapter, method, case):
    """Return (plan, None) for an eligible archive or (None, refusal)."""
    archive = args.preview / case["native"]
    source = read_archive(archive, args.core_sdk, args.node)
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read("dataset.json")
    if sha(raw) != source["datasetSha256"]:
        raise ValueError(f"{case['id']}: dataset bytes differ from the Core archive")
    data = json.loads(raw)
    fit, evaluate = data["fit"], data["evaluate"]
    run, recipe = source["run"], source["recipe"]
    pipeline = recipe["pipeline"]
    if (run["method"], run["mode"], recipe["language"]) != (method, "in-n4a", "Python"):
        raise ValueError(f"{case['id']}: the index names a different archived method or recipe")
    if (len(pipeline) != 2 or pipeline[0].get("operator") != "sklearn.model_selection.KFold"
            or not pipeline[-1].get("operator", "").startswith("n4m.roles.")):
        return None, refusal(method, case["id"], "pipeline",
                             "The DAG Octave RolePipeline route replays one Methods role after fold "
                             "selection; this archive records another pipeline structure")
    # Same effective-input normalization as the archived SDK run: binary32-stored
    # spectra widened to binary64, targets rounded to binary32 then widened.
    arrays = {"x_train": np.asarray(fit["x"], dtype="<f8"),
              "y_train": np.asarray(fit["y"], dtype="<f4").astype("<f8"),
              "x_eval": np.asarray(evaluate["x"], dtype="<f8")}
    effective = {key: sha(encode_array(values)) for key, values in arrays.items()}
    runtime = prediction_runtime_identity(run["runtime"])
    if (runtime.get("native_library_sha256"), runtime.get("library_revision")) != (args.native_sha, args.methods_revision):
        raise ValueError(f"{case['id']}: the archive used another Methods library")
    refit = attest_effective_inputs(source, data, args.sdk_runtime, effective)
    weighted = bool(recipe.get("fit_influence"))
    extra = set(fit) - ARCHIVED_FIT_KEYS - ({"physical_sample_ids"} if weighted else set())
    if extra:
        return None, refusal(method, case["id"], "controller-input",
                             f"The DAG Octave RolePipeline controller has no input for {', '.join(sorted(extra))}")
    targets = arrays["y_train"]
    if targets.ndim != 2 or targets.shape[0] != len(fit["sample_ids"]) or not targets.shape[1]:
        raise ValueError(f"{case['id']}: the archived calibration target must be an aligned matrix")
    target_names = ("y",) if targets.shape[1] == 1 else tuple(f"y{i}" for i in range(targets.shape[1]))
    finite = all(np.all(np.isfinite(values)) for values in arrays.values())
    allow_missing = (not finite and method == "models.specialized.missing_aware_nipals"
                     and np.all(np.isfinite(targets))
                     and not any(np.any(np.isinf(arrays[key])) for key in ("x_train", "x_eval")))
    if not finite and not allow_missing:
        return None, refusal(method, case["id"], "owner-input", owner_input_refusal(adapter, args, arrays, data, target_names))
    params = dict(pipeline[-1]["params"])
    additional = {name: params.pop(alias) for name, alias in (("block_sizes", "blocks"), ("feature_groups", "feature_groups"))
                  if alias in params}
    weight_replay = None
    if weighted:
        from benchmarks.cross_binding.run_prediction_qualification import (
            archived_refit_sample_weight,
        )

        additional["sample_weight"], weight_replay = archived_refit_sample_weight(source, data)
    fit_recipe = dict(additional)
    if recipe.get("target_domain"):
        domain = data["target_domain"]
        ids = domain["sample_ids"]
        values = np.asarray(domain["x"], dtype="<f8")
        if (len(set(ids)) != len(ids) or set(ids) & set(fit["sample_ids"] + evaluate["sample_ids"])
                or values.shape != (len(ids), arrays["x_train"].shape[1]) or not np.all(np.isfinite(values))):
            raise ValueError(f"{case['id']}: target-domain rows have invalid sample IDs or features")
        additional["X_target"] = values.tolist()
        fit_recipe["X_target"] = "target_domain"
    plan = {"method": method, "case": case, "source": source, "data": data, "arrays": arrays,
            "effective": effective, "params": params, "target_names": target_names,
            "fit_inputs": additional, "fit_recipe": fit_recipe, "allow_missing": allow_missing,
            "weight_replay": weight_replay, "python_refit_replay": refit}
    return plan, None


def execute(args, adapter, plan):
    """Fit and replay one archived case through DAG/Octave and compare it with the archive."""
    method, source, data, arrays = (plan[key] for key in ("method", "source", "data", "arrays"))
    identifier = source["run"]["scenario"]
    fit, evaluate = data["fit"], data["evaluate"]
    names = [f"x{i}" for i in range(arrays["x_train"].shape[1])]
    # The DAG table carries the effective binary64 values; feature names are positional.
    dataset = {"fit": {"sample_ids": fit["sample_ids"], "x": arrays["x_train"].tolist(),
                       "y": arrays["y_train"].tolist(), "feature_names": names},
               "evaluate": {"sample_ids": evaluate["sample_ids"], "x": arrays["x_eval"].tolist(),
                            "feature_names": names}}
    steps = [{"methodId": method, "params": plan["params"]}]
    label = "reg-" + sha(f"{method}/{identifier}".encode())[:12]
    with TemporaryDirectory(prefix="octave-matched-", dir=args.out) as temp:
        try:
            started = perf_counter()
            values, runtime, dsl, artifact = run_dag_octave(
                args, adapter, dataset, steps, {}, label, Path(temp), target_names=plan["target_names"],
                allow_training_rows=args.allow_transient_training_rows, fit_inputs=plan["fit_inputs"],
                allow_missing=plan["allow_missing"])
            elapsed_ms = (perf_counter() - started) * 1000
        except OWNER_REFUSALS as error:
            # Keep the owner's own message: an Octave "error:" line from the worker's
            # stderr, else the last line of a wrapped callback traceback.
            lines = [line.strip() for line in str(error).strip().splitlines() if line.strip()]
            message = next((line[line.index("error:"):] for line in lines
                            if "error:" in line and not line.endswith("called from")), lines[-1])
            return None, {**refusal(method, plan["case"]["id"], "octave-controller",
                                    f"{type(error).__name__}: {message}"), "detail": str(error)}
    raw = {key: sha(values_.tobytes()) for key, values_ in arrays.items()}
    attested = runtime.get("attested_input_sha256")
    if (runtime.get("input_transport") != "binary64 little-endian" or attested is None
            or attested["x_train"] != raw["x_train"] or attested["y_train"] != raw["y_train"]
            or runtime["fit_sample_ids"] != fit["sample_ids"] or runtime["replay_sample_ids"] != evaluate["sample_ids"]
            or sorted(runtime["effective_replay_sample_ids"]) != sorted(evaluate["sample_ids"])):
        raise ValueError(f"{identifier}: the Octave controller did not attest the archived binary64 inputs")
    runtime.update(
        build_profile="dev-release", engine="dag-ml-octave-role-pipeline",
        library_revision=args.methods_revision,
        methods_revision=args.methods_revision, native_library_sha256=args.native_sha,
        input_archive_sha256=source["sha256"], dataset_sha256=source["datasetSha256"],
        effective_input_sha256=plan["effective"], effective_input_raw_f64le_sha256=raw,
        effective_input_shapes={key: list(v.shape) for key, v in arrays.items()},
        refit_artifact_sha256=sha(artifact), dag_label=label,
        transient_training_rows_allowed=args.allow_transient_training_rows,
        dag_revision=args.dag_adapter_revision, dag_version=importlib.metadata.version("dag-ml"),
        dag_extension_sha256=file_sha256(Path(dag_native.__file__)),
        dag_octave_adapter_sha256=file_sha256(args.dag_source / OWNER_ADAPTER),
        dag_octave_driver_sha256=file_sha256(args.dag_source / OWNER_DRIVER),
        elapsed_ms=elapsed_ms, timing_host=execution_host(),
        timing_scope="DAG REFIT and cold PREDICT in Octave processes",
        scope="DAG REFIT on the calibration rows, then target-free replay of the held-out rows "
              "in a separate Octave worker",
    )
    if plan["python_refit_replay"]:
        runtime["python_refit_replay"] = plan["python_refit_replay"]
    if weight_replay := plan["weight_replay"]:
        if runtime["fit_input_raw_f64le_sha256"]["sample_weight"] != weight_replay["sample_weight_sha256"]:
            raise ValueError(f"{identifier}: the Octave fit used different weights from the verified Python replay")
        runtime["weight_refit_replay"] = weight_replay
    sample_ids = evaluate["sample_ids"]
    run = {"id": OCTAVE_RUN, "role": "binding", "mode": "in-n4a", "runtime": runtime,
           "recipe": {"language": "Octave",
                      "pipeline": [{"id": "learner", "kind": "model", "inputs": [],
                                    "operator": "n4m.RolePipeline", "steps": steps}],
                      "dag_recipe": dsl},
           "outputs": [{"name": "prediction", "sample_ids": sample_ids, "values": values}]}
    if plan["fit_recipe"]:
        run["recipe"]["fit_inputs"] = plan["fit_recipe"]
    comparison = compare(run, source["result"], BINDING_TOLERANCE, OCTAVE_RUN, args.source_run)
    return {"id": f"{identifier}-octave-dag", "inputs": data, "runs": [run],
            "comparisons": [{**comparison, "right_archive_sha256": source["sha256"],
                             "dataset_sha256": source["datasetSha256"]}]}, None


def verify_sealed(root, method, cases, sdk, node):
    """Reopen every results-only archive and require the recorded run and dataset unchanged."""
    for case in cases:
        (run,) = case["runs"]
        stored = read_archive(root / case["id"] / f"{run['id']}.n4a", sdk, node)
        if (stored["datasetSha256"] != case["comparisons"][0]["dataset_sha256"]
                or stored["run"]["method"] != method or stored["run"]["runtime"] != run["runtime"]
                or stored["recipe"] != run["recipe"] or stored["result"]["outputs"] != run["outputs"]):
            raise ValueError(f"{method}/{case['id']}: the sealed archive changed its run")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("preview", "dag-source", "octave", "methods-octave", "native-library", "core-sdk", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--dag-adapter-revision", required=True,
                        help="Exact Git commit of the DAG Octave driver and adapter source")
    parser.add_argument("--method", action="append", help="Restrict to these method IDs (repeatable)")
    parser.add_argument("--allow-transient-training-rows", action="store_true",
                        help="Allow retained synthetic training rows in the in-memory replay state. The .n4a stores results only.")
    parser.add_argument("--node", default="node")
    parser.add_argument("--source-run", default=PORTABLE_RUN, help="Run name of the archived Python operand (default python-dev-release)")
    parser.add_argument("--unmatched", action="store_true", help="Also replay cases without a matched receipt")
    parser.add_argument("--attest-python-refit", action="store_true",
                        help="Replay the Python refit of archives that recorded no effective inputs (pinned SDK runtime)")
    parser.add_argument("--case", action="append", metavar="METHOD/SCENARIO", help="Restrict to these cases")
    args = parser.parse_args()
    for key in ("native_library", "methods_octave", "octave", "dag_source", "core_sdk"):
        setattr(args, key, getattr(args, key).resolve(strict=True))
    if args.out.exists():
        raise FileExistsError(args.out)
    args.native_sha = file_sha256(args.native_library)
    os.environ["DAG_ML_OCTAVE_METHODS_PATH"] = str(args.methods_octave)
    adapter = owner_adapter(args.dag_source, args.dag_adapter_revision)
    library = ctypes.CDLL(str(args.native_library))
    library.n4m_get_git_revision.restype = ctypes.c_char_p
    args.methods_revision = library.n4m_get_git_revision().decode()
    args.sdk_runtime = None
    if args.attest_python_refit:
        from benchmarks.cross_binding.run_transform_qualification import (
            runtime_versions,
        )

        native_runtime, args.sdk_runtime = runtime_versions(args.native_library)
        if native_runtime["native_library_sha256"] != args.native_sha or native_runtime["library_revision"] != args.methods_revision:
            raise ValueError("The Python qualification environment loaded another Methods library")
    args.out.mkdir(parents=True)
    index = json.loads((args.preview / "index.json").read_bytes())
    cohorts, refusals, failures = defaultdict(list), [], []
    for method, case in archived_cases(index, methods=args.method, cases=args.case, source_run=args.source_run,
                                       matched=not args.unmatched, kinds=("prediction", None) if args.unmatched else ("prediction",)):
        plan, refused = plan_case(args, adapter, method, case)
        if plan is not None:
            result, refused = execute(args, adapter, plan)
        if refused is not None:
            refusals.append(refused)
            print(f"{method}/{case['id']}: refused ({refused['stage']})", flush=True)
            continue
        (check,) = result["comparisons"]
        cohorts[method].append(result)
        print(f"{method}/{case['id']}: {check['status']} max|Δ| {check['max_absolute_difference']:.3g}",
              flush=True)
        if check["status"] != "pass":
            failures.append({"method": method, "case": result["id"], "comparison": check})
    if file_sha256(args.native_library) != args.native_sha:
        raise ValueError("Methods runtime changed during qualification")
    receipt = args.out / "receipt"
    receipt.mkdir()
    for method, cases in cohorts.items():
        collect({"method_id": method, "cases": cases}, "learner", receipt / method, args.core_sdk, args.node)
        verify_sealed(receipt / method, method, cases, args.core_sdk, args.node)
    compared = sum(map(len, cohorts.values()))
    summary = {"compared": compared, "passed": compared - len(failures), "refused": len(refusals),
               "methods": {method: len(cases) for method, cases in sorted(cohorts.items())},
               "max_absolute_difference": max((case["comparisons"][0]["max_absolute_difference"]
                                               for cases in cohorts.values() for case in cases), default=None),
               "native_library_sha256": args.native_sha, "methods_revision": args.methods_revision,
               "dag_adapter_revision": args.dag_adapter_revision,
               "refusals": refusals, "failures": failures}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "refusals"}, indent=2))
    return 1 if failures or not cohorts else 0


if __name__ == "__main__":
    raise SystemExit(main())
