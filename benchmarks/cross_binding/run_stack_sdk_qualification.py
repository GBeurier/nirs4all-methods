"""Seal results-only SDK stack executions using the Core evidence collector."""

from __future__ import annotations

import argparse
import hashlib
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
from n4m.ensemble import LinearRidgeStackRegressor, MomentStack
from sklearn.model_selection import KFold

from benchmarks.cross_binding.pipeline_qualification import (
    SDK_ENGINE,
    collect,
    run_sdk_strict,
    write_json,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.run_aom_sdk_qualification import stimulus
from benchmarks.cross_binding.run_prediction_qualification import SpectroDataset
from benchmarks.cross_binding.run_transform_qualification import (
    library_path,
    runtime_versions,
)
from benchmarks.cross_binding.stack_sdk_evidence import TOLERANCE, read_stack_archive

METHODS = {
    "aom_pop.linear_ridge_stack": LinearRidgeStackRegressor,
    "models.ensembles.moment_stack": MomentStack,
}


def measure(inputs: dict, recipe: dict, model_factory) -> dict:
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    sample_ids = fit["sample_ids"] + evaluate["sample_ids"]
    params = recipe["pipeline"][-1]["params"]
    folds = KFold(**recipe["pipeline"][0]["params"])
    width = len(inputs["response_names"])
    x = np.asarray(fit["x"], dtype=np.float32)
    y = np.asarray(fit["y"], dtype=np.float64).reshape(len(x), width)
    query = np.asarray(evaluate["x"], dtype=np.float32)
    truth = np.asarray(evaluate["y"], dtype=np.float64).reshape(len(query), width)
    runtime = {}
    if recipe["pipeline"][-1]["qualification_route"] == "dag-ml":
        data = SpectroDataset("stack-qualification")
        for block, partition in ((fit, "train"), (evaluate, "test")):
            data.add_samples(
                np.asarray(block["x"], dtype=np.float32),
                indexes={"partition": partition},
            )
            data.add_targets(np.asarray(block["y"], dtype=np.float64))
            data.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])
        data.set_task_type("regression")
        with tempfile.TemporaryDirectory(prefix="stack-sdk-results-") as temporary:
            path = Path(temporary) / "pipeline.json"
            execution = write_sdk_pipeline(path, [folds, model_factory(**params)])
            started = perf_counter()
            result, receipt = run_sdk_strict(
                str(path),
                data,
                engine=SDK_ENGINE,
                verbose=0,
                results_path=Path(temporary),
                workspace_path=temporary,
                save_artifacts=False,
                save_charts=False,
                random_state=0,
            )
            runtime = {
                "elapsed_ms": (perf_counter() - started) * 1000,
                "sdk_execution": execution,
                "engine_receipt": receipt,
                "execution_engine": receipt["engine"],
            }
            records = result.predictions.to_dicts(load_arrays=True)
        validation = [
            row
            for row in records
            if row["partition"] == "val" and str(row["fold_id"]).isdigit()
        ]
        final = [
            row
            for row in records
            if row["partition"] == "test" and row["fold_id"] == "final"
        ]
        if len(validation) != folds.n_splits or len(final) != 1:
            raise ValueError(
                "Expected each SDK validation fold and exactly one held-out refit"
            )

        def aligned(rows, ids):
            mapped = {}
            for row in rows:
                indices = row["sample_indices"]
                if isinstance(indices, str):
                    import json

                    indices = json.loads(indices)
                values = np.asarray(row["y_pred"]).reshape(len(indices), width)
                for index, value in zip(indices, values, strict=True):
                    sample = sample_ids[index]
                    if sample in mapped:
                        raise ValueError(f"Repeated prediction for {sample}")
                    mapped[sample] = value
            if set(mapped) != set(ids):
                raise ValueError(
                    "SDK prediction identities differ from the declared cohort"
                )
            return np.asarray([mapped[sample] for sample in ids])

        oof = aligned(validation, fit["sample_ids"])
        predicted = aligned(final, evaluate["sample_ids"])
    else:
        started = perf_counter()
        oof = np.empty_like(y)
        target = y.ravel() if width == 1 else y
        for train, validate in folds.split(x):
            oof[validate] = (
                model_factory(**params)
                .fit(x[train], target[train])
                .predict(x[validate])
                .reshape(-1, width)
            )
        predicted = (
            model_factory(**params).fit(x, target).predict(query).reshape(-1, width)
        )
        runtime = {"elapsed_ms": (perf_counter() - started) * 1000}

    return {
        "measurement": runtime,
        "outputs": [
            {
                "name": name,
                "input_partition": partition,
                "sample_ids": ids,
                "response_ids": inputs["response_names"],
                "values": values.tolist(),
            }
            for name, partition, ids, values in (
                ("oof_prediction", "fit", fit["sample_ids"], oof),
                ("heldout_prediction", "evaluate", evaluate["sample_ids"], predicted),
            )
        ],
        "metrics": {
            "oof_rmse": float(np.sqrt(np.mean((oof - y) ** 2))),
            "heldout_rmse": float(np.sqrt(np.mean((predicted - truth) ** 2))),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument(
        "--joint-moment",
        action="store_true",
        help="Measure the two-response MomentStack profile",
    )
    args = parser.parse_args()
    if args.replay:
        for path in args.replay:
            evidence = read_stack_archive(path, args.core_sdk, args.node)
            result = measure(
                evidence["dataset"],
                evidence["recipe"],
                METHODS[evidence["run"]["method"]],
            )
            if result != evidence["result"]:
                raise ValueError(f"{path}: stored results differ from recipe refit")
            print(path, "exact results-only replay")
        return
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    for method, model_factory in METHODS.items():
        if args.joint_moment and model_factory is not MomentStack:
            continue
        data = stimulus(36, 24)
        data["response_names"] = ["y"]
        name = "default-single-response-sdk-v1"
        if args.joint_moment:
            data["response_names"] = ["y", "y_aux"]
            name = "default-joint-response-sdk-v1"
            for block in (data["fit"], data["evaluate"]):
                x = np.asarray(block["x"], dtype=np.float32)
                block["y"] = np.column_stack(
                    [block["y"], x[:, 2] - 0.4 * x[:, 4]]
                ).tolist()
        runs = []
        for role, engine in (("reference", "standalone"), ("binding", "dag-ml")):
            recipe = {
                "language": "Python",
                "engine": "dag-ml",
                "compute_dtype": "float64",
                "pipeline": [
                    {
                        "id": "folds",
                        "operator": "sklearn.model_selection.KFold",
                        "params": {"n_splits": 3},
                    },
                    {
                        "id": "learner",
                        "method": method,
                        "qualification_route": engine,
                        "operator": f"{model_factory.__module__}.{model_factory.__name__}",
                        "params": model_factory().get_params(deep=False),
                    },
                ],
            }
            observed = measure(data, recipe, model_factory)
            if role == "binding":
                perturbed = {
                    **data,
                    "evaluate": {
                        **data["evaluate"],
                        "y": (128 - 8 * np.asarray(data["evaluate"]["y"])).tolist(),
                    },
                }
                if (
                    observed["outputs"]
                    != measure(perturbed, recipe, model_factory)["outputs"]
                ):
                    raise ValueError(
                        f"{method}: held-out targets changed the SDK predictions"
                    )
            runs.append(
                {
                    **observed,
                    "id": f"python-{role}",
                    "role": role,
                    "mode": "in-n4a",
                    "recipe": recipe,
                    "runtime": {
                        **native,
                        **(sdk if role == "binding" else {}),
                        "engine": engine,
                        **(
                            {"execution_engine": observed["measurement"]["execution_engine"]}
                            if role == "binding"
                            else {}
                        ),
                        **(
                            {"heldout_target_perturbation": "predictions unchanged"}
                            if role == "binding"
                            else {}
                        ),
                    },
                }
            )
        controls = []
        for ref, actual in zip(runs[0]["outputs"], runs[1]["outputs"], strict=True):
            assert (
                actual["sample_ids"] == ref["sample_ids"]
                and actual["response_ids"] == ref["response_ids"]
            )
            np.testing.assert_allclose(
                actual["values"], ref["values"], atol=TOLERANCE, rtol=0
            )
            controls.append(
                {
                    "output": actual["name"],
                    "metric": "max_abs",
                    "value": float(
                        np.max(np.abs(np.asarray(actual["values"]) - ref["values"]))
                    ),
                    "tolerance": TOLERANCE,
                    "status": "pass",
                }
            )
        case = {"id": name, "inputs": data, "runs": runs, "comparisons": controls}
        collect(
            {"method_id": method, "cases": [case]},
            "learner",
            args.out / method,
            args.core_sdk,
            args.node,
        )
        for role in ("reference", "binding"):
            path = args.out / method / name / f"python-{role}.n4a"
            archive = read_stack_archive(path, args.core_sdk, args.node)
            assert (
                archive["result"]["outputs"]
                == runs[0 if role == "reference" else 1]["outputs"]
            )
        write_json(args.out / f"{method}.json", controls)
        print(method, controls)


if __name__ == "__main__":
    main()
