# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure original AOM, POP and multibranch calibration through the Python SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np
from n4m import roles
from n4m._ffi import library_path
from n4m.ensemble import LinearRidgeStackRegressor, compress_linear_stack
from n4m.model_selection.aom_campaign import AOMStagedChainCampaignRegressor
from n4m.model_selection.aom_search import AOMScreenRefitRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    write_json,
)
from benchmarks.cross_binding.run_prediction_qualification import sdk_predictions
from benchmarks.cross_binding.run_transform_qualification import runtime_versions

IDENTITY = {"op_kinds": [0], "param_offsets": [0, 0], "op_params": []}
BANK = {"op_kinds": [0, 7], "param_offsets": [0, 0, 1], "op_params": [1]}
ONE_CHAIN = {
    "op_kinds": [0],
    "param_offsets": [0, 0],
    "chain_params": [],
}
CHAINS = {
    "chain_offsets": [0, 1, 2],
    "op_kinds": [0, 7],
    "param_offsets": [0, 0, 1],
    "chain_params": [1],
}
RIDGE = {"ridge_lambdas": [0.125, 1.0], "cv": 3}
PLS = {"pls_components": [1, 2], "cv": 3}
ALPHAS = {"alphas": [0.125, 1.0], "cv": 3}


class AffineStackCompression(RegressorMixin, BaseEstimator):
    """Adapt the affine export procedure for the SDK model step."""

    def __init__(
        self, base_coefficients, base_intercepts, meta_weights, meta_intercept
    ):
        self.base_coefficients = base_coefficients
        self.base_intercepts = base_intercepts
        self.meta_weights = meta_weights
        self.meta_intercept = meta_intercept

    def fit(self, X, y):
        self.predictor_ = compress_linear_stack(
            self.base_coefficients,
            self.base_intercepts,
            self.meta_weights,
            self.meta_intercept,
        )
        return self

    def predict(self, X):
        return self.predictor_.predict(X)


CAMPAIGN = {
    "cv": 3,
    "ridge_lambdas": [0.125, 1.0],
    "pls_components": [1, 2],
    "top_k": 4,
    "refit_top_k": 3,
    "chain_chunk_size": 2,
    "scale_x": False,
}
COMPRESSION = {
    "base_intercepts": [0.5, 2.0],
    "meta_weights": [[2.0], [-0.5]],
    "meta_intercept": [0.25],
}

# The compact estimator profiles below use their public generated role, including
# roles that dispatch to existing dedicated APIs behind the ABI.
CASES = {
    "aom_chain_fixed_fit": (
        roles.AOMFixedCandidate,
        {**ONE_CHAIN, "head": "ridge", "param": 0.125},
    ),
    "aom_chain_ridge_pls": (roles.AOMChainRidgePLS, {**CHAINS, **RIDGE, **PLS}),
    "aom_chain_screen_refit": (
        AOMScreenRefitRegressor,
        {**CAMPAIGN, "chains": [["identity"], [["finite_difference", [1]]]]},
    ),
    "aom_staged_chain_campaign": (
        AOMStagedChainCampaignRegressor,
        {**CAMPAIGN, "plan": "compact", "max_chains": 4, "refit_per_head_top_k": 1},
    ),
    "aom_chain_sweep": (
        roles.AOMChainSweep,
        {**CHAINS, **RIDGE, **PLS, "heads": "ridge_pls"},
    ),
    "aom_pls": (roles.AOMPLS, {**BANK, "max_components": 2}),
    "aom_pls_superblock": (roles.AOMPLSSuperblock, {**BANK, **PLS}),
    "aom_ridge_pls_superblock": (roles.AOMRidgePLSSuperblock, {**BANK, **RIDGE, **PLS}),
    "aom_sweep": (roles.AOMSweep, {**RIDGE, **PLS, "heads": "ridge_pls"}),
    "calibration": (
        roles.AOMCalibration,
        {"max_components": 2, "branches": [0, 1], "max_depth": 1},
    ),
    "linear_ridge_stack": (
        LinearRidgeStackRegressor,
        {"operators": ["identity"], **ALPHAS, "meta_alphas": [0.25]},
    ),
    "linear_stack_compress": (AffineStackCompression, COMPRESSION),
    "operator_pls_stack": (roles.AOMOperatorPLSStack, {**ALPHAS, "components": [1, 2]}),
    "pop_pls": (roles.POPPLS, {**BANK, "max_components": 2}),
    "ridge_active_superblock": (
        roles.AOMRidgeActiveSuperblock,
        {**BANK, **ALPHAS, "active_top_m": 2},
    ),
    "ridge_blender": (roles.AOMRidgeBlender, RIDGE),
    "ridge_global": (roles.AOMRidgeGlobal, {**BANK, **RIDGE}),
    "ridge_mkl_superblock": (
        roles.AOMRidgeMKLSuperblock,
        {**BANK, **ALPHAS, "mkl_top_k": 2},
    ),
    "ridge_superblock": (roles.AOMRidgeSuperblock, {**BANK, **ALPHAS}),
    "robust_hpo": (roles.AOMRobustHPO, {"cv": 3, "heads": "ridge_pls"}),
}
MULTIBRANCH = "models.neural.multibranch_regressor"
STANDALONE = "standalone-owner-conformance"
ANALYTICAL = "analytical-witness"


UNSCALED = {"scale_x": False, "scale_y": False}
SINGLE_PLS = {**BANK, "max_components": 1, "cv": 3, **UNSCALED}
SINGLE_RIDGE = {**IDENTITY, "alphas": [0.125], "block_scaling": "none"}
RIDGE_CAMPAIGN = {
    **CAMPAIGN,
    **UNSCALED,
    "heads": ["ridge"],
    "refit_top_k": 4,
}
ANALYTICAL_CASES = {
    "aom_chain_screen_refit": (
        "screen-ridge",
        {
            **RIDGE_CAMPAIGN,
            "chains": [["identity"], [["finite_difference", [1]]]],
        },
    ),
    "aom_chain_ridge_pls": (
        "rank-one-pls",
        {
            **ONE_CHAIN,
            "chain_offsets": [0, 1],
            "cv": 3,
            "pls_components": [1],
            "ridge_lambdas": [0.0],
        },
    ),
    "aom_staged_chain_campaign": (
        "screen-ridge",
        {
            **RIDGE_CAMPAIGN,
            "stages": [
                {
                    "name": "identity-difference",
                    "profile": "lab",
                    "families": {
                        "identity": [["identity", []]],
                        "difference": [["finite_difference", [1]]],
                    },
                    "templates": [["identity"], ["difference"]],
                }
            ],
            "refit_per_head_top_k": 4,
        },
    ),
    "aom_chain_fixed_fit": (
        "ridge",
        {**ONE_CHAIN, "head": "ridge", "param": 0.125, **UNSCALED},
    ),
    "aom_chain_sweep": (
        "ridge",
        {
            **ONE_CHAIN,
            "chain_offsets": [0, 1],
            "cv": 3,
            "heads": "ridge",
            "ridge_lambdas": [0.125],
            **UNSCALED,
        },
    ),
    "aom_pls": ("screen-pls", SINGLE_PLS),
    "pop_pls": ("screen-pls", SINGLE_PLS),
    "aom_pls_superblock": (
        "rank-one-pls",
        {
            **IDENTITY,
            "pls_components": [1],
            "block_scaling": "none",
        },
    ),
    "aom_ridge_pls_superblock": (
        "rank-one-pls",
        {
            **IDENTITY,
            "pls_components": [1],
            "ridge_lambdas": [0.0],
            "block_scaling": "none",
        },
    ),
    "ridge_global": ("ridge", {**IDENTITY, "ridge_lambdas": [0.125], **UNSCALED}),
    "ridge_superblock": ("ridge", SINGLE_RIDGE),
    "ridge_active_superblock": ("ridge", {**SINGLE_RIDGE, "active_top_m": 1}),
    "ridge_mkl_superblock": ("ridge", {**SINGLE_RIDGE, "mkl_top_k": 1}),
    "linear_ridge_stack": (
        "oof-ridge",
        {
            "operators": ["identity"],
            "alphas": [0.125],
            "meta_alphas": [0.25],
            "cv": 3,
        },
    ),
    "linear_stack_compress": ("composed-affine", COMPRESSION),
}


def model_factory(step: dict):
    factory = (
        roles.MultibranchRegressor
        if step["method"] == MULTIBRANCH
        else CASES[step["method"].removeprefix("aom_pop.")][0]
    )
    if step["operator"] != operator_name(factory):
        raise ValueError(f"Unexpected operator for {step['method']}")
    return factory(
        **{key: value for key, value in step["params"].items() if key != "blocks"}
    )


def operator_name(factory: type) -> str:
    if factory is AffineStackCompression:
        return "n4m.ensemble.compress_linear_stack"
    if factory is AOMScreenRefitRegressor:
        return "n4m.model_selection.aom_search.AOMScreenRefitRegressor"
    if factory is AOMStagedChainCampaignRegressor:
        return "n4m.model_selection.aom_campaign.AOMStagedChainCampaignRegressor"
    module = "n4m.ensemble" if factory is LinearRidgeStackRegressor else "n4m.roles"
    return f"{module}.{factory.__name__}"


def stimulus(rows: int, columns: int) -> dict:
    rng = np.random.default_rng(81488)
    shape = np.linspace(-1, 1, columns)
    x = rng.normal(size=(rows + 9, columns)) * 0.35
    x += rng.normal(size=(len(x), 1)) * shape
    x += rng.normal(size=(len(x), 1)) * shape**2
    x = x.astype(np.float32)
    y = (2.5 * (x @ shape / columns) + x[:, 1] / 4 + 0.35).astype(np.float32)
    return {
        role: {
            "x": x[span].tolist(),
            "x_dtype": "float32",
            "y": y[span, None].tolist(),
            "sample_ids": [f"{role}-{i + 1}" for i in range(len(x[span]))],
        }
        for role, span in (("fit", slice(None, rows)), ("evaluate", slice(rows, None)))
    }


def predict_direct(data: dict, recipe: dict) -> dict:
    fit, evaluate = data["fit"], data["evaluate"]
    x, y = (np.asarray(fit[key], dtype=np.float64) for key in ("x", "y"))
    query = np.asarray(evaluate["x"], dtype=np.float64)
    step = recipe["pipeline"][-1]
    fit_inputs = (
        {"blocks": step["params"]["blocks"]} if "blocks" in step["params"] else {}
    )
    estimator = model_factory(step).fit(x, y.ravel(), **fit_inputs)
    values = np.asarray(estimator.predict(query)).reshape(len(query), -1)
    return prediction(values, evaluate)


def ridge_prediction(
    x: np.ndarray, y: np.ndarray, query: np.ndarray, alpha: float
) -> np.ndarray:
    centered = x - x.mean(axis=0)
    gram = centered.T @ centered + alpha * np.eye(x.shape[1])
    coefficients = np.linalg.solve(gram, centered.T @ (y - y.mean(axis=0)))
    return (query - x.mean(axis=0)) @ coefficients + y.mean(axis=0)


def pls1_prediction(x: np.ndarray, y: np.ndarray, query: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0)
    weight = centered.T @ (y - y.mean(axis=0))
    score = centered @ weight
    slope = score.T @ (y - y.mean(axis=0)) / np.sum(score**2)
    return (query - x.mean(axis=0)) @ weight @ slope + y.mean(axis=0)


def first_difference(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (1, 1)))
    return (padded[:, 2:] - padded[:, :-2]) / 2


def screen_control(x, y, query, folds, equation, parameters):
    candidates = []
    ridge = equation == "screen-ridge"
    strengths = parameters["ridge_lambdas"] if ridge else [None]
    for fit, evaluate in ((x, query), (first_difference(x), first_difference(query))):
        for strength in strengths:
            predict = (
                partial(ridge_prediction, alpha=strength) if ridge else pls1_prediction
            )

            errors = []
            for fold in range(parameters["cv"]):
                train = folds != fold
                residuals = predict(fit[train], y[train], fit[~train]) - y[~train]
                errors.append(np.square(residuals))
            loss = (
                np.sqrt(np.mean(np.concatenate(errors)))
                if ridge
                else np.mean([np.sqrt(np.mean(error)) for error in errors])
            )
            candidates.append((loss, predict(fit, y, evaluate)))
    return min(candidates, key=lambda candidate: candidate[0])[1]


def predict_analytically(data: dict, step: dict) -> dict:
    fit, evaluate = data["fit"], data["evaluate"]
    x, y = (np.asarray(fit[key], dtype=np.float64) for key in ("x", "y"))
    query = np.asarray(evaluate["x"], dtype=np.float64)
    equation = step["equation"]
    if equation == "ridge":
        values = ridge_prediction(x, y, query, 0.125)
    elif equation == "rank-one-pls":
        values = pls1_prediction(x, y, query)
    elif equation in {"screen-ridge", "screen-pls", "oof-ridge"}:
        # The owner default contiguous allocation is floor(row * cv / rows).
        folds = np.arange(len(x)) * step["params"]["cv"] // len(x)
        if equation != "oof-ridge":
            return prediction(
                screen_control(x, y, query, folds, equation, step["params"]), evaluate
            )
        oof = np.empty_like(y)
        for fold in range(3):
            train = folds != fold
            oof[~train] = ridge_prediction(x[train], y[train], x[~train], 0.125)
        values = ridge_prediction(oof, y, ridge_prediction(x, y, query, 0.125), 0.25)
    elif equation == "composed-affine":
        params = step["params"]
        base = query @ params["base_coefficients"] + params["base_intercepts"]
        values = base @ params["meta_weights"] + params["meta_intercept"]
    else:
        raise ValueError(f"Unknown AOM control equation: {equation}")
    return prediction(values, evaluate)


def prediction(values: np.ndarray, evaluate: dict) -> dict:
    target = np.asarray(evaluate["y"])
    if values.shape != target.shape or not np.isfinite(values).all():
        raise ValueError("Unexpected held-out prediction matrix")
    return {
        "outputs": [
            {
                "name": "prediction",
                "sample_ids": evaluate["sample_ids"],
                "values": values.tolist(),
            }
        ],
        "metrics": {
            "heldout_rmse": float(np.sqrt(np.mean(np.square(values - target))))
        },
    }


def compare(binding: dict, reference: dict, tolerance: float, scope: str) -> dict:
    (observed,), (expected,) = binding["outputs"], reference["outputs"]
    if observed["sample_ids"] != expected["sample_ids"]:
        raise ValueError("Predictions have different sample identities")
    error = float(np.max(np.abs(np.asarray(observed["values"]) - expected["values"])))
    return {
        "left": "python-binding",
        "right": "python-reference",
        "metric": "max_abs",
        "value": error,
        "tolerance": tolerance,
        "max_absolute_difference": error,
        "status": "pass" if error <= tolerance else "fail",
        "evidence_basis": scope,
    }


def run_recipe(name: str, inputs: dict, recipe: dict) -> dict:
    if recipe["pipeline"][-1]["qualification_route"] == "sdk":
        result = sdk_predictions(name, inputs, recipe, model_factory=model_factory)
        altered = {
            **inputs,
            "evaluate": {
                **inputs["evaluate"],
                "y": [[128.0 - 8 * value] for (value,) in inputs["evaluate"]["y"]],
            },
        }
        control = sdk_predictions(name, altered, recipe, model_factory=model_factory)
        if result["outputs"] != control["outputs"]:
            raise ValueError(f"{name}: held-out targets changed refit predictions")
        return result
    if recipe["pipeline"][-1]["qualification_route"] == STANDALONE:
        return predict_direct(inputs, recipe)
    if recipe["pipeline"][-1]["qualification_route"] == ANALYTICAL:
        return predict_analytically(inputs, recipe["pipeline"][-1])
    raise ValueError("Unknown qualification route")


def collect_campaign(out: Path, core: Path, node: str, requested: list[str]) -> None:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    preview = {}
    for key in requested or CASES:
        factory, params = CASES[key]
        method = f"aom_pop.{key}"
        cases = []
        for shape, rows, columns in (("tall", 41, 12), ("wide", 22, 32)):
            inputs = stimulus(rows, columns)
            if factory is AffineStackCompression:
                inputs["evaluate"]["x"][0] = [0.0] * columns
            profiles = [(STANDALONE, None, params)]
            if key in ANALYTICAL_CASES:
                equation, settings = ANALYTICAL_CASES[key]
                profiles.append((ANALYTICAL, equation, settings))
            for basis, equation, settings in profiles:
                if factory is AffineStackCompression:
                    settings = {
                        **settings,
                        "base_coefficients": [[0.5, -0.25]] * columns,
                    }
                name = f"synthetic-{shape}-{basis}-v1"
                cases.append(
                    execute_case(
                        method,
                        name,
                        inputs,
                        factory,
                        settings,
                        basis,
                        equation,
                        native,
                        sdk,
                    )
                )

        collect(
            {"method_id": method, "cases": cases}, "learner", out / method, core, node, archive_direct=True
        )
        preview[method] = preview_entry(method, cases)
        print(f"{method}: {[case['comparisons'][0]['status'] for case in cases]}")

    write_json(out / "index.json", preview)


def collect_multibranch(out: Path, core: Path, node: str) -> None:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    params = {
        "filters": 3,
        "kernel_size": 2,
        "pool_size": 2,
        "embedding_dim": 4,
        "epochs": 30,
        "batch_size": 8,
        "learning_rate": 0.01,
        "seed": 719,
    }
    profiles = (
        ("tall-dense-conv1d", 41, [4, 8], [0, 1], [4, 1, 1, 8, 1, 1], 0),
        ("wide-dense-conv2d", 22, [8, 24], [0, 2], [8, 1, 1, 4, 6, 1], 5),
        (
            "square-dense-conv1d-conv2d",
            26,
            [4, 6, 16],
            [0, 1, 2],
            [4, 1, 1, 6, 1, 1, 4, 4, 1],
            5,
        ),
    )
    cases = []
    for name, rows, blocks, kinds, shapes, hidden in profiles:
        settings = {
            **params,
            "blocks": blocks,
            "branch_kinds": kinds,
            "branch_shapes": shapes,
            "head_hidden": hidden,
        }
        cases.append(
            execute_case(
                MULTIBRANCH,
                f"{name}-v1",
                stimulus(rows, sum(blocks)),
                roles.MultibranchRegressor,
                settings,
                STANDALONE,
                None,
                native,
                sdk,
            )
        )
    out.mkdir(parents=True, exist_ok=False)
    collect(
        {"method_id": MULTIBRANCH, "cases": cases},
        "learner",
        out / MULTIBRANCH,
        core,
        node,
        archive_direct=True,
    )
    write_json(out / "index.json", {MULTIBRANCH: preview_entry(MULTIBRANCH, cases)})
    print(f"{MULTIBRANCH}: {[case['comparisons'][0]['status'] for case in cases]}")


def preview_entry(method: str, cases: list[dict]) -> dict:
    entry = {"name": method, "scenarios": [], "cases": []}
    for case in cases:
        (check,) = case["comparisons"]
        control, observed = case["runs"]
        name, basis = case["id"], check["evidence_basis"]
        analytic = basis == ANALYTICAL
        package = (
            "NumPy analytical control" if analytic else "Standalone Methods control"
        )
        version_key = "numpy" if analytic else "methods_version"
        description = (
            "The original method executes through nirs4all.run and is compared with "
            "an independently calculated control for this specific configuration."
            if analytic
            else "The same Methods operator runs directly and through nirs4all.run. "
            "The comparison checks the SDK calibration and application path."
        )
        entry["scenarios"].append(
            {
                "id": name,
                "label": name,
                "comparisonProtocol": "python-sdk-prediction-v1",
                "evidenceBasis": basis,
                "basisNote": description,
                "libraries": [],
                "variants": [],
                "reference": {
                    "name": package,
                    "language": "Python",
                    "version": control["runtime"][version_key],
                    "status": "measured",
                    "score": {
                        "metric": "Held-out RMSE",
                        "value": control["metrics"]["heldout_rmse"],
                    },
                },
                "native": {
                    "name": "n4m (Python SDK)",
                    "language": "Python",
                    "version": observed["runtime"]["methods_version"],
                    "status": "measured",
                    "referenceCheck": check["status"],
                    "referenceDelta": {
                        "metric": "Maximum absolute error",
                        "value": check["value"],
                        "tolerance": check["tolerance"],
                    },
                    "score": {
                        "metric": "Held-out RMSE",
                        "value": observed["metrics"]["heldout_rmse"],
                    },
                },
            }
        )
        entry["cases"].append(
            {
                "id": name,
                "label": name,
                "kind": "prediction",
                "language": "Python",
                "native": f"{method}/{name}/python-binding.n4a",
                "reference": f"{method}/{name}/standalone/python-reference.n4a",
                "tolerance": check["tolerance"],
                "comparison": check,
            }
        )
    return entry


def execute_case(method, name, inputs, factory, params, basis, equation, native, sdk):
    runs = []
    for role, route in (("reference", basis), ("binding", "sdk")):
        recipe = {
            "language": "Python",
            "engine": "dag-ml" if route == "sdk" else "standalone",
            "compute_dtype": "float64",
            "pipeline": [
                {
                    "id": "folds",
                    "operator": "sklearn.model_selection.KFold",
                    "params": {"n_splits": 3, "shuffle": True, "random_state": 191},
                },
                {
                    "id": "learner",
                    "method": method,
                    "operator": f"numpy.{equation}"
                    if route == ANALYTICAL
                    else operator_name(factory),
                    "params": params,
                    "qualification_route": route,
                    "equation": equation,
                    "sdk_adapter": "AffineStackCompression"
                    if factory is AffineStackCompression
                    else None,
                },
            ],
        }
        result = run_recipe(name, inputs, recipe)
        runtime = {
            **native,
            "evidence_basis": basis,
            "entrypoint": recipe["pipeline"][-1]["operator"],
        }
        if route == "sdk":
            receipt = result.pop("engine_receipt")
            runtime.update(
                sdk,
                engine_receipt=receipt,
                execution_engine=receipt["engine"],
                elapsed_ms=result.pop("elapsed_ms"),
                timing_scope="One nirs4all.run call including CV, calibration refit and prediction",
                invariant="Holdout target perturbation preserved every prediction",
            )
        elif route == ANALYTICAL:
            runtime["numpy"] = np.__version__
        runs.append(
            {
                **result,
                "id": f"python-{role}",
                "role": role,
                "mode": "in-n4a" if route == "sdk" else "out-n4a",
                "recipe": recipe,
                "runtime": runtime,
            }
        )
    reference, binding = runs
    check = compare(binding, reference, 1e-12 if basis == STANDALONE else 2e-8, basis)
    return {"id": name, "inputs": inputs, "runs": runs, "comparisons": [check]}


def replay(archive: Path, core: Path, node: str) -> dict:
    evidence = read_archive(archive, core, node)
    run = evidence["run"]
    result = run_recipe(run["scenario"], evidence["dataset"], evidence["recipe"])
    if any(result[key] != evidence["result"][key] for key in ("metrics", "outputs")):
        raise ValueError(f"{archive}: replay differs from saved result")
    return {
        "method": run["method"],
        "scenario": run["scenario"],
        "role": run["role"],
        "archive_sha256": evidence["sha256"],
        "exact_replay": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--method", choices=CASES, action="append")
    parser.add_argument(
        "--multibranch",
        action="store_true",
        help="Run the three original multibranch profiles",
    )
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.replay:
        print(
            json.dumps(
                [replay(path, args.core_sdk, args.node) for path in args.replay],
                indent=2,
            )
        )
    elif args.multibranch:
        if args.method:
            parser.error("--multibranch selects its own method")
        collect_multibranch(args.out, args.core_sdk, args.node)
    else:
        collect_campaign(args.out, args.core_sdk, args.node, args.method)


if __name__ == "__main__":
    main()
