"""Python host for the Methods catalog runner protocol v1."""

from __future__ import annotations

import ctypes
import json
import math
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache, partial
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from uuid import uuid4

import n4m
import nirs4all
import numpy as np
from n4m import roles

from .hosts import normalize_direct, project


def _number(value: float) -> float | str:
    if math.isnan(value):
        return "NaN"
    return value if math.isfinite(value) else "Infinity" if value > 0 else "-Infinity"


def _entry(name: str, value: Any) -> dict[str, Any]:
    if isinstance(value, float):
        return {"name": name, "kind": "scalar", "value": _number(value)}
    if not isinstance(value, np.ndarray):
        return {"name": name, "kind": "string_vector", "values": list(value)}
    if value.ndim == 2:
        rows, cols = value.shape
        return {
            "name": name,
            "kind": "double_matrix",
            "rows": rows,
            "cols": cols,
            "values": [[_number(x) for x in row] for row in value.tolist()],
        }
    kind = {np.dtype("int32"): "int_vector", np.dtype("int64"): "int64_vector"}[
        value.dtype
    ]
    return {
        "name": name,
        "kind": kind,
        "values": [x if abs(x) < 2**53 else str(x) for x in value.tolist()],
    }


@cache
def _defaults() -> dict[str, dict[str, Any]]:
    """Use loaded catalog defaults even when a generated constructor has drifted."""
    return {
        entry["method_id"]: {
            p["name"]: p["default"] for p in entry["params"] if p["default"] is not None
        }
        for entry in roles.manifest()["methods"]
    }


def _stack(stack: dict[str, Any], fit: dict[str, Any]) -> dict[str, Any]:
    """Build the fixture's held-out features independently of the SDK graph."""
    x, y, folds = (np.asarray(fit[key]) for key in ("x", "y", "fold_ids"))
    ids = np.asarray(fit["train_ids"])
    inner = []
    held = np.empty((len(x), len(stack["bases"])))
    full = np.empty((len(fit["probe"]), len(stack["bases"])))
    for fold in range(stack["inner_folds"]):
        valid = np.arange(len(ids)) % stack["inner_folds"] == fold
        inner.append({"train": ids[~valid].tolist(), "validation": ids[valid].tolist()})
        for i, base in enumerate(stack["bases"]):
            model = roles.method_class(base["method_id"])(**base["params"])
            model.fit(x[~valid], y[~valid], fold_ids=folds[~valid])
            held[valid, i] = model.predict(x[valid]).reshape(-1)
    for i, base in enumerate(stack["bases"]):
        model = roles.method_class(base["method_id"])(**base["params"])
        model.fit(x, y, fold_ids=folds)
        full[:, i] = model.predict(fit["probe"]).reshape(-1)
    meta = roles.method_class("models.regularized.ridge")(
        alpha=stack["ridge_lambda"], scale_x=True
    )
    meta.fit(held, y)
    output = {
        "inner": inner,
        "sample_ids": fit["sample_ids"],
        "base_oof": held.tolist(),
        "base_predictions": full.tolist(),
        "values": meta.predict(full).reshape(-1, 1).tolist(),
    }
    if fit["train_ids"] == fit["sample_ids"]:
        output["meta_training_predictions"] = meta.predict(held).reshape(-1, 1).tolist()
    return output


def _matrix(values: Any) -> dict[str, Any]:
    array = np.asarray(values)
    return {
        "rows": array.shape[0],
        "cols": array.shape[1],
        "data": array.ravel().tolist(),
    }


def _numerical(op: dict[str, Any], fit: dict[str, Any]) -> dict[str, Any]:
    """Translate direct numerical binding results to the shared fixture layout."""
    from n4m import component_analysis, explain
    from n4m.metrics.preflight import nearest_neighbors

    x, y = fit["x"], fit["y"]
    if "group_columns" in op:
        fit_result = component_analysis.mixed_effects(
            x,
            y,
            np.asarray(fit["groups"], dtype=np.int64).reshape(len(x), -1),
            reml=op["reml"],
        )
        diagnostics = fit_result["diagnostics"]
        diagnostics["fit_state"] = [
            "fitted",
            "fitted_boundary",
            "rank_deficient",
            "unidentifiable",
            "nonconverged",
            "numerical_refusal",
        ].index(diagnostics["fit_state"])
        return {
            key: fit_result[key]
            for key in ("beta", "standard_errors", "variances", "diagnostics")
        } | {"covariance": _matrix(fit_result["covariance"])}
    if "validation_scores" in op:
        options = {
            k: op[k]
            for k in (
                "max_depth",
                "min_samples_leaf",
                "max_features",
                "seed",
                "max_order",
                "max_marginal_evaluations",
            )
        }
        result = component_analysis.fanova(
            x,
            y,
            op["feature_types"],
            op["bounds"],
            n_trees=op["num_trees"],
            X_valid=BACKGROUND,
            y_valid=TARGET,
            **options,
        )
        diagnostics = result["diagnostics"]
        diagnostics["mean_tree_variance"] = diagnostics.pop("total_variance_mean")
        diagnostics["remainder_fraction"] = diagnostics.pop("remaining_fraction")
        diagnostics.pop("validation_r2")
        width = len(x[0])
        pairs = [[None, None]] * (width * width)
        for pair in result["interactions"]:
            i, j = pair["indices"]
            pairs[i * width + j] = pairs[j * width + i] = [
                pair["fraction"],
                pair["tree_sd"],
            ]
        return {
            "main_effects": [
                [v["fraction"], v["tree_sd"]] for v in result["feature_importance"]
            ],
            "pair_effects": pairs,
            "diagnostics": diagnostics,
        }
    if "kernel" in op:
        neighbors = nearest_neighbors(x, BACKGROUND, op["kernel"]["k"])
        return {
            "indices": neighbors.indices.ravel().tolist(),
            "distances": _matrix(neighbors.distances),
            "reference_ids": ["b0", "b1", "b2", "b3"],
        }
    if "ensemble" in op:
        spec = dict(op["ensemble"])
        spec["decision_type"] = int(spec.pop("strictly_less"))
        explanation = explain.tree_shap(x, explain.TreeEnsemble(**spec))
    elif "model" in op:
        model = op["model"]
        explanation = explain.linear_shap(
            x,
            model["coefficients"],
            intercept=model["intercept"],
            reference=model["reference"],
            feature_group=op["groups"]["codes"],
            n_groups=op["groups"]["count"],
        )
    else:
        ridge = roles.method_class("models.regularized.ridge")().fit(BACKGROUND, TARGET)
        options = {
            k: op[k]
            for k in (
                "baseline",
                "n_permutations",
                "n_coalitions",
                "max_batch_rows",
                "seed",
            )
        }
        explanation = explain.explain(
            ridge.predict,
            x,
            background=BACKGROUND,
            method=op["method"] + "_shap",
            **options,
        )
    output = {
        "attributions": explanation.attributions.ravel().tolist(),
        "n_groups": explanation.attributions.shape[1],
        "expected": _matrix(explanation.expected),
        "predictions": _matrix(explanation.predictions),
    }
    if explanation.std_error is not None:
        output["std_error"] = explanation.std_error.ravel().tolist()
    return output


BACKGROUND = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
TARGET = [0.0, 1.0, 2.0, 6.0]


def direct(case: dict[str, Any], fit: dict[str, Any]) -> Any:
    """Apply the direct Python binding to the independent arguments supplied by the campaign."""
    ids, samples = fit["train_ids"], fit["sample_ids"]
    x, probe = fit["x"], fit["probe"]
    if "stack" in case:
        return _stack(case["stack"], fit)
    if "numerical" in case:
        return {"sample_ids": ids, "outputs": _numerical(case["numerical"], fit)}
    operands = {
        k: v
        for k, v in fit.items()
        if k not in {"train_ids", "sample_ids", "x", "probe", "y", "first_uses_y"}
    }
    if "target_domain" in operands:
        operands["X_target"] = operands.pop("target_domain")
    steps = case["pipeline"]["steps"]
    for index, step in enumerate(steps):
        role = step["role"]
        params = {**_defaults()[step["method_id"]], **step["params"]}
        if role == "augmenter" and fit["first_uses_y"]:
            params["return_lineage"] = True
        op = roles.method_class(step["method_id"])(**params)
        y = (
            np.asarray(fit["y"]).reshape(len(x), -1)
            if index or fit["first_uses_y"] or role == "classifier"
            else None
        )
        if role == "procedure":
            return {
                "sample_ids": ids,
                "outputs": [_entry(k, v) for k, v in op.run(x, y, **operands).items()],
            }
        if role == "splitter":
            return [
                {
                    "train_sample_ids": [ids[i] for i in train],
                    "validation_sample_ids": [ids[i] for i in test],
                }
                for train, test in op.split(x, y, **operands)
            ]
        if role == "augmenter":
            result = op.run(x, y, **operands)
            block = {"values": result["X"].tolist()}
            if y is not None:
                block.update(
                    targets=result["Y"].tolist(),
                    partner_indices=result["partner_indices"].tolist(),
                    primary_weights=result["primary_weights"].ravel().tolist(),
                )
            return block
        op.fit(x, y, **operands)
        operands = {}
        if role == "sample_filter":
            return {"keep": op.get_mask(x, y).tolist(), "sample_ids": ids}
        if role in ("selector", "transformer"):
            x, probe = op.transform(x), op.transform(probe)
            if index + 1 == len(steps):
                block = {
                    "sample_ids": ids,
                    "values": x.tolist(),
                    "validation": {"sample_ids": samples, "values": probe.tolist()},
                }
                if role == "selector":
                    block["feature_ids"] = [
                        f"f{i}" for i in op.get_support(indices=True)
                    ]
                return block
        else:
            prediction = {
                "sample_ids": samples,
                "values": op.predict(probe).reshape(len(samples), -1).tolist(),
            }
            if role == "classifier" and "prediction_names" in case:
                prediction.update(
                    classes=op.classes_.tolist(),
                    probabilities=op.predict_proba(probe).tolist(),
                )
            return prediction
    raise ValueError("empty fixture")


def _command(name, record, **flags):
    flags["methods_library"] = os.environ["N4M_LIBRARY_PATH"]
    if name in ("run", "predict"):
        flags["run_id"] = f"{name}:{uuid4().hex}"
    return nirs4all.command(name, flags, record)


def _fit(case):
    # The array constructor accepts wavelengths or feature names. The catalogue
    # supplies both, plus explicit fold IDs. Pass the original dataset record.
    return json.loads(nirs4all.native_json(_command("run", case)))


def _replay(record, x, sample_ids):
    return _command("predict", {"model": record, "x": x, "sample_ids": sample_ids})


def apply_role(record, x, probabilities=False):
    request = {"fitted": record["blocks"][-1]["fitted"], "x": x}
    if probabilities:
        request["probabilities"] = True
    return _command("role-apply", request)


def sdk(case, replay, runner):
    cold = probabilities = None
    if "numerical" in case:
        operation = dict(case["numerical"])
        if "background" in operation:
            ridge = {
                "method_id": "models.regularized.ridge",
                "role": "regressor",
                "params": {},
            }
            data = nirs4all.dataset(
                BACKGROUND, TARGET, sample_ids=[f"b{i}" for i in range(len(TARGET))]
            )
            (run,) = nirs4all.run(
                {"steps": [ridge], "candidates": [{}]},
                data,
                prediction_names=["y"],
                save_artifacts=False,
                save_charts=False,
                verbose=0,
            )
            operation["fitted"] = run.to_dict()["blocks"][-1]["fitted"]
        record = _command(
            "numerical-procedure-run",
            {
                "source": case["source"],
                "operation": operation,
                "sample_ids": case["sample_ids"],
            },
        )
    elif "operation" in case:
        source = dict(case["source"])
        with NamedTemporaryFile() as matrix:
            np.asarray(source.pop("x"), dtype="<f8").tofile(matrix)
            record = _command(
                "procedure-charts-run",
                dict(
                    source,
                    operation=case["operation"],
                    package_id="package:python:catalog",
                ),
                matrix=matrix.name,
                methods_library_sha256=os.environ["N4M_EXPECTED_LIBRARY_SHA256"],
            )
    else:
        record = _fit(case)
        if replay or "stack" in case:
            data = case["dataset"]["dataset"]
            x = data["sources"][0]["array"]["values"]
            if "blocks" in record:
                cold = apply_role(record, x)
                if "probabilities" in record["blocks"][0]:
                    probabilities = apply_role(record, x, True)
            else:
                cold = _replay(record, x, data["sample_ids"])
    return project(case, record, cold, probabilities, runner)


def cell(operation: Any) -> dict[str, Any]:
    start = time.perf_counter_ns()
    try:
        result = {"status": "pass", "output": operation()}
    except Exception as error:  # noqa: BLE001 - record each SDK refusal and keep testing
        result = {"status": "fail", "reason": f"{type(error).__name__}: {error}"}
    return dict(result, elapsed_ns=time.perf_counter_ns() - start)


def invoke(message: dict[str, Any], runner: Path) -> dict[str, Any]:
    if message["schema_version"] != 1:
        raise ValueError("unsupported catalog fixture version")
    case = message["request"]

    def binding():
        fits = message["direct"]
        result = [direct(case, fit) for fit in fits]
        if "pipeline" in case and case["pipeline"]["steps"][-1]["role"] == "augmenter":
            return normalize_direct(case, fits, result, runner)
        return result

    return {
        "schema_version": 1,
        "fixture": message["fixture"],
        "cli": cell(binding),
        "n4a": cell(lambda: sdk(case, message.get("replay", False), runner)),
    }


def manifest() -> dict[str, Any]:
    if not Path(n4m.lib._name).samefile(os.environ["NIRS4ALL_METHODS_LIB"]):
        raise AssertionError(
            "direct and SDK bindings must use the same Methods library"
        )
    revision = ctypes.c_char_p(n4m.lib.n4m_get_git_revision()).value
    assert revision is not None
    return dict(
        roles.manifest(),
        build={
            "version": n4m.version(),
            "revision": revision.decode(),
            "info": n4m.build_info(),
            "linkage": "dynamic",
        },
    )


@contextmanager
def python_runner(runner: Path) -> Iterator[Any]:
    """Keep the public Python API and its direct binding in the same interpreter."""
    yield partial(invoke, runner=runner)
