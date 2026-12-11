# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run matched OnPLS and SO-PLS observations inside the public Python SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import warnings
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nirs4all
import numpy as np
from n4m._ffi import library_path
from n4m.ensemble import MomentStack
from n4m.roles import SOPLS
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from pls4all import Config, Context, Solver, on_pls_fit, so_pls_fit

from benchmarks.cross_binding import diagnostic_live_cases
from benchmarks.cross_binding.pipeline_qualification import (
    CPP_MULTIBLOCK_OBSERVATIONS,
    CPP_MULTIBLOCK_OPERATOR,
    collect,
    read_archive,
    recipe_alternatives,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.qualify_model_observations import ONPLS
from benchmarks.cross_binding.qualify_model_observations import cases as model_cases
from benchmarks.cross_binding.run_aom_sdk_qualification import (
    pls1_prediction,
    ridge_prediction,
)
from benchmarks.cross_binding.run_transform_qualification import (
    compare,
    runtime_versions,
    sdk_run_runtime,
    spectra,
)
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.spectral_live_evidence import Case
from benchmarks.parity_timing.registry import _OnPlsPythonReference

SO_PLS = diagnostic_live_cases.SO_PLS
MOMENT_STACK = "models.ensembles.moment_stack"
CONTROLLER = "qualification_multiblock_observation"
OPERATIONS = {
    "block_reconstruction_0": ("fit", "block_reconstruction", "block 0 feature index"),
    "calibration_fitted": ("fit", "calibration_fitted_values", "target index"),
    "heldout_predict": ("evaluate", "heldout_response_values", "target index"),
    "base_oof": ("fit", "oof_base_predictions", "base model index"),
}
# Observations a C++ run reads from the fitted generic estimator's published result
# (role runner ``fit_result``), with the owner symbols it calls.
FIT_RESULT_OBSERVATIONS = {
    (SO_PLS, "calibration_fitted"): "n4m_estimator_create + n4m_estimator_fit + n4m_estimator_fit_result(predictions)",
}


@register_controller
class MultiblockObservation(OperatorController):
    """Fit the declared operator with calibration rows and read its named result."""

    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CONTROLLER

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        config = step_info.original_step[CONTROLLER]
        operation = config["operation"]
        source, name, unit = OPERATIONS[operation]
        fit = context.with_partition("train").selector
        query = context.with_partition("train" if source == "fit" else "test").selector
        fit_ids = dataset.metadata(fit, columns=["sample_id"])["sample_id"].to_list()
        if fit_ids != config["fit_sample_ids"]:
            raise ValueError("The SDK reordered or changed calibration identities")
        x = np.asarray(dataset.x(fit), dtype=np.float64)
        y = np.asarray(dataset.y(fit), dtype=np.float64).reshape(len(x), -1)
        evaluate = np.asarray(dataset.x(query), dtype=np.float64)
        ids = dataset.metadata(query, columns=["sample_id"])["sample_id"].to_list()
        calibration = {}
        if config["operator"].replace("/", ".") == diagnostic_live_cases.SO_PLS_R_PREDICT_OPERATOR:
            observed, predicted, fitted, reference_runtime = diagnostic_live_cases.sopls_r_predict(
                x, y, config["blocks"], evaluate, config["params"]["n_components_per_block"]
            )
            calibration = {
                "sample_ids": fit_ids,
                "predicted": predicted.tolist(),
                "fitted": fitted.tolist(),
            }
        else:
            observed, reference_runtime = observe(x, y, evaluate, config)
        record = spectra(
            ids,
            np.arange(observed.shape[1]),
            observed,
            "Declared columns of the observed result",
        )
        record.update(name=name, axis_unit=unit, input_partition=source)
        if calibration:
            record["stock_calibration"] = calibration
        type(self).captured = record, reference_runtime
        return context, None


def observe(
    x: np.ndarray, y: np.ndarray, query: np.ndarray, config: dict
) -> tuple[np.ndarray, dict]:
    operator, params = config["operator"].replace("/", "."), config["params"]
    if operator == "n4m.ensemble.MomentStack":
        fitted = MomentStack(**params).fit(x, y.ravel())
        values = (
            fitted.base_oof_predictions_
            if config["operation"] == "base_oof"
            else fitted.predict(query)
        )
        return np.asarray(values).reshape(len(query), -1), {}
    if operator == "numpy.fixed_moment_stack":
        return moment_stack_control(x, y, query, params, config["operation"]), {}
    observation = config.get("method"), config["operation"]
    if operator == CPP_MULTIBLOCK_OPERATOR and observation not in {
        (method, operation) for method, _, operation in CPP_MULTIBLOCK_OBSERVATIONS
    }:
        raise ValueError(f"The C++ runner does not support observation {observation!r}")

    widths = config["blocks"]
    if (
        len(widths) < 2
        or any(width < 1 for width in widths)
        or sum(widths) != x.shape[1]
    ):
        raise ValueError("Block widths must partition the calibration features")
    if operator == CPP_MULTIBLOCK_OPERATOR:
        if observation in FIT_RESULT_OBSERVATIONS:
            return _fit_result_observation(x, y, widths, params, config), {}
        probe = config["native_probe"]
        prediction = observation == (SO_PLS, "heldout_predict")
        values, _ = probe_transform(
            Path(probe["probe"]), Path(probe["library"]), probe["revision"], probe["version"],
            observation[0], params, x, query, y if prediction else None, None, False, threads=1,
            role="predict" if prediction else "on_pls_reconstruction", block_sizes=widths,
        )
        return values, {}
    blocks = np.split(x, np.cumsum(widths)[:-1], axis=1)
    if operator == "pls4all.on_pls_fit":
        with Context() as ctx, Config() as cfg:
            cfg.solver = Solver.NIPALS
            with on_pls_fit(ctx, cfg, blocks, **params) as result:
                return result.matrix("block_reconstruction_0"), {}
    if operator == "OnPLS.estimators.OnPLS":
        expected = [x.shape[1] // len(widths)] * (len(widths) - 1)
        if widths[:-1] != expected:
            raise ValueError(
                "The vendored adapter uses equal initial contiguous block widths"
            )
        model = _OnPlsPythonReference(len(widths), **params)
        model.fit(x, None)
        return model.predict(x), {
            "OnPLS": model.library_version,
            "reference_source_sha256": model.library_source_sha256,
            "reference_options": dict(model.options),
        }
    if operator == "pls4all.so_pls_fit":
        with (
            Context() as ctx,
            Config() as cfg,
            so_pls_fit(ctx, cfg, blocks, y, **params) as result,
        ):
            return result.matrix("predictions"), {}
    if operator == "multiblock.sopls":
        return diagnostic_live_cases.sopls_r_calibration(x, y, widths)
    if operator == "n4m.roles.SOPLS":
        model = SOPLS(**params).fit(x, y, blocks=widths)
        return np.asarray(model.predict(query)).reshape(len(query), -1), {}
    if operator == "numpy.sopls_holdout":
        return diagnostic_live_cases.sopls_holdout(x, y.ravel(), query, widths), {}
    raise ValueError(f"Unknown multiblock observation operator {operator!r}")


def _fit_result_observation(x, y, widths, params, config) -> np.ndarray:
    """Read the calibration predictions the C ABI estimator published when it fitted these rows."""
    from benchmarks.cross_binding.run_standalone_originals import run_role_request

    def matrix(values):
        return {"rows": values.shape[0], "cols": values.shape[1], "data": values.ravel().tolist()}

    request = {
        "id": f"{config['method']}/{config['operation']}", "op": "fit", "method_id": config["method"],
        "params": params, "inputs": {"X": matrix(x), "Y": matrix(y), "blocks": widths}, "roles": ["fit_result"],
    }
    entry = run_role_request(config["native_runner"], request)["fit_result"]["predictions"]
    if entry["kind"] != "double_matrix":
        raise ValueError("The fitted estimator published no prediction matrix")
    value = entry["value"]
    observed = np.asarray(value["data"], dtype=np.float64).reshape(value["rows"], value["cols"])
    if observed.shape != y.shape:
        raise ValueError("The published calibration predictions do not cover the calibration rows")
    return observed


def inputs_for(name: str, train: np.ndarray, y: np.ndarray, query: np.ndarray) -> dict:
    return {
        role: {
            "sample_ids": [f"{name}-{role}-{i + 1}" for i in range(len(x))],
            "x": np.asarray(x, dtype=np.float32).tolist(),
            "x_dtype": "float32",
            "y": None
            if target is None
            else np.asarray(target, dtype=np.float32).reshape(-1).tolist(),
        }
        for role, x, target in (
            ("fit", train, y),
            ("evaluate", query, None),
        )
    }


def sdk_observe(
    name: str, inputs: dict, recipe: dict, *, native_probe=None, native_runner=None,
) -> tuple[dict, dict, float, dict]:
    dataset = SpectroDataset(name)
    for part, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        dataset.add_samples(
            np.asarray(block["x"], dtype=np.float32), indexes={"partition": part}
        )
        # SDK setup uses a full target store. These placeholders remain
        # absent from the archived data and are never passed to a fitted model.
        target = block["y"]
        if target is None:
            target = np.linspace(0.125, 1.125, len(block["x"]))
        dataset.add_targets(np.asarray(target, dtype=np.float64))
        dataset.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])

    (step,) = recipe["pipeline"]
    # This qualification controller owns dispatch; pass its identifier as a
    # value the SDK serializer treats as data instead of a class to instantiate.
    step = {
        **step,
        "operator": step["operator"].replace(".", "/"),
        "fit_sample_ids": inputs["fit"]["sample_ids"],
    }
    if native_probe is not None:
        step["native_probe"] = native_probe
    if native_runner is not None:
        step["native_runner"] = native_runner
    MultiblockObservation.captured = None
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(work) / "pipeline.json"
        receipt = write_sdk_pipeline(path, [{CONTROLLER: step}])
        start = perf_counter()
        nirs4all.run(
            str(path),
            dataset,
            engine=recipe["engine"],
            workspace_path=work,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed = (perf_counter() - start) * 1000
    receipts = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    if (
        len(receipts) != 1
        or receipts[0]["engine"] != "legacy"
        or MultiblockObservation.captured is None
    ):
        raise ValueError("The explicit SDK recipe did not capture a multiblock result")
    output, reference_runtime = MultiblockObservation.captured
    if output["sample_ids"] != inputs[output["input_partition"]]["sample_ids"]:
        raise ValueError(
            "The SDK reordered or changed multiblock observation identities"
        )
    return output, {**receipts[0], "sdk_execution": receipt}, elapsed, reference_runtime


def observations():
    for case in model_cases():
        if case.method != ONPLS:
            continue
        train = case.inputs["X"]
        query = np.random.default_rng(case.seed + 1).normal(size=(7, train.shape[1]))
        name = f"calibration-block0-{case.seed}-v1"
        yield (
            ONPLS,
            name,
            inputs_for(name, train, None, query),
            case.inputs["block_sizes"].tolist(),
            case.parameters,
            "block_reconstruction_0",
            "OnPLS.estimators.OnPLS",
            "pls4all.on_pls_fit",
            2e-6,
        )
    for case in diagnostic_live_cases.cases(Case):
        if case.method != SO_PLS:
            continue
        params = dict(case.params)
        widths = params.pop("blocks")
        calibrated = case.evaluation is None
        name = f"{case.variant}-v1"
        query = (
            np.random.default_rng(case.seed + 1).normal(size=(7, case.x.shape[1]))
            if calibrated
            else case.evaluation
        )
        yield (
            SO_PLS,
            name,
            inputs_for(name, case.x, case.target, query),
            widths,
            params,
            "calibration_fitted" if calibrated else "heldout_predict",
            "multiblock.sopls" if calibrated else "numpy.sopls_holdout",
            "pls4all.so_pls_fit" if calibrated else "n4m.roles.SOPLS",
            case.atol,
        )


def moment_stack_control(x, y, query, params, operation):
    """Independently build rank-one base OOF columns and the affine Ridge meta-head."""
    folds = np.asarray(params["fold_ids"])
    oof = np.empty((len(x), 2))
    for fold in range(params["cv"]):
        training = folds != fold
        fit, target, valid = x[training], y[training], x[~training]
        oof[~training, 0] = ridge_prediction(
            fit, target, valid, params["ridge_alpha"]
        ).ravel()
        oof[~training, 1] = pls1_prediction(fit, target, valid).ravel()
    if operation == "base_oof":
        return oof
    base = np.column_stack(
        (
            ridge_prediction(x, y, query, params["ridge_alpha"]),
            pls1_prediction(x, y, query),
        )
    )
    return ridge_prediction(oof, y, base, params["meta_alpha"])


def moment_stack_cases(path: Path):
    fixture = json.loads(path.read_bytes())
    if fixture["profile"] != "moment_stack_fixed_roles_v1":
        raise ValueError("Expected the Moment Stack fixed-role fixture")
    x, y, query = (np.asarray(fixture[key]) for key in ("x_train", "y_train", "x_test"))
    params = {
        "base_models": ["ridge", "pls"],
        "cv": 4,
        "fold_ids": fixture["fold_ids"],
        "inner_cv": 3,
        "ridge_alpha": 0.25,
        "meta_alpha": 0.01,
        "n_components": 1,
        "scale_x": False,
    }
    for operation in ("base_oof", "heldout_predict"):
        label = (
            "fixed-moment-stack-oof-v1"
            if operation == "base_oof"
            else "fixed-moment-stack-heldout-v1"
        )
        yield (
            MOMENT_STACK,
            label,
            inputs_for(label, x, y, query),
            None,
            params,
            operation,
            "numpy.fixed_moment_stack",
            "n4m.ensemble.MomentStack",
            2e-8,
        )


def collect_observations(
    out: Path, core: Path, node: str, fixture: Path | None
) -> None:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    native["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    grouped = defaultdict(list)
    profiles = list(observations())
    fixture_digest = None
    if fixture is not None:
        profiles.extend(moment_stack_cases(fixture))
        fixture_digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    for (
        method,
        name,
        inputs,
        widths,
        parameters,
        operation,
        ref,
        binding,
        tolerance,
    ) in profiles:
        template = {
            "language": "Python",
            "engine": "legacy",
            "pipeline": [{"id": "observer"}],
        }
        alternatives = [("reference", ref), ("binding", binding)]
        if method == SO_PLS and operation == "heldout_predict":
            alternatives.append(("third_party", diagnostic_live_cases.SO_PLS_R_PREDICT_OPERATOR))
        runs = recipe_alternatives(
            template,
            "observer",
            [
                {
                    "id": f"python-{role.replace('_', '-')}",
                    "role": role,
                    "implementation": {
                        "operator": operator,
                        "operation": operation,
                        "blocks": widths,
                        "params": parameters,
                    },
                }
                for role, operator in alternatives
            ],
        )
        for run in runs:
            if method == MOMENT_STACK:
                run["recipe"]["data_fixture_sha256"] = fixture_digest
            result, receipt, elapsed, reference = sdk_observe(
                name, inputs, run["recipe"]
            )
            versions = native if run["role"] == "binding" else reference
            run.update(
                mode="in-n4a",
                outputs=[result],
                runtime={
                    **sdk_run_runtime({**sdk, **versions}, receipt, elapsed),
                    "qualification_controller": CONTROLLER,
                },
            )
        reference, result = (run["outputs"][0] for run in runs[:2])
        comparison = compare(
            result, reference, operation, tolerance, record_failure=True
        )
        comparison["basis_note"] = {
            "block_reconstruction_0": "Compare the first block's centered reconstruction from joint components on calibration rows.",
            "calibration_fitted": "Compare calibration response values with the full component slice of R multiblock::sopls fit$fitted.",
            "heldout_predict": "Compare held-out predictions with NumPy sequential projections fit on calibration rows only.",
            "base_oof": "Compare the complete Ridge and rank-one PLS out-of-fold columns using the archived calibration fold IDs.",
        }[operation]
        if method == MOMENT_STACK and operation == "heldout_predict":
            comparison["basis_note"] = (
                "Compare held-out predictions after fitting the Ridge meta-head on the fixed OOF base columns."
            )
        comparisons = [{"left": "python-binding", "right": "python-reference", **comparison}]
        if len(runs) == 3:
            stock = runs[2]["outputs"][0]
            calibration = stock["stock_calibration"]
            comparisons.append({
                "left": runs[2]["id"],
                "right": "python-binding",
                **compare(stock, result, diagnostic_live_cases.SO_PLS_R_PREDICT, tolerance, record_failure=True),
                "stock_calibration_delta": float(np.max(np.abs(
                    np.asarray(calibration["predicted"]) - calibration["fitted"]
                ))),
            })
        grouped[method].append({"id": name, "inputs": inputs, "runs": runs, "comparisons": comparisons})
        print(f"{method}/{name}: {comparison['status']}")
    for method, cases in grouped.items():
        collect(
            {"method_id": method, "cases": cases}, "observer", out / method, core, node
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    parser.add_argument("--moment-fixture", type=Path)
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            contents = read_archive(archive, args.core_sdk, args.node)
            run = contents["run"]
            output, _, _, _ = sdk_observe(
                run["scenario"], contents["dataset"], contents["recipe"]
            )
            (saved,) = contents["result"]["outputs"]
            if output.get("stock_calibration") != saved.get("stock_calibration"):
                raise ValueError(f"{archive}: the stock SO-PLS calibration outputs changed")
            report.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": contents["sha256"],
                    **compare(output, saved, "Python SDK multiblock replay", 0),
                }
            )
        print(json.dumps(report, indent=2))
    else:
        collect_observations(args.out, args.core_sdk, args.node, args.moment_fixture)


if __name__ == "__main__":
    main()
