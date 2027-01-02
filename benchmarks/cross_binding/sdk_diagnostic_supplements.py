# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""SDK profiles for diagnostics outside the generic live diagnostic campaign."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from struct import pack

import numpy as np

from benchmarks.cross_binding.diagnostics_live_evidence import PINS
from benchmarks.cross_binding.hdbscan_reference_evidence import (
    FIXTURE,
    FLOAT_FIELDS,
    TREE_FIELDS,
    decode,
    reference_pins,
)
from benchmarks.cross_binding.hdbscan_reference_evidence import (
    compare as compare_hdbscan,
)
from benchmarks.cross_binding.qualify_predict import REPO

HDBSCAN = "diagnostics.hdbscan"
COX = "models.heads.pls_cox"
SHAP = "diagnostics.explain.model_agnostic"
EXACT_SHAP_REFERENCE = "SHAP ExactExplainer on the empirical background"
ANALYTIC_SHAP_REFERENCE = "Analytic Shapley values for the three-feature empirical-background interaction"
PERMUTATION_SHAP_REFERENCE = "SHAP PermutationExplainer on the same additive Ridge predictor"
NORMALIZE = "model_selection.normalize_loss"
QUANTILES = "utilities.finite_column_quantiles"
SIGNAL = "utilities.signal_type_detector"
SWEEP = "utilities.sweep"
CUDA_SWEEP_PINS = {"numpy": "2.4.6", "scikit-learn": "1.9.1"}
SWEEP_COUNTERS = {
    "n_ridge_dual_materialized_cv_fits",
    "n_pls_moment_host_cv_fits",
    "n_pls_moment_cuda_device_cv_fits",
    "n_pls_moment_cuda_many_batched_batches",
    "n_pls_moment_cuda_many_batched_jobs",
}
AOM_SCORES = "aom_pop.aom_chain_scores"
AOM_RIDGE_GRID = "aom_pop.linear_ridge_grid"
AOM_FITTED_FIELDS = ("input_coefficients", "predictions", "oof_predictions")
INTEGER_FIELDS = {
    "candidate_indices",
    "fitted_elements",
    "score_only",
    "finite_counts",
    "labels",
    "signal_type",
    "status",
    *SWEEP_COUNTERS,
    *TREE_FIELDS,
}


@dataclass(frozen=True)
class Profile:
    method: str
    label: str
    inputs: dict
    parameters: dict
    implementation: str
    reference_versions: dict
    tolerance: dict


def profile(
    method,
    label,
    inputs,
    parameters,
    implementation,
    *,
    atol=0.0,
    rtol=0.0,
    fields=None,
    packages=("numpy",),
):
    tolerance = {"rtol": rtol, "atol": atol}
    if fields:
        tolerance["field_overrides"] = {
            name: {"rtol": 0.0, "atol": value} for name, value in fields.items()
        }
    return Profile(
        method,
        label,
        inputs,
        parameters,
        implementation,
        reference_pins()
        if method == HDBSCAN
        else {
            name: ("0.51.0" if method == SHAP and name == "shap"
                   else (CUDA_SWEEP_PINS if method == SWEEP else PINS)[name])
            for name in packages
        },
        tolerance,
    )


def aom_score_cases():
    for label, (rows, columns) in (
        ("tall-exact-ridge", (15, 5)),
        ("wide-exact-ridge", (12, 18)),
    ):
        rng = np.random.default_rng(625 + columns)
        x = rng.integers(-15, 16, size=(rows, columns)).astype(np.float64) / 8.0
        y = 0.75 * x[:, 1] + 0.375 * x[:, 2] + rng.integers(-4, 5, size=rows) / 16.0
        yield profile(
            AOM_SCORES,
            label,
            {"X": x, "Y": y, "fold_ids": np.arange(rows, dtype=np.int64) % 3},
            {
                "chain_offsets": [0, 1, 2],
                "op_kinds": [0, 15],
                "param_offsets": [0, 0, 1],
                "chain_params": [1.0],
                "ridge_lambdas": [0.125, 1.0],
                "scale_x": False,
                "scale_y": False,
                "cv": 3,
            },
            "NumPy fold-local centered Ridge and explicit finite difference",
            atol=1e-10,
        )


def cases():
    yield from aom_score_cases()
    rng = np.random.default_rng(814)
    for label, x in (
        ("tall-normal", rng.normal(size=(17, 7))),
        ("wide-shifted", rng.uniform(100, 250, size=(8, 24))),
        ("constant-floor", np.full((5, 11), 0.625)),
    ):
        yield profile(AOM_RIDGE_GRID, label, {"X": x}, {}, "NumPy population variance and logspace", rtol=1e-13)
    fixture = json.loads(
        (REPO / "parity/fixtures/diagnostic_statistics_v1.json").read_bytes()
    )["normalize_loss"]
    for label, losses, baselines, invalid in (
        ("exact-ratios", fixture["losses"], fixture["baselines"], False),
        ("zero-baseline", [1.0], [0.0], True),
        ("overflowing-quotient", [1e308], [1e-308], True),
        ("negative-loss", [-1.0], [1.0], True),
    ):
        yield profile(
            NORMALIZE,
            label,
            {
                "X": np.asarray(losses, dtype=float),
                "baselines": np.asarray(baselines, dtype=float),
            },
            {"invalid": invalid},
            "Independent positive baseline division and domain checks",
        )
    probabilities = [0.1, 0.5, 0.9, 0.0, 1.0, 0.5]
    huge = np.finfo(float).max
    for label, x, probability in (
        (
            "finite-and-missing",
            [
                [3, 7, np.nan, np.inf],
                [1, np.inf, np.nan, 2],
                [4, -np.inf, np.inf, np.nan],
                [2, np.nan, -np.inf, 6],
            ],
            probabilities,
        ),
        ("singleton", [[9, np.nan]], probabilities),
        ("extreme-endpoints", [[-huge], [huge]], [1.0, 0.0]),
    ):
        yield profile(
            QUANTILES,
            label,
            {"X": np.asarray(x, dtype=float)},
            {"probabilities": probability},
            "NumPy finite-only Type-7 quantiles and exact endpoints",
            atol=1e-12,
        )
    for label, x, threshold, kind, confidence in (
        ("fraction-suppressed", [[0.2, 0.4, 0.5], [0.2, 0.4, np.nan]], 0.6, 0, 1 / 2.5),
        ("fraction", [[0.2, 0.4, 0.5], [0.2, 0.4, np.nan]], 0.3, 2, 1 / 2.5),
        ("percent", [[20, 40, 50], [20, 40, 50]], 0.6, 3, 1 / 1.6),
        ("absorbance", [[-0.1, 0.6, 1.5], [0.0, np.nan, 1.4]], 0.95, 1, 1.0),
        ("centered", [[-2, 1, 1], [-3, 0, 3]], 0.95, 9, 0.9),
        ("all-missing", [[np.nan, np.nan]], 0.7, 0, 0.0),
        ("water-band-peak", [], 0.3, 2, 0.98 / 2.52),
        ("water-band-dip", [], 0.3, 2, 1.04 / 1.66),
    ):
        extra = {}
        if label.startswith("water-band-"):
            axis = 1400 + 5.0 * np.arange(21)
            x = np.full((2, len(axis)), 0.4)
            x[:, 10] = 0.5 if label == "water-band-peak" else 0.2
            extra["axis"] = axis
        yield profile(
            SIGNAL,
            label,
            {"X": np.asarray(x, dtype=float), **extra},
            {
                "confidence_threshold": threshold,
                "expected_type": kind,
                "expected_confidence": confidence,
            },
            "Closed-form score, confidence and threshold equations",
            atol=1e-12,
        )
    for mode in ("exact_shap", "kernel_shap"):
        yield profile(
            SHAP,
            f"three-feature-{mode}",
            {
                "X": np.array([[1.5, -2.0, 0.5], [0.25, 3.0, -1.0]]),
                "background": np.array([[0.5, 1.0, 0.0], [-1.0, 0.5, 2.0]]),
            },
            {"method": mode, "model": "three-feature"},
            EXACT_SHAP_REFERENCE if mode == "exact_shap" else "Native Kernel SHAP witness",
            atol=1e-12,
            rtol=1e-10,
            packages=("shap", "numpy"),
        )
    rng = np.random.default_rng(4)
    background, queries = rng.normal(size=(5, 5)), rng.normal(size=(3, 5))
    for mode in ("exact_shap", "kernel_shap"):
        yield profile(
            SHAP,
            f"nonlinear-{mode}",
            {"X": queries, "background": background},
            {"method": mode, "model": "nonlinear"},
            EXACT_SHAP_REFERENCE if mode == "exact_shap" else "Native Kernel SHAP witness",
            atol=1e-12,
            rtol=1e-10,
            packages=("shap", "numpy"),
        )
    yield profile(
        SHAP,
        "nonlinear-sampled-permutation",
        {"X": queries, "background": background},
        {
            "method": "permutation_shap",
            "model": "nonlinear",
            "n_permutations": 200,
            "seed": 1,
        },
        "Native permutation SHAP witness",
        atol=1e-10,
        packages=("shap", "numpy"),
    )
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 7))
    yield profile(
        SHAP,
        "additive-permutation",
        {
            "X": x[30:34],
            "background": x[:20],
            "train_x": x,
            "train_y": x @ rng.normal(size=7),
        },
        {
            "method": "permutation_shap",
            "model": "ridge",
            "n_permutations": 20,
            "seed": 0,
        },
        PERMUTATION_SHAP_REFERENCE,
        atol=1e-9,
        packages=("shap", "scikit-learn", "numpy"),
    )
    for case in json.loads(FIXTURE.read_bytes())["cases"]:
        x = decode(case["input_hex"]).reshape(case["rows"], case["cols"])
        yield profile(
            HDBSCAN,
            case["name"],
            {"X": x},
            case["params"],
            "scikit-learn stable minimum spanning tree and hdbscan condensed tree",
        )


@lru_cache(maxsize=1)
def profiles() -> dict[tuple[str, str], Profile]:
    return {(case.method, case.label): case for case in cases()}


@lru_cache(maxsize=1)
def cuda_sweep_profiles() -> dict[tuple[str, str], Profile]:
    records = {}
    for head, rows, columns, folds, configurations in (
        ("ridge", 384, 512, 3, ("cuda-prepared", "cuda-disabled")),
        ("pls", 48, 1024, 4, ("cuda-device", "cuda-host", "cuda-batched")),
    ):
        rng = np.random.default_rng(864)
        x = rng.normal(size=(rows, columns))
        y = (x[:, 3] - x[:, 15] * 0.6 + rng.normal(0, 0.1, size=rows))[:, None]
        inputs = {"X": x, "Y": y, "fold_ids": np.arange(rows, dtype=np.int32) % folds}
        for configuration in configurations:
            label = f"{head}-{configuration}-{rows}x{columns}-v1"
            records[SWEEP, label] = profile(
                SWEEP,
                label,
                inputs,
                {"head": head, "configuration": configuration, "folds": folds},
                "NumPy fold-local dual Ridge and expected execution counters"
                if head == "ridge"
                else "scikit-learn fold-local PLSRegression and expected execution counters",
                atol=1e-8,
                packages=("numpy",) if head == "ridge" else ("numpy", "scikit-learn"),
            )
    return records


def sweep_outputs(profile: Profile, data: dict, reference: bool) -> dict:
    from n4m.model_selection.sweep import sweep_run
    from sklearn.cross_decomposition import PLSRegression

    x, y, folds = (data[key] for key in ("X", "Y", "fold_ids"))
    params = profile.parameters
    cv, configuration = params["folds"], params["configuration"]
    ridge = params["head"] == "ridge"
    candidates = (0.25, 4.0, 36.0) if ridge else (1, 2, 3)
    counters = dict.fromkeys(SWEEP_COUNTERS, 0)
    if ridge:
        counters["n_ridge_dual_materialized_cv_fits"] = cv * len(candidates)
    elif configuration == "cuda-host":
        counters["n_pls_moment_host_cv_fits"] = cv
    else:
        counters["n_pls_moment_cuda_device_cv_fits"] = cv
        if configuration == "cuda-batched":
            counters["n_pls_moment_cuda_many_batched_batches"] = 1
            counters["n_pls_moment_cuda_many_batched_jobs"] = cv

    if reference:
        scores = []
        for candidate in candidates:
            residuals = np.empty_like(y)
            for fold in range(cv):
                train = folds != fold
                x_fit, y_fit = x[train], y[train]
                if ridge:
                    x_mean, y_mean = x_fit.mean(axis=0), y_fit.mean(axis=0)
                    xc = x_fit - x_mean
                    regularized = xc @ xc.T + candidate * np.eye(len(x_fit))
                    fit = np.linalg.solve(regularized, y_fit - y_mean)
                    prediction = ((x[~train] - x_mean) @ xc.T) @ fit + y_mean
                else:
                    estimator = PLSRegression(n_components=candidate, scale=False)
                    prediction = estimator.fit(x_fit, y_fit).predict(x[~train])
                residuals[~train] = y[~train] - prediction.reshape(-1, 1)
            scores.append(np.sqrt(np.mean(np.square(residuals))))
        return {"candidate_rmse": scores, **counters}

    options = {
        "cv": cv,
        "fold_ids": folds,
        "heads": (params["head"],),
        "scale_x": False,
        "scale_y": False,
        "score_only": True,
    }
    if ridge:
        options["ridge_lambdas"] = candidates
    else:
        options.update(
            pls_components=candidates,
            cuda_pls_min_device_features=1025 if configuration == "cuda-host" else 1024,
            cuda_pls_many_batched=configuration == "cuda-batched",
        )
    key = "N4M_CUDA_RIDGE_DISABLE"
    old_disable = os.environ.get(key)
    if ridge:
        os.environ[key] = "1" if configuration == "cuda-disabled" else "0"
    try:
        result = sweep_run(x, y, **options)
    finally:
        if ridge:
            if old_disable is None:
                os.environ.pop(key)
            else:
                os.environ[key] = old_disable
    return {
        "candidate_rmse": result["candidate_scores"][:, 3],
        **{name: result[name] for name in counters},
    }


@lru_cache(maxsize=1)
def cox_profiles() -> dict:
    from benchmarks.cross_binding.qualify_registry_predictions import (
        EXTENDED_R_PINS,
        R_PINS,
        transfer_and_specialized_cases,
    )
    from benchmarks.parity_timing.registry import R_PACKAGE_VERSIONS

    required = {
        "pls": R_PINS["pls"],
        **{key: EXTENDED_R_PINS[key] for key in ("base", "survival", "quadprog")},
    }
    installed = {key: R_PACKAGE_VERSIONS.get(key) for key in required}
    if installed != required:
        raise ValueError(f"PLS-Cox R reference versions differ: {installed}")
    return {
        (case.method, case.scenario.rsplit("/", 1)[-1]): (
            Profile(
                case.method,
                case.scenario.rsplit("/", 1)[-1],
                {"X": case.train, "Y": case.target, "evaluate_X": case.evaluate},
                case.params,
                case.reference_name,
                {
                    "R": installed["base"],
                    **{key: installed[key] for key in ("pls", "survival", "quadprog")},
                },
                {"risk_relative_rms": case.tolerance},
            ),
            case.reference,
        )
        for case in transfer_and_specialized_cases()
        if case.method == COX
    }


def cox_outputs(profile: Profile, data: dict, reference: bool) -> dict:
    from n4m.roles import PLSCox

    if reference:
        _, oracle = cox_profiles()[profile.method, profile.label]
        risk = oracle()
    else:
        fitted = PLSCox(**profile.parameters).fit(data["X"], data["Y"])
        risk = fitted.predict(data["evaluate_X"])
    return {"linear_risk": np.asarray(risk).reshape(len(data["evaluate_X"]))}


def shap_outputs(profile: Profile, data: dict, reference: bool, *, exact_reference: bool = True) -> dict:
    from n4m.explain import explain

    kind = profile.parameters["model"]
    x, background = data["X"], data["background"]

    def simple(rows):
        return rows[:, 0] * rows[:, 1] + 2.0 * rows[:, 2]

    def nonlinear(rows):
        return (
            rows[:, 0] * rows[:, 1] + np.sin(rows[:, 2]) * rows[:, 3] + rows[:, 4] ** 2
        )

    if kind == "ridge":
        from sklearn.linear_model import Ridge

        predictor = Ridge(alpha=1.0).fit(data["train_x"], data["train_y"]).predict
    else:
        predictor = simple if kind == "three-feature" else nonlinear
    sampled = kind == "nonlinear" and profile.parameters["method"] == "permutation_shap"
    if not reference:
        opts = {
            key: value for key, value in profile.parameters.items() if key != "model"
        }
        actual = explain(predictor, x, background=background, **opts)
        if opts["method"] in {"exact_shap", "kernel_shap"} and (
            actual.exactness != "exact"
            or not actual.additive
            or actual.std_error is not None
        ):
            raise ValueError(
                "Fully enumerated explanation did not report exact additive output"
            )
        fields = {
            "attributions": actual.attributions[:, :, 0],
            "expected": actual.expected[:, 0],
            "predictions": actual.predictions[:, 0],
        }
        if sampled:
            fields["attribution_standard_error"] = actual.std_error[:, :, 0]
        return fields
    if exact_reference and profile.parameters["method"] != "exact_shap":
        raise ValueError("The published SHAP reference requires exact_shap")
    if kind == "three-feature" and not exact_reference:
        delta = x[:, None, :] - background[None, :, :]
        total = x[:, None, :] + background[None, :, :]
        contributions = np.column_stack(
            (
                (0.5 * delta[:, :, 0] * total[:, :, 1]).mean(axis=1),
                (0.5 * delta[:, :, 1] * total[:, :, 0]).mean(axis=1),
                2 * delta[:, :, 2].mean(axis=1),
            )
        )
        expected = np.full(len(x), predictor(background).mean())
    else:
        import shap

        masker = shap.maskers.Independent(background, max_samples=len(background))
        if kind == "ridge" and not exact_reference:
            result = shap.PermutationExplainer(predictor, masker, seed=0)(
                x, max_evals=20 * (2 * x.shape[1] + 1)
            )
        else:
            result = shap.ExactExplainer(predictor, masker)(x)
        contributions, expected = result.values, result.base_values
    fields = {
        "attributions": contributions,
        "expected": expected,
        "predictions": predictor(x),
    }
    return fields


def check_hdbscan_reference_versions(profile: Profile) -> None:
    """Check the pinned reference packages before, and outside, the clocked call."""
    from importlib.metadata import version

    pinned = profile.reference_versions
    installed = {name: version(name) for name in pinned}
    if installed != pinned:
        raise ValueError(f"HDBSCAN reference versions differ: {installed}")


def decode_hdbscan_reference(raw: dict) -> dict:
    """Decode the stock reference result after the clocked call."""
    return {
        **{name: np.asarray(raw[name], dtype=np.int64) for name in ("labels", *TREE_FIELDS)},
        **{name: decode(raw[f"{name}_hex"]) for name in FLOAT_FIELDS},
    }


def hdbscan_outputs(profile: Profile, x: np.ndarray, reference: bool) -> dict:
    """Run one HDBSCAN arm; the reference returns the stock encoded result."""
    from n4m.metrics.diagnostics import hdbscan

    params = profile.parameters
    if reference:
        from parity.generators.hdbscan_v1 import reference as stock_hdbscan

        return stock_hdbscan(
            np.asarray(x, dtype=np.float64), params["min_cluster_size"], params["min_samples"],
            "leaf" if params["selection_method"] else "eom", bool(params["allow_single_cluster"]),
        )
    result = hdbscan(
        x,
        params["min_cluster_size"],
        params["min_samples"],
        selection="leaf" if params["selection_method"] else "eom",
        allow_single_cluster=bool(params["allow_single_cluster"]),
    )
    return {
        **{
            name: getattr(result, name)
            for name in ("labels", "membership", "outlier_scores", "persistence")
        },
        **{f"tree_{name}": getattr(result.tree, name) for name in result.tree._fields},
    }


def hdbscan_checks(left: dict, right: dict) -> list[dict]:
    def record(values: dict, expected: bool) -> dict:
        labels = values["labels"]
        sizes = np.bincount(labels[labels >= 0]).tolist()
        suffix = "_hex" if expected else ""
        return {
            "labels": labels.tolist(),
            "cluster_sizes": sizes,
            "n_clusters": len(sizes),
            "rows": len(labels),
            **{name: values[name].tolist() for name in TREE_FIELDS},
            **{
                name + suffix: [pack(">d", value).hex() for value in values[name]]
                for name in FLOAT_FIELDS
            },
        }

    return [
        {
            "field": edge["metric"],
            "metric": "hdbscan_structural_or_scaled_error",
            "atol": edge["tolerance"],
            "rtol": 0.0,
            "max_absolute_error": edge["value"],
            "status": edge["status"],
        }
        for edge in compare_hdbscan(record(left, False), record(right, True))
    ]


def aom_score_fields(score_rows, score_only, fitted_elements) -> dict:
    """The comparable fields of the native AOM candidate score table."""
    return {
        "candidate_indices": score_rows[:, :3],
        "ridge_lambdas": score_rows[:, 3],
        "cv_rmse": score_rows[:, 4],
        "score_only": score_only,
        "fitted_elements": fitted_elements,
    }


def score_aom_candidates(data: dict, params: dict, reference: bool) -> dict:
    from n4m.roles import AomChainScores

    if reference:
        return score_aom_candidates_reference(data, params)
    x, y, folds = (data[key] for key in ("X", "Y", "fold_ids"))
    result = AomChainScores(**params).run(x, y, fold_ids=folds)
    return aom_score_fields(result["candidate_scores"], result["score_only"],
                            sum(result[key].size for key in AOM_FITTED_FIELDS))


def score_aom_candidates_reference(data: dict, params: dict) -> dict:
    """Score the identity and finite-difference ridge candidates in each fold."""
    x, y, folds = (data[key] for key in ("X", "Y", "fold_ids"))
    lambdas = params["ridge_lambdas"]
    padded = np.pad(x, ((0, 0), (1, 1)))
    views = (x, (padded[:, 2:] - padded[:, :-2]) / 2.0)
    candidate_indices, strengths, losses = [], [], []
    for chain, values in enumerate(views):
        for strength in lambdas:
            residuals = np.empty_like(y)
            for fold in range(params["cv"]):
                train = folds != fold
                x_mean, y_mean = values[train].mean(axis=0), y[train].mean()
                centered = values[train] - x_mean
                coefficients = np.linalg.solve(
                    centered.T @ centered + strength * np.eye(x.shape[1]),
                    centered.T @ (y[train] - y_mean),
                )
                residuals[~train] = y[~train] - (
                    (values[~train] - x_mean) @ coefficients + y_mean
                )
            candidate_indices.append([len(losses), chain, 0])
            strengths.append(strength)
            losses.append(np.sqrt(np.mean(np.square(residuals))))
    return {
        "candidate_indices": candidate_indices,
        "ridge_lambdas": strengths,
        "cv_rmse": losses,
        "score_only": 1,
        "fitted_elements": 0,
    }


def evaluate(profile: Profile, data: dict, reference: bool) -> dict:
    from n4m import roles

    if data.keys() != profile.inputs.keys():
        raise ValueError(f"{profile.method}: direct profile input fields differ")
    for name, expected in profile.inputs.items():
        np.testing.assert_array_equal(data[name], expected, err_msg=name)
    params = profile.parameters
    x = data["X"]
    if profile.method == SWEEP:
        return sweep_outputs(profile, data, reference)
    if profile.method == AOM_SCORES:
        return score_aom_candidates(data, params, reference)
    if profile.method == COX:
        return cox_outputs(profile, data, reference)
    if profile.method == SHAP:
        return shap_outputs(profile, data, reference)
    if profile.method == HDBSCAN:
        if not reference:
            return hdbscan_outputs(profile, x, reference)
        check_hdbscan_reference_versions(profile)
        return decode_hdbscan_reference(hdbscan_outputs(profile, x, reference))
    if profile.method == SIGNAL:
        if reference:
            return {
                "signal_type": params["expected_type"],
                "confidence": params["expected_confidence"],
            }
        result = roles.SignalTypeDetector(
            confidence_threshold=params["confidence_threshold"]
        ).run(x, **({"axis": data["axis"]} if "axis" in data else {}))
        return {key: result[key] for key in ("signal_type", "confidence")}
    return inline_operator(profile, data, reference)


def finite_column_quantile_reference(x: np.ndarray, probabilities: list[float]) -> dict:
    """Compute finite-only Type-7 quantiles, preserving exact endpoints."""
    quantiles = np.full((len(probabilities), x.shape[1]), np.nan)
    for column, band in enumerate(x.T):
        valid = band[np.isfinite(band)]
        if len(valid):
            quantiles[:, column] = [
                valid.min()
                if q == 0
                else valid.max()
                if q == 1
                else np.quantile(valid, q, method="linear")
                for q in probabilities
            ]
    return {"quantiles": quantiles, "finite_counts": np.isfinite(x).sum(axis=0)}


def linear_ridge_grid_reference(x: np.ndarray) -> dict:
    """Use unit scale for constant data and the population trace otherwise."""
    scale = float(np.var(x, axis=0).sum()) if np.any(x != x[0]) else 1.0
    return {"scale": scale, "alphas": (scale * np.logspace(-6, 6, 50))[None, :]}


def inline_operator(profile: Profile, data: dict, reference: bool) -> dict:
    """Evaluate the declared operator after the SDK has validated the fixture inputs."""
    from n4m import roles
    from n4m._errors import N4MError
    from n4m.component_analysis import normalize_loss

    params = profile.parameters
    x = data["X"]
    if profile.method == AOM_RIDGE_GRID:
        if not reference:
            result = roles.LinearRidgeGrid().run(x)
            return {field: result[field] for field in ("scale", "alphas")}
        return linear_ridge_grid_reference(x)
    if profile.method == QUANTILES:
        probabilities = params["probabilities"]
        if not reference:
            result = roles.FiniteColumnQuantiles(probabilities=probabilities).run(x)
            return {key: result[key] for key in ("quantiles", "finite_counts")}
        return finite_column_quantile_reference(x, probabilities)
    if profile.method == NORMALIZE:
        if reference:
            baselines = data["baselines"]
            in_domain = (np.isfinite(x).all() and np.isfinite(baselines).all()
                         and (x >= 0.0).all() and (baselines > 0.0).all())
            if in_domain:
                with np.errstate(over="ignore", invalid="ignore"):
                    ratios = np.divide(x, baselines)
                if np.isfinite(ratios).all():
                    return {"loss_ratios": ratios}
            return {"status": 1}
        try:
            return {"loss_ratios": normalize_loss(x, data["baselines"])}
        except N4MError as error:
            if not params["invalid"]:
                raise
            return {"status": error.status}
    raise ValueError(f"Unknown SDK diagnostic {profile.method}")
