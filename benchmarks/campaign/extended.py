"""Language-matched stock comparisons on the same ordered design and inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from campaign import read, write
from measure import (
    case,
    document,
    fields,
    fixture,
    native_run,
    observation,
    project_scope,
)
from reference_routes import RESTORED, extended_cli, specifications
from reference_tasks import host

from benchmarks.cross_binding import breeding_references as breeding
from benchmarks.cross_binding import exploration_references as exploration
from benchmarks.cross_binding import genomic_references as genomic
from benchmarks.cross_binding.fixture_domain import classify

HERE = Path(__file__).parent
JS = HERE / "javascript"
SCORES = {"flexible_pca", "flexible_svd"}
INDICATORS = {"pls_da", "opls_da"}
ONE_OPERATOR = {"op_kinds": [0], "param_offsets": [0, 0], "op_params": []}
# Seed: class shares and parameters. The enumeration covers the selection per
# component when one operator is given.
ENUMERATED = {
    "aom_pls_da": {
        91: ((0.36, 0.32, 0.32), {}),
        92: ((0.5, 0.3, 0.2), {"selection": "per_component", **ONE_OPERATOR}),
        93: ((0.6, 0.4), {"n_components": 6}),
        97: ((0.4, 0.35, 0.25), {"max_components": 4, "cv": 4, "C": 0.2}),
    },
    "aom_ridge_classifier": {
        94: ((0.36, 0.32, 0.32), {}),
        95: ((0.5, 0.3, 0.2), ONE_OPERATOR),
        96: ((0.6, 0.4), {"alpha_grid_low": -3.0, "alpha_grid_high": 3.0, "C": 0.2}),
        98: ((0.4, 0.35, 0.25), {"alpha_grid_size": 13, "cv": 4}),
    },
}
# Seed: channels, targets, series and parameters.
KOOPMAN = {
    421: (120, 1, 1, {"n_components": 3}),
    422: (120, 1, 1, {"n_components": 3, "horizon": 4}),
    423: (120, 2, 3, {"n_components": 3, "horizon": 1}),
    424: (24, 1, 2, {"feature_map": "polynomial", "horizon": 2}),
    425: (24, 1, 1, {"feature_map": "rbf", "n_random_features": 150, "seed": 5}),
    426: (24, 1, 1, {"standardize": False, "horizon": 1}),
}
# Seed: parameters of the methods that make spectra. parity/synthesis_reference.py computes
# their references with SciPy, NumPy and tmm.
LOGS = {"n_samples": 60, "seed": 3}
SCORE = {"coefficients": [1.0, -2.0, 0.5, 0.0]}
BANDS = {
    "wavelengths": np.linspace(1000.0, 2500.0, 120).tolist(),
    "band_centers": [1200.0, 1450.0, 1940.0, 2100.0, 2300.0],
    "band_sigmas": [60.0, 70.0, 0.0, 80.0, 50.0],
    "band_gammas": [0.0, 20.0, 45.0, 0.001, 30.0],
    "band_amplitudes": [0.4, 1.0, 0.7, -0.2, 0.5],
    "band_components": [0, 1, 2, 3, 3],
}
NORMAL = {"distribution": "normal", "seed": 5}
SYNTHESIS = {
    "component_mixture": {501: BANDS, 502: BANDS | {"band_scale": "area"}},
    "concentration_sampler": {
        511: LOGS | {"law": "dirichlet"},
        512: LOGS | {"law": "uniform"},
        513: LOGS | {"law": "lognormal"},
        514: LOGS | {"law": "logistic_normal"},
    },
    "target_sampler": {
        521: SCORE | {"noise_std": 0.05},
        522: SCORE | {"law": "uniform", "target_range": [5.0, 15.0]},
        523: SCORE | {"law": "lognormal", "seed": 9, "noise_std": 0.1},
        524: SCORE | {"law": "classes", "class_weights": [1.0, 2.0, 1.0]},
    },
    "detector_noise": {
        531: {},
        532: {"dark_electrons": 100.0, "flicker_noise": 200.0, "seed": 4},
        533: {"full_well": 7e5, "adc_bits": 12},
    },
    # A long path keeps the exact reflectance linear in the absorption.
    "to_atr": {
        541: {"path_length": 50.0, "reflections": 20.0},
        542: {"path_length": 50.0, "polarization": "s", "angle": 60.0},
        543: {"path_length": 50.0, "polarization": "p", "crystal_index": 3.4},
    },
    "linear_drift": {
        561: NORMAL
        | {"offset_mean": 0.1, "offset_std": 0.05, "slope_mean": 0.0, "slope_std": 1e-4}
    },
    "poly_drift": {562: NORMAL | {"coeff_std": [0.1, 0.05, 0.02]}},
    "wavelength_shift": {563: NORMAL | {"shift_mean": 1.0, "shift_std": 4.0}},
    "wavelength_stretch": {564: NORMAL | {"stretch_std": 0.02}},
    "local_warp": {565: NORMAL | {"shift_std": 6.0}},
}
ON_SPECTRA = {"detector_noise", "to_atr", "linear_drift", "poly_drift"}
ON_SPECTRA |= {"wavelength_shift", "wavelength_stretch", "local_warp"}
SAMPLED = {"concentrations", "y", "labels"}
# Seed: parameters of the choice for a second instrument. The queries are its spectra.
TRANSFER = {
    551: {},
    552: {"depth": 3, "keep": 3, "n_components": 4},
    553: {"depth": 2, "centroid_weight": 0.1, "spread_weight": 0.6, "evr_weight": 0.3},
}
# Seed: parameters of the Grünwald-Letnikov derivative. The first is the published sum over
# all channels, the second a bank of short kernels, the third the function GL of differint.
FRACTIONAL = {
    431: {
        "kernel_size": 121,
        "alphas": [0.5, 1.5],
        "sigmas": [1.0],
        "kernel": "grunwald_letnikov",
        "mode": "constant",
    },
    432: {
        "kernel_size": 21,
        "alphas": [0.5, 1.0, 1.5],
        "sigmas": [0.5, 2.0],
        "kernel": "grunwald_letnikov",
    },
    433: {
        "kernel_size": 120,
        "alphas": [0.5, 1.5],
        "sigmas": [0.5],
        "preset": "differint",
    },
}
# Seed: groups (0: samples) and parameters of the difference between two models.
PAIRED = {
    571: (0, {"metric": "rmse"}),
    572: (0, {"metric": "accuracy", "interval": "percentile", "seed": 3}),
    573: (25, {"metric": "rmse", "seed": 4}),
    574: (25, {"metric": "r2", "interval": "basic", "seed": 5}),
    575: (25, {"metric": "mae", "confidence": 0.9, "seed": 6}),
}
# The seed that blends the local ridge with the global one.
LOCAL_BLEND = 407


def design(name, package, seed):
    """Use a smooth band design and a separate dense, full-rank design."""
    if name in genomic.NAMES:
        args = genomic.design(name, seed)
        return classify(args[2]), *args
    if package == "caret" or name == "pls_lda":
        rng = np.random.default_rng(seed)
        x, y = rng.normal(size=(60, 9)), np.arange(60) % 3
        params = (
            {
                "n_components": 1,
                "scale_x": False,
                "scale_y": False,
                "probability": "softmax" if seed == 998 else "bayes",
            }
            if package == "caret"
            else {"n_components": 2, "preset": "rchemo"}
        )
        return classify(x), params, "predict_proba", x, y, rng.normal(size=(14, 9))
    if name == "uve":
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(30, 9))
        y = x[:, 1] + rng.normal(size=30)
        params = {"n_components": 1, "preset": "cai_li_shao_2008", "n_runs": 10}
        return classify(x), params, "stability", x, y, None
    if name == "kennard_stone" and package == "scipy":
        x = np.random.default_rng(4).normal(size=(35, 6))
        x = np.column_stack([x, x[:, 1]])
        metric = "correlation" if seed == 413 else "chebyshev"
        return classify(x), {"metric": metric, "n_train": 18}, "splitter", x, None, None
    if name == "kennard_stone":
        x = np.random.default_rng(411).normal(size=(35, 7))
        params = {
            "metric": "mahalanobis",
            "pca_components": 0.75 if seed == 411 else 4,
            "n_train": 18,
        }
        return classify(x), params, "splitter", x, None, None
    if name == "wavelet":
        x = np.random.default_rng(seed).normal(size=(2, 515))
        family = {44: "db38", 45: "rbio3.5", 46: "dmey"}[seed]
        return (
            classify(x),
            {"family": family, "mode": "reflect"},
            "transform",
            x,
            None,
            None,
        )
    if package == "fastPLS":
        # The linear branch in fastPLS operates on X, unlike its Gram branches.
        rng = np.random.default_rng(seed // 10)
        x, query = rng.normal(size=(27, 8)), rng.normal(size=(9, 8))
        y = (np.sin(x[:, 0]) + 0.3 * x[:, 2] + rng.normal(0.0, 0.02, len(x))).reshape(
            -1, 1
        )
        return (
            classify(x),
            dict(
                n_components=seed % 10,
                solver="simpls",
                center_x=False,
                center_y=True,
                scale_x=False,
                scale_y=False,
            ),
            "predict",
            x,
            y,
            query,
        )
    if name in ENUMERATED:
        shares, params = ENUMERATED[name][seed]
        # The verdict of a method needs one fixture with the width of spectra.
        width = 120 if seed in {97, 98} else 48
        x, y = enumeration(name).spectra(seed, 80, shares, width)
        return classify(x[:60]), params, "predict_proba", x[:60], y[:60], x[60:]
    if name == "transfer_choice":
        x, query = transfer().instruments(seed, 121)
        return classify(x), TRANSFER[seed], "scores", x, None, query
    if name == "model_comparison":
        x, params = list(comparison().cases())[seed - 580]
        return classify(derived=True), params, comparison_output(params), x, None, None
    if name == "paired_bootstrap":
        x, y, _ = models(seed)
        return classify(derived=True), PAIRED[seed][1], "interval", x, y[:, None], None
    if name == "koopman_pls":
        x, y, _, _ = koopman_rows(seed)
        return classify(x[:60]), KOOPMAN[seed][-1], "predict", x[:60], y[:60], x[60:]
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 120)
    heights = rng.uniform(0.03, 0.28, (60, 4))
    spectra = 0.1 + heights @ np.exp(
        -(((t - np.array([0.15, 0.35, 0.65, 0.78])[:, None]) / 0.09) ** 2)
    )
    if name in SYNTHESIS:
        params = SYNTHESIS[name][seed]
        role = synthesis().output(name, params)
        x = heights
        if name in ON_SPECTRA:
            return classify(spectra), params, role, spectra, None, None
        if name == "concentration_sampler":
            # The laws take the band heights of the spectra for their parameters.
            logs = np.log(heights)
            x = {
                "dirichlet": 20.0 * heights.mean(0, keepdims=True).T,
                "uniform": np.stack((heights.min(0), heights.max(0)), 1),
            }.get(params["law"], np.stack((logs.mean(0), logs.std(0)), 1))
            if params["law"].endswith("normal"):
                correlation = np.corrcoef(logs.T).ravel().tolist()
                params = params | {"correlation": correlation}
        return classify(derived=True), params, role, x, None, None
    spectra += rng.normal(0, 0.0005, spectra.shape)
    if seed == 819:
        spectra = rng.uniform(0.1, 0.75, (60, 12))
    x, query = spectra[:42], spectra[42:]
    if name == "kmeans":
        return classify(x), dict(test_size=0.92, seed=seed), "splitter", x, None, None
    domain = classify(x)
    y = (x[:, 3:4] + x[:, 8:9] - x[:, 5:6]) + rng.normal(0, 0.02, (42, 1))
    if name in {"pls_canonical", "pls_svd"}:
        # Two responses and the default rank, then one unscaled response.
        params = {}
        if name == "pls_canonical":
            params["prediction"] = "y_loadings"
        if seed == 819:
            params |= {"n_components": 1, "scale_x": False, "scale_y": False}
        else:
            y = np.column_stack(
                (y, x[:, x.shape[1] // 2] + rng.normal(0, 0.02, len(x)))
            )
        if name == "pls_svd":
            return domain, params, "transform", x, y, None
        if seed == 404:
            params["solver"] = "svd"
        return domain, params, "predict", x, y, query
    params = {
        "standard_scale": {"ddof": 1},
        "resample_transformer": {"num_samples": 31},
        "ridge": {"alpha": 1.0, "scale_x": False},
        "pls_da": {"n_components": 1},
        "local_ridge": {"k": 7, "alpha": 0.8}
        | ({"local_weight_beta": 0.4} if seed == LOCAL_BLEND else {}),
        "dynamic_pls": {"n_components": 1, "lags": 1, "scale": False},
        "kopls": {"kernel": "rbf", "gamma": 0.2},
        "pls_regression": {"tol": 1e-12},
        "exponential_pls": {
            "forgetting_factor": 0.98 if package == "ikpls" else 1.0,
            "scale_x": False,
            "scale_y": False,
        },
        "savitzky_golay": {
            "window_length": 7,
            "polyorder": 2,
            "mode": "nearest" if package == "ml-savitzky-golay" else "interp",
        },
        "first_derivative": {"edge_order": 1},
        "snv": {"ddof": 1},
        "flexible_pca": {"n_components": 2},
        "flexible_svd": {"n_components": 2, "algorithm": "full"},
        "osc": {"scale": False},
        "fck_static": FRACTIONAL.get(seed),
    }.get(name, {})
    if name in INDICATORS:
        y = (y[:, 0] > np.median(y)).astype(int)
        role = "predict_labels"
    elif name in {"dynamic_pls", "local_ridge"}:
        if name == "dynamic_pls":
            # Use one channel from each consecutive spectrum, in acquisition order.
            x, query = x[:, :1].copy(), query[:, :1].copy()
            y = 0.8 * x + 0.4 * np.roll(x, 1, axis=0)
        return domain, params, "procedure", x, y, query
    elif name in {"ridge", "kopls", "pls_regression", "exponential_pls"}:
        role = "predict"
    else:
        role = "transform"
        if name == "osc":
            x, y = x - x.mean(0), y - y.mean(0)
        else:
            y = None
    return domain, params, role, x, y, None


def enumeration(name):
    """The enumeration by stock packages that wrote the fixture of the method."""
    sys.path.insert(0, str(HERE.parents[1] / "parity"))
    return import_module(f"{name}_reference")


def koopman_rows(seed):
    """Spectra in a random order, with the series and the time step of each row."""
    channels, targets, series, _ = KOOPMAN[seed]
    rows = enumeration("koopman_pls").spectra(seed, 75, channels, targets, series)
    order = np.random.default_rng(seed).permutation(75)
    return [v[order] for v in rows]


def fit_operands(name, seed):
    """Inputs of the fit beside X and y."""
    if name in genomic.NAMES:
        return genomic.operands(name)
    if name == "uve":
        rng = np.random.default_rng(seed)
        return {"draws": [np.arange(30), *(rng.permutation(24) for _ in range(10))]}
    if name == "paired_bootstrap" and PAIRED[seed][0]:
        return {"groups": models(seed)[2]}
    if name != "koopman_pls":
        return {}
    _, _, groups, time = koopman_rows(seed)
    return {"groups": groups[:60], "external_parameter": time[:60]}


def synthesis():
    """The SciPy, NumPy and tmm references of the methods that make spectra."""
    sys.path.insert(0, str(HERE.parents[1] / "parity"))
    return import_module("synthesis_reference")


def transfer():
    """The NumPy, SciPy and PyWavelets reference of the choice for a second instrument."""
    sys.path.insert(0, str(HERE.parents[1] / "parity"))
    return import_module("transfer_choice_reference")


def comparison():
    sys.path.insert(0, str(HERE.parents[1] / "parity"))
    return import_module("model_comparison_reference")


def comparison_output(params):
    return "adjusted_p_values" if "posthoc" in params else "p_value"


def paired():
    """The SciPy reference of the difference between two models."""
    sys.path.insert(0, str(HERE.parents[1] / "parity"))
    return import_module("paired_bootstrap_reference")


def models(seed):
    n_groups, params = PAIRED[seed]
    return paired().two_models(seed, n_groups, params["metric"] == "accuracy")


def wavelengths(name, x):
    """The axis of the cases on spectra that read one."""
    read = name in ON_SPECTRA - {"detector_noise"}
    return np.linspace(1000.0, 2500.0, x.shape[1]) if read else None


def initial_centers(x, seed):
    """Supply the same PCG64 k-means++ starts to all three Lloyd controls."""
    from scipy.spatial.distance import cdist

    draws = np.random.default_rng(seed).random(3)
    starts = [int(draws[0] * len(x))]
    for u in draws[1:]:
        squared = cdist(x, x[starts], metric="sqeuclidean").min(axis=1)
        starts.append(int(np.searchsorted(squared.cumsum(), u * squared.sum())))
    return x[starts]


def python_stock(name, package, x, y, query, params, **operands):
    if name == "kennard_stone":
        from scipy.spatial.distance import cdist

        distances = cdist(x, x, metric=params["metric"])
        selected = list(np.unravel_index(distances.argmax(), distances.shape))
        while len(selected) < params["n_train"]:
            nearest = distances[:, selected].min(axis=1)
            nearest[selected] = -1
            selected.append(nearest.argmax())
        return ~np.isin(np.arange(len(x)), selected)
    if name == "wavelet":
        import pywt

        return np.hstack(pywt.dwt(x, params["family"], mode=params["mode"]))
    if name == "uve":
        from sklearn.cross_decomposition import PLSRegression

        def fit(a, b):
            return PLSRegression(n_components=1, scale=False).fit(a, b)

        rows, *draws = operands["draws"]
        train, test = rows[:24], rows[24:]
        coefs = np.array([fit(x[r[:12]], y[r[:12]]).coef_.ravel() for r in draws])
        stability = abs(coefs.mean(0)) / coefs.std(0, ddof=1)
        order = np.argsort(-stability)
        errors = []
        for width in range(1, len(order) + 1):
            a = x[:, order[:width]]
            pred = fit(a[train], y[train]).predict(a[test]).ravel()
            errors.append(np.mean((pred - y[test]) ** 2) ** 0.5)
        return {
            "real_stability_scores": stability,
            "assessment_rmse": errors,
            "selected_indices": order[: 1 + np.argmin(errors)],
        }
    if name == "koopman_pls":
        return enumeration(name).fit_predict(
            x, y, query, params, operands["groups"], operands["external_parameter"]
        )["predictions"]
    if name in SYNTHESIS:
        return synthesis().reference(name, params, x, wavelengths(name, x))
    if name == "paired_bootstrap":
        return paired().reference(x, y, operands.get("groups"), params)["interval"]
    if name == "model_comparison":
        if (
            params.get("posthoc") == "nemenyi"
            and version("scikit-posthocs") != "0.20.0"
        ):
            raise ValueError("scikit-posthocs 0.20.0 required")
        if (
            params.get("posthoc") == "holm"
            or params.get("mcnemar_method") in {"corrected", "uncorrected"}
        ) and version("statsmodels") != "0.14.6":
            raise ValueError("statsmodels 0.14.6 required")
        return comparison().reference(x, params)
    if name == "transfer_choice":
        ranking, _, _ = transfer().choose(x, query, params)
        return np.array([score for _, score, _ in ranking])
    if name in ENUMERATED:
        reference = enumeration(name)
        operators = reference.COMPACT[:1] if "op_kinds" in params else reference.COMPACT
        if name == "aom_pls_da":
            options = {
                "n_components": params.get("n_components", 0),
                "max_components": params.get("max_components", 15),
                "c": params.get("C", 1.0),
            }
        else:
            ends = [
                params.get(f"alpha_grid_{k}", v)
                for k, v in (("low", -6.0), ("high", 6.0))
            ]
            size = params.get("alpha_grid_size", 50)
            options = {"grid": (*ends, size), "c": params.get("C", 1.0)}
        folds = reference.stratified_folds(y, params.get("cv", 5))
        return reference.fit_predict(x, y, query, folds, operators, **options)[
            "probabilities"
        ]
    if name == "ridge":
        design = np.vstack((x - x.mean(0), np.eye(x.shape[1])))
        target = np.vstack((y - y.mean(0), np.zeros((x.shape[1], 1))))
        coef = np.linalg.lstsq(design, target, rcond=None)[0]
        return y.mean(0) + (x - x.mean(0)) @ coef
    if name == "resample_transformer":
        t = np.linspace(0, 1, x.shape[1])
        return np.array([np.interp(np.linspace(0, 1, 31), t, row) for row in x])
    if name == "baseline":
        return x - x.mean(0)
    if name == "standard_scale":
        return (x - x.mean(0)) / x.std(0, ddof=1)
    if name == "normalize":
        return x / np.linalg.norm(x, axis=0)
    if name == "kmeans":
        from sklearn.cluster import KMeans
        from sklearn.metrics import pairwise_distances_argmin

        fit = KMeans(
            n_clusters=3,
            init=initial_centers(x, params["seed"]),
            n_init=1,
            algorithm="lloyd",
            tol=0,
            max_iter=100,
        ).fit(x)
        return ~np.isin(
            np.arange(len(x)), pairwise_distances_argmin(fit.cluster_centers_, x)
        )
    if name in SCORES:
        a = x - x.mean(0) if name == "flexible_pca" else x
        return a @ np.linalg.svd(a, full_matrices=False)[2][:2].T
    if name == "fck_static":
        from differint.differint import GL, GLcoeffs
        from scipy.signal import lfilter

        before = params["kernel_size"] - 1
        if params.get("preset") == "differint":
            end = before * params["sigmas"][0]
            bands = [
                [GL(a, row, 0.0, end, len(row)) for row in x] for a in params["alphas"]
            ]
            return np.hstack(bands)
        edge = "constant" if params.get("mode") == "constant" else "edge"
        padded = np.pad(x, ((0, 0), (before, 0)), mode=edge)
        bands = [
            lfilter(GLcoeffs(order, before) / step**order, 1.0, padded)[:, before:]
            for order in params["alphas"]
            for step in params["sigmas"]
        ]
        return np.hstack(bands)
    if name == "to_absorbance":
        return -np.log10(x)
    if name == "from_absorbance":
        return np.power(10, -x)
    if name == "area_normalization":
        return x / x.sum(axis=1, keepdims=True)
    if name == "row_l2_normalize":
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    if name == "detrend":
        from numpy.polynomial.polynomial import polyfit, polyval

        axis = np.arange(x.shape[1])
        return x - polyval(axis, polyfit(axis, x.T, 1))
    if name == "local_ridge":
        train = x - x.mean(0)
        gram, cross = train @ train.T, (query - x.mean(0)) @ train.T
        centered = y - y.mean(0)
        if package == "scikit-learn":
            from sklearn.neighbors import NearestNeighbors

            search = NearestNeighbors(n_neighbors=params["k"]).fit(x)
            nearest = search.kneighbors(query, return_distance=False)
        else:
            distance = np.diag(gram) - 2 * cross
            nearest = np.argsort(distance, kind="stable")[:, : params["k"]]
        predictions = []
        for row, ids in zip(cross, nearest, strict=True):
            sub = gram[np.ix_(ids, ids)]
            if package == "scikit-learn":
                from sklearn.kernel_ridge import KernelRidge

                model = KernelRidge(kernel="precomputed", alpha=params["alpha"])
                pred = model.fit(sub, centered[ids]).predict(row[None, ids])[0]
            else:
                pred = row[ids] @ np.linalg.solve(
                    sub + params["alpha"] * np.eye(len(ids)), centered[ids]
                )
            predictions.append(y.mean(0) + pred)
        beta = params.get("local_weight_beta", 1.0)
        if beta < 1:
            penalty = params["alpha"] * np.eye(len(gram))
            fitted = y.mean(0) + cross @ np.linalg.solve(gram + penalty, centered)
            return beta * np.array(predictions) + (1 - beta) * fitted
        return np.array(predictions)
    if name == "dynamic_pls":
        from trendfitter.models import DiPLS

        model = DiPLS(tol=1e-12)
        model.fit(x - x.mean(0), y - y.mean(0), latent_variables=1, s=1)
        np.testing.assert_allclose(model.inner_alpha, 0, atol=1e-12)
        return model.predict(query - x.mean(0)) + y.mean(0)
    if package == "ikpls":
        from ikpls.numpy import PLS

        model = PLS(algorithm=2, ddof=0, scale_X=False, scale_Y=False)
        model.fit(
            x,
            y,
            A=2,
            sample_weight=params["forgetting_factor"] ** np.arange(len(x) - 1, -1, -1),
        )
        return model.predict(x, n_components=2)
    if package == "scikit-learn":
        from sklearn.cross_decomposition import PLSSVD, PLSCanonical, PLSRegression

        if name in {"pls_canonical", "pls_svd"}:
            options = {
                "n_components": params.get("n_components", 2),
                "scale": params.get("scale_x", True),
            }
            if name == "pls_svd":
                return PLSSVD(**options).fit(x, y).transform(x)
            model = PLSCanonical(algorithm=params.get("solver", "nipals"), **options)
            return model.fit(x, y).predict(query)
        model = PLSRegression(
            n_components=params.get("n_components", 2), scale=name == "pls_da"
        )
        prediction = model.fit(x, y).predict(x)
        return prediction > 0.5 if name == "pls_da" else prediction
    raise ValueError(name)


def javascript_bundle():
    packages = json.loads((JS / "package.json").read_bytes())["dependencies"]
    for package, pin in packages.items():
        meta = read(JS / "node_modules" / package / "package.json")
        if (meta["name"], meta["version"], meta["license"]) != (package, pin, "MIT"):
            raise ValueError(f"{package}: unexpected source or licence")
    return subprocess.check_output(
        [
            JS / "node_modules/.bin/esbuild",
            "stock.mjs",
            "--bundle",
            "--platform=browser",
            "--global-name=stock",
        ],
        cwd=JS,
        text=True,
    )


def stock(spec, name, x, y, query, params, bundle, browser, **operands):
    if spec["id"] in genomic.PROFILES:
        return genomic.stock(name, x, y, query, params, **operands)
    if name == "wavelet":
        if version("PyWavelets") != "1.9.0":
            raise ValueError("PyWavelets 1.9.0 required")
        return python_stock(name, "PyWavelets", x, y, query, params)
    sdk = host(spec)
    package = spec.get("package") or {
        "python-local-ridge-gram": "numpy",
        "python-trendfitter-dipls": "trendfitter",
        "python-ikpls-geometric": "ikpls",
    }.get(spec["id"], "ropls")
    if package == "fastPLS":
        from current_references import stock_fastpls

        return stock_fastpls(
            x,
            y,
            query,
            dict(
                kernel="linear",
                n_components=params["n_components"],
                gamma=0.12,
                degree=2,
                offset=0.8,
            ),
        )[0]
    if sdk == "python":
        if version(package) != spec.get("version", "2.4.6"):
            raise ValueError(f"Incorrect version of {package}")
        return python_stock(name, package, x, y, query, params, **operands)
    if sdk == "wasm":
        if spec["version"] != read(JS / "package.json")["dependencies"][package]:
            raise ValueError(f"Incorrect version of {package}")
        request = dict(
            method=name,
            pkg=package,
            x=x.tolist(),
            y=y.tolist() if y is not None else None,
            params=params,
        )
        if name == "kmeans":
            request["centers"] = initial_centers(x, params["seed"]).tolist()
        if browser:
            return browser.page.evaluate("v => stock.compare(v)", request)
        script = (
            bundle
            + "\nconsole.log(JSON.stringify(stock.compare(JSON.parse(require('fs').readFileSync(0,'utf8')))))"
        )
        with TemporaryDirectory() as work:
            path = Path(work) / "reference.cjs"
            path.write_text(script)
            return json.loads(
                subprocess.check_output(
                    [os.environ["CAMPAIGN_NODE"], path],
                    input=json.dumps(request).encode(),
                )
            )
    with TemporaryDirectory() as work:
        np.savetxt(Path(work) / "x", x)
        if name == "kennard_stone":
            np.savetxt(Path(work) / "pc", [params["pca_components"]])
        if package == "caret":
            name = "caret_" + params["probability"]
        if name == "kmeans":
            np.savetxt(Path(work) / "centers", initial_centers(x, params["seed"]))
        if y is not None:
            np.savetxt(Path(work) / "y", y)
        if query is not None:
            np.savetxt(Path(work) / "query", query)
        cmd = (
            [os.environ["N4M_RSCRIPT"], "--vanilla", HERE / "extended.R"]
            if sdk == "r"
            else [os.environ["N4M_OCTAVE"], "-qf", "--no-history", HERE / "extended.m"]
        )
        subprocess.run([*cmd, name], cwd=work, check=True, stdout=subprocess.DEVNULL)
        return np.loadtxt(Path(work) / "results", ndmin=2)


def native(method, role, params, x=None, y=None, query=None, **operands):
    from n4m.roles import method_class

    model = method_class(method)(**params)
    if role in exploration.PROFILES:
        return exploration.native(model, method, operands["inputs"])
    if role in breeding.PROFILES:
        return breeding.native(model, role, operands["inputs"], query)
    axis = wavelengths(method.split(".")[-1], x)
    if role == "splitter":
        _, held_out = next(model.split(x))
        return np.isin(np.arange(len(x)), held_out)
    if role == "procedure":
        return model.run(x, y, X_target=query)["predictions"]
    if role == "augment":
        return model.augment(x, axis=axis)
    if role in {"p_value", "adjusted_p_values"}:
        result = model.run(x)
        if role == "p_value":
            return {k: result[k] for k in ("statistic", "p_value")}
        return result
    if role in SAMPLED:
        return model.run(x)[role]
    if role == "scores":
        return model.run(x, X_target=query)[role]
    if role == "interval":
        return model.run(x, y, **operands)[role]
    model.fit(x, y, **operands, **({} if axis is None else {"axis": axis}))
    if role == "stability":
        result = model.fit_result_
        return {
            "real_stability_scores": result["real_stability_scores"].ravel(),
            "assessment_rmse": result["assessment_rmse"].ravel(),
            "selected_indices": model.selected_indices_,
        }
    if role == "selected_indices":
        return model.selected_indices_
    if role == "predict_proba":
        return model.predict_proba(query)
    return (
        model.transform(x)
        if role == "transform"
        else model.predict(x if query is None else query)
    )


def compare(method, spec, reference_role, seed, revision, invocation, bundle, browser):
    name = method.split(".")[-1]
    scenario = f"stock-{spec['id']}-{seed}"
    if spec["id"] in exploration.PROFILES:
        params, inputs = exploration.design(method, seed)
        domain = classify(inputs["X"])
        digest = fixture(*inputs.values())
        actual, execution = invocation(method, spec["id"], params, inputs=inputs)
        expected = exploration.stock(method, params, inputs)
    elif spec["id"] in breeding.PROFILES:
        params, inputs, query = breeding.design(spec["id"], seed)
        domain = classify(inputs.get("X"))
        request = breeding.encode({"p": params, "inputs": inputs, "query": query})
        digest = hashlib.sha256(request.encode()).hexdigest()
        actual, execution = invocation(
            method, spec["id"], params, inputs=inputs, query=query
        )
        expected = breeding.stock(spec, request)
        # R vectors and role column vectors have the same ordered coordinates.
        for outputs in (actual, expected):
            for key, value in outputs.items():
                if np.ndim(value) == 2 and np.shape(value)[1] == 1:
                    outputs[key] = np.ravel(value)
    else:
        pkg = "ikpls" if spec["id"] == "python-ikpls-geometric" else spec.get("package")
        domain, params, role, x, y, query = design(name, pkg, seed)
        operands = fit_operands(name, seed)
        arrays = (x, y, query, *operands.values())
        if "draws" in operands:
            arrays = (x, y, *operands["draws"])
        digest = fixture(*(v for v in arrays if v is not None))
        actual, execution = invocation(method, role, params, x, y, query, **operands)
        expected = stock(spec, name, x, y, query, params, bundle, browser, **operands)
        if execution and name == "model_comparison":
            # The SDK recipe requests a single result field.
            expected = expected[role]
        if not isinstance(expected, dict):
            actual, expected = single_output(name, role, actual, expected)
    if actual.keys() != expected.keys():
        raise ValueError(f"{scenario}: output fields differ")
    output = fields(actual)
    sdk = host(spec) if execution else None
    arm = (
        observation(
            "sdk-" + sdk,
            "native",
            "n4m via " + sdk,
            sdk,
            output,
            None,
            sdk_execution=execution,
        )
        if sdk
        else native_run(output, None)
    )
    ref = observation(
        "sdk-reference" if sdk else "cli-reference",
        "reference",
        spec["implementation"],
        spec["language"],
        fields(expected),
        None,
        version=spec.get(
            "version", {"wavelet": "1.9.0", "kennard_stone": "0.2.8"}.get(name, "2.4.6")
        ),
        reference_id=spec["id"],
        reference_role=reference_role,
    )
    row = case(method, scenario, digest, revision, [arm, ref], parameters=params)
    row["fixture_domain"] = domain
    if sdk:
        ref["sdk_execution"] = dict(
            recipe_format="json",
            entry_point=spec["implementation"],
            recipe_sha256=hashlib.sha256(
                json.dumps([spec, params, digest], sort_keys=True).encode()
            ).hexdigest(),
        )
        row["runs"] = {"cli": [], "sdk": [arm, ref]}
        for item in [arm, ref, *row["comparisons"]]:
            item["mode"] = "sdk"
        arm["executed_in"], ref["executed_in"] = "sdk", "direct"
        row = project_scope(row, validate_outputs=True, preserve_retired_controls=True)
        row.update(sdk=sdk, input_sha256=[digest])
    return row


def single_output(name: str, role: str, actual, expected) -> tuple[dict, dict]:
    actual, expected = map(np.asarray, (actual, expected))
    if role == "predict_labels" or name == "kmeans" or role == "labels":
        actual, expected = actual.astype(int).ravel(), expected.astype(int).ravel()
    elif actual.ndim == 1 or expected.ndim == 1:
        actual, expected = actual.reshape(-1, 1), expected.reshape(-1, 1)
    if name in SCORES:
        # A singular vector and its negative describe the same axis.
        expected = expected * np.where((actual * expected).sum(0) < 0, -1.0, 1.0)
    metric = {
        "splitter": "test_membership",
        "predict_labels": "labels",
        "predict_proba": "probabilities",
        "procedure": "predictions",
        "predict": "predictions",
        "transform": "spectra",
        "augment": "spectra",
    }.get(role, role)
    return {metric: actual}, {metric: expected}


def designs(spec):
    if spec["id"] in RESTORED:
        return RESTORED[spec["id"]][1]
    if spec["id"] in exploration.PROFILES:
        return (375, 376)
    if spec["id"] in breeding.PROFILES:
        return breeding.SEEDS
    if spec["id"] in genomic.PROFILES:
        return genomic.PROFILES[spec["id"]][1]
    if spec["id"] == "python-sklearn-pls-canonical":
        return (403, 404, 819)
    if spec.get("package") == "fastPLS":
        return (121, 122, 123, 721, 722, 723)
    for name, seeds in ENUMERATED.items():
        if spec["id"] == f"python-{name.replace('_', '-')}-enumeration":
            return tuple(seeds)
    if spec["id"] == "python-koopman-pls-composed":
        return tuple(KOOPMAN)
    if spec["id"] == "python-model-comparison-scipy":
        return tuple(range(580, 596))
    if spec["id"] == "python-paired-bootstrap-scipy":
        return tuple(PAIRED)
    if spec["id"] == "python-differint-glcoeffs":
        return tuple(FRACTIONAL)
    if spec["id"] == "python-transfer-choice-composed":
        return tuple(TRANSFER)
    for name, seeds in SYNTHESIS.items():
        if spec["id"].startswith(f"python-{name.replace('_', '-')}-"):
            return tuple(seeds)
    if spec["id"] in {"python-local-ridge-gram", "python-scikit-learn-local-ridge"}:
        return (403, LOCAL_BLEND, 819)
    return (403, 819)


def cli(revision):
    bundle = javascript_bundle()

    def direct(*args, **operands):
        return native(*args, **operands), None

    return document(
        [
            compare(m, s, r, seed, revision, direct, bundle, None)
            for m, s, r in specifications()
            if extended_cli(m, s)
            for seed in designs(s)
        ]
    )


def executor(sdk, stack, bundle):
    """Use public SDK results only, preserving calibration and query order."""
    from sdk_runner import extract, prepare

    runner = Path(os.environ["CT"]) / "examples/catalog_runner"
    catalog = HERE / "catalog"
    manifest = read(Path(os.environ["B"]) / "manifest.json")
    entries = {item["method_id"]: item for item in manifest["methods"]}
    browser = None
    if sdk == "wasm":
        import atexit

        from catalog.browser import Browser

        invoke = browser = Browser(runner, catalog / "catalog_wasm.mjs")
        atexit.unregister(browser.close)
        stack.callback(browser.close)
        if browser.manifest["methods"] != manifest["methods"]:
            raise ValueError("WASM manifest differs from the native owner")
        browser.page.add_script_tag(content=bundle)
    elif sdk == "python":
        from catalog.catalog_runner import manifest as loaded
        from catalog.catalog_runner import python_runner

        if loaded()["methods"] != manifest["methods"]:
            raise ValueError("Python manifest differs from the native owner")
        invoke = stack.enter_context(python_runner(runner))
    else:
        from catalog.hosts import Host

        entry = HERE / "catalog_host.R" if sdk == "r" else catalog / "catalog_octave.m"
        invoke = Host(sdk, runner, entry, manifest)

    def mat(a):
        return dict(data=a.ravel().tolist(), rows=len(a), cols=a.shape[1])

    def execute(method, role, params, x, y, query, **operands):
        inputs = {"X": mat(x), **{k: v.tolist() for k, v in operands.items()}}
        if role in {"predict_labels", "predict_proba"}:
            inputs["labels"] = y.tolist()
        elif y is not None:
            inputs["Y"] = mat(y)
        axis = wavelengths(method.split(".")[-1], x)
        if axis is not None:
            inputs["axis"] = axis.tolist()
        run = (
            role in {"augment", "scores", "interval", "p_value", "adjusted_p_values"}
            or role in SAMPLED
        )
        request = dict(
            inputs=inputs, params=params, roles=["procedure" if run else role]
        )
        if query is not None:
            if role in {"predict", "predict_proba"}:
                request["eval"] = {"X": mat(query)}
            else:
                inputs["X_target"] = mat(query)
        task = dict(method=method, request=request)
        if role == "selected_indices":
            request["roles"] = ["selector"]
        if params.get("relationship") == "additive_dominance":
            task["retention"] = True
        recipe, ids, kind = prepare(task, entries[method])
        key = hashlib.sha256(
            json.dumps(recipe, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if sdk == "python" and "probe" in recipe:
            from sdk_runner import python_predict

            result = python_predict(recipe)
        else:
            result = invoke(
                dict(schema_version=1, request=recipe, direct=[], fixture=key)
            )["n4a"]
        if result["status"] != "pass":
            raise ValueError(result["reason"])
        observed = extract(result["output"], kind, ids)
        output = observed[
            {"procedure": "predictions", "splitter": "test_membership"}.get(role, role)
        ]
        if method == "models.pls.dynamic_pls":
            np.testing.assert_array_equal(
                np.ravel(observed["row_indices"]), np.arange(1, len(query))
            )
        return output, dict(
            recipe_format="json",
            entry_point={
                "wasm": "run",
                "python": "nirs4all.command",
                "octave": "nirs4all.run",
                "r": "nirs4all_run",
            }[sdk],
            recipe_sha256=key,
        )

    return execute, browser


def sdk_scopes(sdk, revision):
    bundle = javascript_bundle() if sdk == "wasm" else None
    with ExitStack() as stack:
        invoke, browser = executor(sdk, stack, bundle)
        return [
            compare(m, s, r, seed, revision, invoke, bundle, browser)
            for m, s, r in specifications()
            if s.get("lane") == "extended" and host(s) == sdk
            for seed in designs(s)
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sdk", choices=["python", "r", "octave", "wasm"])
    parser.add_argument("revision")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    write(args.out, sdk_scopes(args.sdk, args.revision))
