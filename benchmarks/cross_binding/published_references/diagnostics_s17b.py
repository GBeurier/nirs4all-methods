# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published implementations for discrete, spectral and regression diagnostics."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Reference:
    package: str
    version: str
    implementation: str
    language: str = "Python"


REFERENCES = {
    "diagnostics.cluster_jaccard_matrix": Reference(
        "scikit-learn", "1.9.1", "sklearn.metrics.jaccard_score"
    ),
    "diagnostics.energy_distance": Reference(
        "energy", "1.7-12", "energy::eqdist.e", "R"
    ),
    "diagnostics.group_means": Reference("pandas", "2.2.3", "pandas GroupBy.agg"),
    "diagnostics.hdbscan": Reference("hdbscan", "0.8.44", "hdbscan.HDBSCAN.fit"),
    "diagnostics.model_selection": Reference("caret", "7.0-1", "caret::oneSE", "R"),
    "diagnostics.pca_reference_qc": Reference(
        "mdatools", "0.16.0", "mdatools::pca and predict.pca", "R"
    ),
    "diagnostics.regression_metrics": Reference(
        "modelskill", "0.1.1", "modelskill::model_metrics", "R"
    ),
    "diagnostics.regression_scores": Reference(
        "modelskill", "0.1.1", "modelskill::model_metrics", "R"
    ),
    "diagnostics.variance_components": Reference(
        "VCA", "1.5.2", "VCA::anovaVCA and VCAinference", "R"
    ),
    "filters.y_outlier": Reference(
        "feature-engine", "1.9.4", "feature_engine OutlierTrimmer"
    ),
    "model_selection.ranking": Reference(
        "agricolae", "1.3-7", "agricolae::friedman", "R"
    ),
    "utilities.hotelling_t2": Reference(
        "specProc", "0.9.0", "specProc::q_residuals", "R"
    ),
    "utilities.q_residuals": Reference(
        "specProc", "0.9.0", "specProc::q_residuals", "R"
    ),
    "utilities.sweep": Reference(
        "scikit-learn", "1.9.1", "sklearn.model_selection.GridSearchCV"
    ),
}


def jaccard(params: dict) -> dict:
    from sklearn.metrics import confusion_matrix, jaccard_score

    left = np.asarray(params["labels_a"]) == np.arange(params["clusters_a"])[:, None]
    right = np.asarray(params["labels_b"]) == np.arange(params["clusters_b"])[:, None]
    shape = (len(left), len(right))
    scores, counts = np.empty(shape), np.empty(shape, dtype=np.int64)
    for (i, a), (j, b) in product(enumerate(left), enumerate(right)):
        score = jaccard_score(a, b, zero_division=0)
        scores[i, j] = score if (a | b).any() else np.nan
        counts[i, j] = confusion_matrix(a, b, labels=[False, True])[1, 1]
    return {
        "jaccard_scores": scores,
        "intersection_counts": counts,
        "cluster_sizes_a": left.sum(axis=1),
        "cluster_sizes_b": right.sum(axis=1),
    }


def group_means(x: np.ndarray, params: dict) -> dict:
    import pandas as pd

    columns = {f"x{i}": x[:, i] for i in range(x.shape[1])}
    groups = pd.Categorical(
        params["codes"], categories=range(params["n_groups"]), ordered=True
    )
    table = (
        pd.DataFrame(columns)
        .groupby(groups, observed=False)
        .agg(**{name: (name, "mean") for name in columns}, count=("x0", "size"))
    )
    return {
        "group_means": table[list(columns)].to_numpy(),
        "counts": table["count"].to_numpy(),
    }


def hdbscan(x: np.ndarray, params: dict) -> dict:
    from hdbscan import HDBSCAN

    fit = HDBSCAN(
        algorithm="generic",
        min_cluster_size=params["min_cluster_size"],
        min_samples=params["min_samples"] - 1,
        cluster_selection_method="leaf" if params["selection_method"] else "eom",
        allow_single_cluster=bool(params["allow_single_cluster"]),
    ).fit(x)
    return {
        "labels": fit.labels_,
        "membership": fit.probabilities_,
        "outlier_scores": fit.outlier_scores_,
        "persistence": fit.cluster_persistence_,
    }


def outlier_trimmer(target: np.ndarray, params: dict) -> dict:
    import pandas as pd
    from feature_engine.outliers import OutlierTrimmer

    strategy = params["method"]
    fold = params["threshold"]
    capping = {"zscore": "gaussian", "percentile": "quantiles"}.get(strategy, strategy)
    if strategy == "mad":
        fold *= 1.4826 * 0.67449
    elif strategy == "percentile":
        if params["lower_percentile"] + params["upper_percentile"] != 100:
            raise ValueError(
                "OutlierTrimmer's two-tailed quantile profile requires symmetric tails"
            )
        fold = params["lower_percentile"] / 100
    frame = pd.DataFrame({"target": np.ravel(target)})
    returned = OutlierTrimmer(
        capping_method=capping, tail="both", fold=fold
    ).fit_transform(frame)
    return {"keep_mask": frame.index.isin(returned.index)}


def grid_search(x: np.ndarray, target: np.ndarray, params: dict) -> dict:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, PredefinedSplit

    fit = GridSearchCV(
        Ridge(fit_intercept=False, solver="svd"),
        {"alpha": params["ridge_lambdas"]},
        cv=PredefinedSplit(params["fold_ids"]),
        scoring="neg_mean_squared_error",
        refit=False,
        error_score="raise",
    ).fit(x, target)
    return {"ridge_heldout_rmse": np.sqrt(-fit.cv_results_["mean_test_score"])}


def energy_permutations(params: dict) -> list[np.ndarray]:
    codes = np.asarray(params["codes"])
    rng = np.random.default_rng(params["seed"])
    return [rng.permutation(codes) for _ in range(params["permutations"])]


def r_reference(method: str, inputs: dict, params: dict, *, rscript: str) -> dict:
    ref = REFERENCES[method]
    request = {
        "method": method,
        "params": params,
        "x": np.asarray(inputs["X"]).tolist(),
    }
    for key in ("target", "target_domain"):
        if key in inputs:
            request[key] = np.asarray(inputs[key]).tolist()
    if method == "diagnostics.energy_distance":
        # Convert the fixture's permuted labels into row order within each group.
        request["permutations"] = [
            (np.argsort(labels, kind="stable") + 1).tolist()
            for labels in energy_permutations(params)
        ]
    result = subprocess.run(
        [
            rscript,
            "--vanilla",
            str(Path(__file__).with_suffix(".R")),
            ref.package,
            ref.version,
        ],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=False,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"{ref.package} {ref.version}: {result.stderr.strip()}")
    return {
        key: np.asarray(np.nan if value == "NA" else value, dtype=float)
        for key, value in json.loads(result.stdout).items()
    }


def evaluate(
    method: str, inputs: dict, params: dict, *, rscript: str | None = None
) -> dict:
    """Call the pinned package; return only package results and output bookkeeping."""
    ref = REFERENCES[method]
    if ref.language == "R":
        return r_reference(
            method, inputs, params, rscript=rscript or os.getenv("RSCRIPT", "Rscript")
        )
    actual = version(ref.package)
    if actual != ref.version:
        raise RuntimeError(f"{ref.package}: expected {ref.version}, found {actual}")
    if method == "diagnostics.cluster_jaccard_matrix":
        return jaccard(params)
    if method == "diagnostics.group_means":
        return group_means(inputs["X"], params)
    if method == "diagnostics.hdbscan":
        return hdbscan(inputs["X"], params)
    if method == "filters.y_outlier":
        return outlier_trimmer(inputs["target"], params)
    if method == "utilities.sweep":
        return grid_search(inputs["X"], inputs["target"], params)
    raise ValueError(method)
