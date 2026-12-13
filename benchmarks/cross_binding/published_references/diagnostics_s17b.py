# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Published implementations for discrete, spectral and regression diagnostics."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

HDBSCAN_NUMPY = "2.4.6"
HDBSCAN_SKLEARN = "1.9.1"
HDBSCAN_DISABLED_FEATURES = "X86_V3,X86_V4,AVX512_ICL,AVX512_SPR"


@dataclass(frozen=True)
class Reference:
    package: str
    version: str
    implementation: str
    language: str = "Python"


REFERENCES = {
    "diagnostics.cluster_jaccard_matrix": Reference(
        "OTclust", "1.0.6", "OTclust::jaccard", "R"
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
    "diagnostics.variance_components": Reference("VCA", "1.5.2", "VCA::remlVCA", "R"),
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
    "utilities.sweep": Reference("plsdof", "0.5-0", "plsdof::ridge.cv", "R"),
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
    # NumPy dispatches its unstable argsort at import time. Use the published
    # package in a fresh process with its scalar sort selected explicitly.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from benchmarks.cross_binding.published_references.diagnostics_s17b "
                "import hdbscan_scalar_worker; hdbscan_scalar_worker()"
            ),
        ],
        input=json.dumps({"x": x.tolist(), "params": params}),
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
        env={**os.environ, "NPY_DISABLE_CPU_FEATURES": HDBSCAN_DISABLED_FEATURES},
    )
    if result.returncode:
        raise RuntimeError(f"hdbscan scalar reference failed: {result.stderr.strip()}")
    return {key: np.asarray(value) for key, value in json.loads(result.stdout).items()}


def hdbscan_scalar_worker() -> None:
    from numpy._core._multiarray_umath import __cpu_features__

    if np.__version__ != HDBSCAN_NUMPY or __cpu_features__.get("X86_V3", True):
        raise RuntimeError(
            f"The reference requires NumPy {HDBSCAN_NUMPY} with scalar x86 argsort"
        )
    if version("scikit-learn") != HDBSCAN_SKLEARN:
        raise RuntimeError(f"The reference requires scikit-learn {HDBSCAN_SKLEARN}")
    request = json.load(sys.stdin)
    output = hdbscan_fit(np.asarray(request["x"]), request["params"])
    # Preserve the dtype of nonempty cluster labels across transport.
    json.dump({key: value.tolist() for key, value in output.items()}, sys.stdout)


def hdbscan_fit(x: np.ndarray, params: dict) -> dict:
    from hdbscan import HDBSCAN

    fit = HDBSCAN(
        algorithm="generic",
        metric="euclidean",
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


def reference_domain_reason(method: str, params: dict) -> str | None:
    if method == "diagnostics.hdbscan" and params["min_samples"] < 2:
        return "hdbscan requires at least one other row in the core-distance count"
    if method == "diagnostics.cluster_jaccard_matrix" and any(
        set(params[f"labels_{side}"]) != set(range(params[f"clusters_{side}"]))
        for side in ("a", "b")
    ):
        return "Noise or a declared empty cluster"
    if method == "utilities.sweep":
        fold_sizes = np.unique(params["fold_ids"], return_counts=True)[1]
        if len(set(fold_sizes)) != 1:
            return "Unequal fold sizes"
        if len(params["ridge_lambdas"]) < 2:
            return "ridge.cv requires a multi-penalty path"
    return None


def evaluate(
    method: str,
    inputs: dict,
    params: dict,
    *,
    rscript: str | None = None,
    include_weighted_energy: bool = False,
) -> dict:
    """Call the pinned package; return only package results and output bookkeeping."""
    if reason := reference_domain_reason(method, params):
        raise ValueError(reason)
    ref = REFERENCES[method]
    if ref.language == "R":
        output = r_reference(
            method, inputs, params, rscript=rscript or os.getenv("RSCRIPT", "Rscript")
        )
        if method == "diagnostics.energy_distance" and not include_weighted_energy:
            output.pop("weighted_distances")
        return output
    actual = version(ref.package)
    if actual != ref.version:
        raise RuntimeError(f"{ref.package}: expected {ref.version}, found {actual}")
    if method == "diagnostics.group_means":
        return group_means(inputs["X"], params)
    if method == "diagnostics.hdbscan":
        return hdbscan(inputs["X"], params)
    if method == "filters.y_outlier":
        return outlier_trimmer(inputs["target"], params)
    raise ValueError(method)
