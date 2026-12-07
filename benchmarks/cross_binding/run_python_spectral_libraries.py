# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run and seal compatible NumPy and SciPy alternatives on spectral SDK cases."""

from __future__ import annotations

import argparse
import subprocess
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding import run_transform_qualification as sdk
from benchmarks.cross_binding.pipeline_qualification import read_archive
from benchmarks.cross_binding.run_r_external_transforms import packaged_yaml
from benchmarks.cross_binding.spectral_library_intake import stage_libraries

BASELINE = "preprocessing.scaling.baseline"
NORMALIZE = "preprocessing.scaling.normalize"
SVD = "preprocessing.feature_selection.flexible_svd"
AREA = "preprocessing.scatter.area_normalization"
MSC = ("preprocessing.scatter.localized_msc", "preprocessing.scatter.piecewise_msc")
METHODS = (BASELINE, NORMALIZE, SVD, AREA, *MSC)
ROUTE = "python-sdk-spectral-library"
VERSION_KEYS = ("python", "numpy", "scipy", "scikit_learn", "sdk_version", "sdk_git_commit")


class NumpyCenter(TransformerMixin, BaseEstimator):
    """Subtract the calibration feature means from unseen rows."""

    def fit(self, X, y=None):
        self.mean_ = np.mean(X, axis=0)
        return self

    def transform(self, X):
        return X - self.mean_


class NumpyMinMax(TransformerMixin, BaseEstimator):
    """Map the fitted extrema to the requested range and retain constant bands."""

    def __init__(self, feature_range):
        self.feature_range = feature_range

    def fit(self, X, y=None):
        self.minimum_ = np.min(X, axis=0)
        self.span_ = np.ptp(X, axis=0)
        self.span_[self.span_ < 10 * np.finfo(X.dtype).eps] = 1.0
        return self

    def transform(self, X):
        low, high = self.feature_range
        return low + (high - low) * (X - self.minimum_) / self.span_


class ScipyDenseSVD(TransformerMixin, BaseEstimator):
    """Project onto the leading right singular vectors of uncentered calibration spectra."""

    def __init__(self, n_components):
        self.n_components = n_components

    def fit(self, X, y=None):
        self.components_ = svd(X, full_matrices=False)[2][: self.n_components]
        return self

    def transform(self, X):
        return X @ self.components_.T


def numpy_trapezoid_normalize(X):
    area = np.trapezoid(X, axis=1)
    return X / np.where(np.abs(area) < 1e-10, 1, area)[:, None]


def windowed_msc(**params):
    return sdk.WindowedMSCReference(**params, use_numpy=True)


FACTORIES = {
    "numpy.mean": NumpyCenter,
    "numpy.min + numpy.ptp": NumpyMinMax,
    "scipy.linalg.svd": ScipyDenseSVD,
    "numpy.linalg.lstsq": windowed_msc,
    "numpy.trapezoid": lambda: FunctionTransformer(numpy_trapezoid_normalize),
}


def alternative_recipe(reference: dict, binding: dict) -> dict | None:
    """Select an alternative only for the operation and settings it implements."""
    method = reference["run"]["method"]
    recipe = reference["recipe"]
    tested, observer = recipe["pipeline"]
    native = binding["recipe"]["pipeline"][0]["params"]
    operator, params = tested["operator"], tested["params"]
    if method == BASELINE and operator == "sklearn.preprocessing.StandardScaler" and params == {"with_std": False}:
        symbol, options = "numpy.mean", {}
    elif method == NORMALIZE:
        bounds = [native["feature_min"], native["feature_max"]]
        if bounds == [-1, 1] and operator == "numpy.linalg.norm" and not params:
            # The signed L2 case already uses the NumPy reference.
            return None
        if operator != "sklearn.preprocessing.MinMaxScaler" or bounds == [-1, 1] or params != {"feature_range": bounds}:
            raise ValueError("Min/max normalization requires the same fit and output range")
        symbol, options = "numpy.min + numpy.ptp", params
    elif method == SVD and operator == "sklearn.decomposition.TruncatedSVD":
        if recipe.get("compute_dtype") != "float64" or int(params["n_components"]) != native["n_components"]:
            raise ValueError("SVD requires binary64 and the same retained dimension")
        symbol, options = "scipy.linalg.svd", {"n_components": native["n_components"]}
    elif method in MSC and operator == "scipy.linalg.lstsq (windowed MSC)":
        if params != {"window_size": native["window_size"], "localized": method == MSC[0]}:
            raise ValueError("Windowed MSC reference and native fit windows differ")
        symbol, options = "numpy.linalg.lstsq", params
    elif method == AREA:
        if native["method"] != "trapz":
            return None
        if operator != "scipy.integrate.trapezoid" or params != {"method": "trapz"}:
            raise ValueError("Trapezoid normalization requires the same rule and unit spacing")
        symbol, options = "numpy.trapezoid", {}
    else:
        raise ValueError(f"{method}: reference {operator!r} has no declared alternative")
    return {**recipe, "pipeline": [{**tested, "operator": symbol, "params": options}, observer]}


def execute(identifier: str, dataset: dict, recipe: dict) -> tuple[dict, dict]:
    def factory(symbol, params):
        return FACTORIES[symbol](**params)

    _, runtime = sdk.runtime_versions(Path(sdk.library_path()).resolve())
    with threadpool_limits(limits=1):
        output, route, elapsed = sdk.sdk_transform(identifier, dataset, recipe, estimator_factory=factory)
    versions = {"scipy": version("scipy"), "scikit_learn": version("scikit-learn")}
    return output, sdk.sdk_run_runtime({**runtime, **versions}, route, elapsed)


def measure(reference: dict, binding: dict, dataset: dict, tolerance: float) -> tuple[dict, dict] | None:
    recipe = alternative_recipe(reference, binding)
    if recipe is None:
        return None
    identifier = reference["run"]["scenario"]
    output, runtime = execute(identifier, dataset, recipe)
    (expected,) = reference["result"]["outputs"]
    if any(output[field] != expected[field] for field in ("name", "sample_ids", "axis", "axis_unit", "shape", "dtype")):
        raise ValueError(f"{identifier}: incompatible spectral output")
    delta = float(np.max(np.abs(np.asarray(output["values"]) - expected["values"])))
    runtime["input_archive_sha256"] = reference["sha256"]
    runtime["driver_sha256"] = sha256(Path(__file__).read_bytes()).hexdigest()
    run = {"id": ROUTE, "role": "third_party", "mode": "in-n4a", "recipe": recipe, "outputs": [output], "runtime": runtime}
    return run, {"left": ROUTE, "right": "python-reference", "metric": "elementwise_allclose",
                 "atol": tolerance, "rtol": 0, "max_abs_error": delta, "status": "pass" if delta <= tolerance else "fail"}


def verify_archive(observed: dict, reference: dict, binding: dict) -> None:
    run = observed["run"]
    runtime = run["runtime"]
    if (observed["recipe"] != alternative_recipe(reference, binding)
            or runtime.get("input_archive_sha256") != reference["sha256"]
            or runtime.get("entrypoint") != "nirs4all.run"
            or runtime.get("engine") != "legacy"
            or not runtime.get("driver_sha256")
            or any(not runtime.get(key) for key in VERSION_KEYS if key != "sdk_git_commit")):
        raise ValueError("The Python alternative does not identify a matched SDK run")


def replay(archive: Path, core: Path, node: str) -> None:
    record = read_archive(archive, core, node)
    run = record["run"]
    if run["runtime"].get("driver_sha256") != sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError(f"{archive}: replay requires the recorded driver")
    output, runtime = execute(run["scenario"], record["dataset"], record["recipe"])
    if ([output] != record["result"]["outputs"]
            or any(runtime.get(key) != run["runtime"].get(key) for key in VERSION_KEYS)):
        raise ValueError(f"{archive}: replay differs from the saved runtime or spectra")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, required=True)
    parser.add_argument("--node", default="node")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    core = args.preview / "runtime/core/src/index.js"
    with packaged_yaml(args.preview):
        if args.out:
            def cold_replay(path: Path) -> None:
                subprocess.run([sys.executable, "-m", __spec__.name, "--preview", str(args.preview),
                                "--node", args.node, "--replay", str(path)], check=True)

            stage_libraries(args.preview, args.out, core, args.node, METHODS, "transform", measure, cold_replay)
        else:
            for path in args.replay:
                replay(path, core, args.node)


if __name__ == "__main__":
    main()
