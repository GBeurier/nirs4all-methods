"""Qualify Core WASM pipelines against independent NumPy, SciPy and sklearn operations."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge
from threadpoolctl import threadpool_limits

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    write_json,
)

DRIVER = Path(__file__).with_name("run_pipeline_qualification.mjs")
REPLAY = Path(__file__).with_name("replay_pipeline_archive.mjs")
TOLERANCE = 1e-8
CENTERED = {"center_x": True, "center_y": True, "scale_x": False, "scale_y": False}
RIDGE = {
    "class": "n4m:models.regularized.ridge",
    "params": {"alpha": 0.125, "center_x": True, "center_y": True, "scale_x": False},
}


@dataclass(frozen=True)
class Profile:
    method: str
    label: str
    steps: list[dict]
    reference: str
    control: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    transform: bool = False


def snv(values):
    return (values - values.mean(axis=1, keepdims=True)) / values.std(
        axis=1, keepdims=True
    )


def pcr(x, y, query):
    pca = PCA(n_components=3, svd_solver="full")
    scores = pca.fit_transform(x)
    return LinearRegression().fit(scores, y).predict(pca.transform(query))


def profiles():
    pls = {
        "class": "n4m:models.pls.pls_regression",
        "params": {"solver": "nipals", "n_components": 3, **CENTERED},
    }
    yield Profile(
        "models.pls.pls_regression",
        "nipals",
        [pls],
        "sklearn.cross_decomposition.PLSRegression",
        lambda x, y, query: (
            PLSRegression(n_components=3, scale=False, tol=1e-13)
            .fit(x, y)
            .predict(query)
        ),
    )
    yield Profile(
        "models.pls.pls_regression",
        "snv-nipals",
        [{"class": "n4m:preprocessing.scatter.snv", "params": {"ddof": 0}}, pls],
        "sklearn.cross_decomposition.PLSRegression",
        lambda x, y, query: (
            PLSRegression(n_components=3, scale=False, tol=1e-13)
            .fit(snv(x), y)
            .predict(snv(query))
        ),
    )
    yield Profile(
        "models.pls.pcr",
        "full-svd",
        [{"class": "n4m:models.pls.pcr", "params": {"n_components": 3, **CENTERED}}],
        "sklearn.decomposition.PCA+LinearRegression",
        pcr,
    )
    yield Profile(
        "models.regularized.ridge",
        "centered-ridge",
        [
            {
                "class": "n4m:models.regularized.ridge",
                "params": {
                    "alpha": 0.125,
                    "center_x": True,
                    "center_y": True,
                    "scale_x": False,
                },
            }
        ],
        "sklearn.linear_model.Ridge",
        lambda x, y, query: Ridge(alpha=0.125, solver="svd").fit(x, y).predict(query),
    )
    yield Profile(
        "preprocessing.scatter.snv",
        "population",
        [{"class": "n4m:preprocessing.scatter.snv", "params": {"ddof": 0}}],
        "numpy.population_snv",
        lambda _x, _y, query: snv(query),
        True,
    )
    yield Profile(
        "preprocessing.scaling.standard_scale",
        "calibration-population",
        [
            {
                "class": "n4m:preprocessing.scaling.standard_scale",
                "params": {"with_mean": True, "with_std": True, "ddof": 0},
            }
        ],
        "numpy.calibration_standard_scale",
        lambda x, _y, query: (query - x.mean(axis=0)) / x.std(axis=0),
        True,
    )
    yield Profile(
        "preprocessing.scaling.row_l2_normalize",
        "row-norm",
        [{"class": "n4m:preprocessing.scaling.row_l2_normalize"}],
        "numpy.linalg.norm",
        lambda _x, _y, query: query / np.linalg.norm(query, axis=1, keepdims=True),
        True,
    )
    sg = {
        "window_length": 7,
        "polyorder": 2,
        "deriv": 1,
        "delta": 2.0,
        "mode": "interp",
    }
    yield Profile(
        "preprocessing.derivatives.savitzky_golay",
        "derivative-interp",
        [{"class": "n4m:preprocessing.derivatives.savitzky_golay", "params": sg}],
        "scipy.signal.savgol_filter",
        lambda _x, _y, query: savgol_filter(query, axis=1, **sg),
        True,
    )
    gaussian = {"sigma": 1.25, "order": 0, "mode": "reflect", "truncate": 3.0}
    yield Profile(
        "preprocessing.smoothing.gaussian",
        "reflect",
        [{"class": "n4m:preprocessing.smoothing.gaussian", "params": gaussian}],
        "scipy.ndimage.gaussian_filter1d",
        lambda _x, _y, query: gaussian_filter1d(query, axis=1, **gaussian),
        True,
    )


def stimulus(rows, width, seed):
    rng = np.random.default_rng(seed)
    axis = 1100.0 + 2.0 * np.arange(width)
    names = [f"nm-{value:g}" for value in axis]
    x = rng.normal(size=(rows + 9, width)) * 0.3 + 0.45
    t = np.linspace(-1, 1, width)
    x += rng.normal(size=(len(x), 1)) * t + rng.normal(size=(len(x), 1)) * t**2
    y = 0.7 * x[:, 1] - 0.4 * x[:, 2] + rng.normal(size=len(x)) * 0.02
    return {
        label: {
            "sample_ids": [f"{label}:{seed}:{i}" for i in range(len(x[span]))],
            "feature_names": names,
            "axis": axis.tolist(),
            "axis_unit": "nm",
            "x": x[span].tolist(),
            "y": y[span].tolist(),
        }
        for label, span in (("fit", slice(None, rows)), ("evaluate", slice(rows, None)))
    }


def reference_run(profile, inputs):
    fit, evaluate = inputs["fit"], inputs["evaluate"]
    values = np.asarray(
        profile.control(
            np.asarray(fit["x"]), np.asarray(fit["y"]), np.asarray(evaluate["x"])
        )
    )
    output = {
        "name": "spectra" if profile.transform else "prediction",
        "sample_ids": evaluate["sample_ids"],
    }
    if profile.transform:
        output.update(
            axis=evaluate["axis"],
            axis_unit=evaluate["axis_unit"],
            shape=list(values.shape),
        )
    output["values"] = values.tolist()
    return {
        "id": "python-reference",
        "role": "reference",
        "mode": "in-n4a",
        "recipe": {
            "language": "Python",
            "pipeline": [
                {
                    "id": "reference",
                    "operator": profile.reference,
                    "profile": profile.label,
                    "tested_steps": profile.steps,
                },
            ],
        },
        "runtime": {
            "sdk": "Independent scientific reference",
            "numpy": version("numpy"),
            "scipy": version("scipy"),
            "scikit_learn": version("scikit-learn"),
            "entrypoint": profile.reference,
        },
        "outputs": [output],
    }


def compare(native, control, transform):
    a, b = (np.asarray(run["outputs"][0]["values"]) for run in (native, control))
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid output matrix")
    difference = float(np.max(np.abs(a - b)))
    if difference > TOLERANCE:
        raise ValueError(
            f"{native['recipe']}: output delta {difference:.8g} exceeds {TOLERANCE}"
        )
    return (
        {"max_abs_error": difference, "rtol": 0, "atol": TOLERANCE, "status": "pass"}
        if transform
        else {
            "metric": "max_abs",
            "value": difference,
            "max_absolute_difference": difference,
            "tolerance": TOLERANCE,
            "status": "pass",
        }
    )


def prediction_preview(method, cases):
    scenarios, paths = [], []
    for case in cases:
        observed, control = case["runs"]
        (comparison,) = case["comparisons"]
        identifier = case["id"]
        scenarios.append(
            {
                "id": identifier,
                "label": identifier,
                "comparisonProtocol": "core-wasm-sdk-prediction-v1",
                "basisNote": "Core and the independent reference fit the same calibration rows and predict the same held-out rows.",
                "native": {
                    "referenceCheck": "pass",
                    "referenceDelta": {
                        "metric": "Maximum absolute error",
                        "value": comparison["value"],
                        "tolerance": TOLERANCE,
                    },
                },
                "reference": {},
                "libraries": [],
                "variants": [],
            }
        )
        paths.append(
            {
                "id": identifier,
                "label": identifier,
                "kind": "prediction",
                "language": "JavaScript",
                "native": f"{method}/{identifier}/{observed['id']}.n4a",
                "reference": f"{method}/{identifier}/{control['id']}.n4a",
                "comparison": comparison,
                "tolerance": TOLERANCE,
            }
        )
    return {"name": method, "scenarios": scenarios, "cases": paths}


def run(options):
    command = [
        options.node,
        str(DRIVER),
        "--core-sdk",
        str(options.core_sdk),
        "--methods-sdk",
        str(options.methods_sdk),
    ]
    options.out.mkdir(parents=True, exist_ok=False)
    grouped = defaultdict(list)
    with TemporaryDirectory() as work, threadpool_limits(limits=1):
        for profile in profiles():
            for rows, width, seed in ((47, 12, 971), (24, 35, 973)):
                identifier = f"wasm-core-{profile.label}-{rows}x{width}-v1"
                dataset = stimulus(rows, width, seed)
                dataset_path, plan_path = (
                    Path(work) / filename for filename in ("dataset.json", "plan.json")
                )
                write_json(dataset_path, dataset)
                write_json(
                    plan_path,
                    [
                        {
                            "id": "javascript-binding",
                            "role": "binding",
                            "recipe": {
                                "language": "JavaScript",
                                "pipeline": [*profile.steps, RIDGE]
                                if profile.transform
                                else profile.steps,
                            },
                        }
                    ],
                )
                observed = json.loads(
                    subprocess.check_output(
                        [
                            *command,
                            "--plan",
                            str(plan_path),
                            "--dataset",
                            str(dataset_path),
                            "--method",
                            profile.method,
                            "--scenario",
                            identifier,
                            "--operation",
                            "transform" if profile.transform else "predict",
                        ],
                        text=True,
                    )
                )
                case = observed["cases"][0]
                control = reference_run(profile, dataset)
                case["comparisons"] = [
                    compare(case["runs"][0], control, profile.transform)
                ]
                case["runs"].append(control)
                grouped[(profile.method, profile.transform)].append(case)
    preview, receipts = {}, []
    for (method, transform), cases in grouped.items():
        root = options.out / ("transforms" if transform else "predictions")
        root.mkdir(exist_ok=True)
        collect(
            {"method_id": method, "cases": cases},
            "reference",
            root / method,
            options.core_sdk,
            options.node,
            language_nodes={"JavaScript": "0"},
        )
        if not transform:
            preview[method] = prediction_preview(method, cases)
        for case in cases:
            directory = root / method / case["id"]
            receipt = replay(
                options,
                directory / "javascript-binding.n4a",
                directory / "python-reference.n4a",
            )
            receipts.append(receipt)
    write_json(options.out / "predictions/index.json", preview)
    write_json(options.out / "replay.json", receipts)


def replay(options, archive, reference):
    saved = read_archive(archive, options.core_sdk, options.node)
    # Independent reference execution is selected from the named, closed qualification profile.
    control = read_archive(reference, options.core_sdk, options.node)
    (step,) = control["recipe"]["pipeline"]
    profile = next(
        p
        for p in profiles()
        if (p.method, p.label) == (saved["run"]["method"], step["profile"])
    )
    if (
        reference_run(profile, control["dataset"])["outputs"]
        != control["result"]["outputs"]
    ):
        raise ValueError(
            f"{reference}: regenerated independent reference differs from the archive"
        )
    result = json.loads(
        subprocess.check_output(
            [
                options.node,
                str(REPLAY),
                "--core-sdk",
                str(options.core_sdk),
                "--methods-sdk",
                str(options.methods_sdk),
                "--archive",
                str(archive),
                "--reference",
                str(reference),
                "--tolerance",
                str(TOLERANCE),
                "--operation",
                "transform" if profile.transform else "predict",
            ],
            text=True,
        )
    )
    if result["comparisons"][0]["maxAbsoluteDifference"] != 0:
        raise ValueError(f"{archive}: replay differs from saved WASM observations")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--methods-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    run(parser.parse_args())
