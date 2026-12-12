"""Measure calibration sample exclusion by stable identity through the Python SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import warnings
from collections.abc import Iterator
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import n4m.outlier_detection as native_filters
import numpy as np
from n4m.roles import (
    HighLeverageFilter,
    SpectralQualityFilter,
    XOutlierFilter,
    YOutlierFilter,
)
from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.filters.base import SampleFilter
from scipy.stats import chi2, median_abs_deviation

from benchmarks.cross_binding.pipeline_qualification import (
    SDK_ENGINE,
    collect,
    compare_retention,
    read_archive,
    run_sdk_strict,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.run_transform_qualification import runtime_versions
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.cross_binding.spectral_live_evidence import (
    SPECTRAL_QUALITY_REFERENCE,
    spectral_quality_mask,
)

PROFILE = "python-sdk-calibration-exclusion-v1"
CAPTURE = "qualification_capture_retained_samples"
ROLES = {
    cls._method_id: cls
    for cls in (
        HighLeverageFilter,
        SpectralQualityFilter,
        XOutlierFilter,
        YOutlierFilter,
    )
}
OPERATORS = {key: f"n4m.roles.{cls.__name__}" for key, cls in ROLES.items()}
OPERATORS["filters.composite"] = "n4m.outlier_detection.CompositeFilter"
REFERENCES = {
    "filters.y_outlier": "NumPy quantile/standard deviation and SciPy median_abs_deviation",
    "filters.x_outlier": (
        "NumPy SVD principal component scores and sample covariance with SciPy chi-square "
        "quantiles (R prcomp, stats::mahalanobis and qchisq convention)"
    ),
    "filters.high_leverage": "NumPy SVD leverage",
    "filters.spectral_quality": SPECTRAL_QUALITY_REFERENCE,
    "filters.composite": "NumPy SVD leverage, spectral quality and Boolean masks",
}


def leverage_mask(x: np.ndarray, params: dict) -> np.ndarray:
    """Hat-matrix diagonal on the leading left singular vectors (textbook, no native ridge)."""
    centered = x - x.mean(axis=0) if params["center"] else x
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    rank = int(np.sum(singular > singular[0] * max(x.shape) * np.finfo(float).eps))
    count = min(params["n_components"] or rank, rank)
    scores = (u[:, :count] ** 2).sum(axis=1)
    cutoff = params["absolute_threshold"]
    return scores <= (2.0 * scores.mean() if cutoff is None else cutoff)


def mahalanobis_reference_mask(x: np.ndarray, params: dict) -> np.ndarray:
    """R ``prcomp`` + ``stats::mahalanobis`` + ``qchisq`` convention, in NumPy/SciPy.

    The documented contract (docs/methods/filter_x_outlier.md): with
    ``c = n_components or 20`` and ``k = min(c, max(2, n // 3))``, an X with
    more than ``k`` columns is replaced by its first ``k`` principal component
    scores (centred, unscaled: ``prcomp(x, center = TRUE, scale. = FALSE)``,
    here a NumPy SVD). Distances use the sample covariance (ddof 1) of those
    scores without the native ridge, and the default cutoff is
    ``qchisq(0.975, d)`` at the dimension ``d`` used.
    """
    count = min(params.get("n_components") or 20, max(2, len(x) // 3))
    data = x
    if count < x.shape[1]:
        centered = x - x.mean(axis=0)
        u, singular, _ = np.linalg.svd(centered, full_matrices=False)
        data = u[:, :count] * singular[:count]
    deviation = data - data.mean(axis=0)
    covariance = np.atleast_2d(np.cov(data, rowvar=False, ddof=1))
    scores = np.einsum("ni,ij,nj->n", deviation, np.linalg.inv(covariance), deviation)
    threshold = params.get("threshold")
    cutoff = chi2.ppf(0.975, data.shape[1]) if threshold is None else threshold**2
    return scores <= cutoff


def reference_mask(
    method: str, x: np.ndarray, y: np.ndarray, params: dict
) -> np.ndarray:
    if method == "filters.y_outlier":
        y = y.ravel()
        factor = params["threshold"]
        strategy = params["method"]
        if strategy == "iqr":
            lo, hi = np.quantile(y, [0.25, 0.75])
            low, high = np.array([lo, hi]) + factor * (hi - lo) * np.array([-1, 1])
        elif strategy == "zscore":
            low, high = y.mean() + factor * y.std() * np.array([-1, 1])
        elif strategy == "mad":
            low, high = np.median(y) + factor * 1.4826 * median_abs_deviation(
                y
            ) * np.array([-1, 1])
        else:
            low, high = np.percentile(
                y, [params["lower_percentile"], params["upper_percentile"]]
            )
        return (y >= low) & (y <= high)
    if method == "filters.x_outlier":
        centered = x - x.mean(axis=0)
        if params["method"] == "mahalanobis":
            return mahalanobis_reference_mask(x, params)
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        count = params["n_components"]
        scores = centered @ vt[:count].T
        if params["method"] == "pca_residual":
            statistic = ((centered - scores @ vt[:count]) ** 2).sum(axis=1)
        else:
            statistic = ((scores**2) / (singular[:count] ** 2 / (len(x) - 1))).sum(
                axis=1
            )
        return statistic <= np.quantile(statistic, 0.95)
    if method == "filters.high_leverage":
        return leverage_mask(x, params)
    if method == "filters.spectral_quality":
        return spectral_quality_mask(x, params)
    if method == "filters.composite":
        leverage = leverage_mask(x, params["leverage"])
        quality = spectral_quality_mask(x, params["quality"])
        return leverage & quality if params["mode"] == "any" else leverage | quality
    raise ValueError(f"Unknown independent filter {method}")


class IndependentSampleFilter(SampleFilter):
    """Run the independent fit-and-apply reference on the SDK calibration cohort."""

    def __init__(self, method: str, params: dict):
        super().__init__()
        self.method = method
        self.params = params

    def get_mask(self, X, y=None) -> np.ndarray:
        return reference_mask(
            self.method, X.astype(np.float64), y.astype(np.float64), self.params
        )


class CompositeSampleFilter(SampleFilter):
    """Adapt the public Methods composite fit/apply interface to the SDK filter protocol."""

    def __init__(self, params: dict):
        super().__init__()
        self.params = params

    def fit(self, X, y=None):
        self.filter_ = native_filters.CompositeFilter(
            self.params["mode"],
            [
                native_filters.HighLeverageFilter(**self.params["leverage"]),
                native_filters.SpectralQualityFilter(**self.params["quality"]),
            ],
        ).fit(X)
        return self

    def get_mask(self, X, y=None) -> np.ndarray:
        mask, stats = self.filter_.apply(X)
        mask = mask.astype(bool)
        if (stats.n_samples, stats.n_kept, stats.n_excluded) != (
            len(mask),
            mask.sum(),
            (~mask).sum(),
        ):
            raise ValueError("Methods returned inconsistent composite statistics")
        return mask


class CppSampleFilter(SampleFilter):
    """Run the standalone C ABI filter on the SDK calibration partition."""

    def __init__(self, method: str, params: dict, runner: dict, input_sha256: str, target_sha256: str | None = None):
        super().__init__()
        self.method = method
        self.params = params
        self.runner = runner
        self.input_sha256 = input_sha256
        self.target_sha256 = target_sha256

    def fit(self, X, y=None):
        self.check_calibration(X, y)
        self.calibration_ = X
        self.targets_ = y if self.target_sha256 is not None else None
        return self

    def check_calibration(self, X, y):
        if calibration_sha256(X) != self.input_sha256:
            raise ValueError("The SDK supplied a different filter calibration matrix")
        if self.target_sha256 is not None and (y is None or calibration_sha256(y) != self.target_sha256):
            raise ValueError("The SDK supplied a different filter calibration target")

    @staticmethod
    def probe_params(method: str, parameters: dict) -> dict:
        if method != "filters.composite":
            return {key: value for key, value in parameters.items() if value is not None}
        mode, leverage, quality = (parameters[key] for key in ("mode", "leverage", "quality"))
        quality_keys = ("max_nan_ratio", "max_zero_ratio", "min_variance", "min_value", "max_value")
        threshold = leverage.get("absolute_threshold")
        if (set(parameters) != {"mode", "leverage", "quality"} or threshold is None
                or leverage != {"method": "hat", "n_components": 0, "center": True,
                                "absolute_threshold": threshold}
                or set(quality) != set(quality_keys)):
            raise ValueError("The C++ probe requires the qualified two-filter composite configuration")
        return {"mode": mode, "absolute_threshold": threshold, **quality}

    def get_mask(self, X, y=None) -> np.ndarray:
        self.check_calibration(X, y)
        probe = self.runner
        mask, _ = probe_transform(
            Path(probe["executable"]), Path(probe["library"]), probe["revision"], probe["version"],
            self.method, self.probe_params(self.method, self.params), self.calibration_, X, self.targets_, None, False,
            evaluation_target=y if self.target_sha256 is not None else None, threads=probe.get("threads", 1),
            operator_trials=probe.get("operator_trials", 0),
            operator_measurements=probe.get("operator_measurements"),
        )
        if mask.shape != (len(X), 1) or not np.isin(mask, [0, 1]).all():
            raise ValueError("The C++ probe returned an invalid filter keep mask")
        return mask[:, 0].astype(bool)


def calibration_sha256(values) -> str:
    return hashlib.sha256(np.ascontiguousarray(values, dtype="<f8").tobytes()).hexdigest()


@register_controller
class CaptureRetention(OperatorController):
    captured: dict | None = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        type(self).captured = {}
        for role, partition in (("fit", "train"), ("evaluate", "test")):
            selector = context.with_partition(partition).selector
            ids = dataset.metadata(
                selector, columns=["sample_id"], include_augmented=False
            )["sample_id"].to_list()
            type(self).captured[role] = (
                ids,
                dataset.x(selector, include_augmented=False),
            )
        return context, None


def sdk_filter(
    scenario: str, inputs: dict, recipe: dict, *, native_runner: dict | None = None,
) -> tuple[dict, dict, float]:
    step, observer = recipe["pipeline"]
    method, params = step["method"], step["params"]
    if native_runner:
        if method not in OPERATORS or step["operand"] != "binding":
            raise ValueError(f"{scenario}: the C++ probe requires a calibrated Methods filter route")
        fit = inputs["fit"]
        operator = CppSampleFilter(
            method, params, native_runner, calibration_sha256(fit["x"]),
            calibration_sha256(fit["y"]) if method == "filters.y_outlier" else None,
        )
    elif step["operand"] == "reference":
        operator = IndependentSampleFilter(method, params)
    elif method == "filters.composite":
        operator = CompositeSampleFilter(params)
    else:
        operator = ROLES[method](**params)

    dataset = SpectroDataset(scenario)
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        data = inputs[role]
        dataset.add_samples(
            np.asarray(data["x"], dtype=np.float32), indexes={"partition": partition}
        )
        dataset.add_targets(np.asarray(data["y"], dtype=np.float32))
        dataset.add_metadata(np.array(data["sample_ids"])[:, None], ["sample_id"])

    CaptureRetention.captured = None
    with (
        TemporaryDirectory() as workspace,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(workspace) / "pipeline.json"
        execution = write_sdk_pipeline(path, [{"exclude": operator}, {observer["operator"]: True}])
        started = perf_counter()
        _, receipt = run_sdk_strict(
            str(path),
            dataset,
            engine=recipe.get("engine", SDK_ENGINE),
            workspace_path=workspace,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed_ms = (perf_counter() - started) * 1000
    captured = CaptureRetention.captured
    if any(warning.category.__name__ == "LegacyEngineUsageWarning" for warning in caught) or captured is None:
        raise RuntimeError(
            f"{scenario}: the SDK did not run the calibration exclusion recipe"
        )
    retained_ids, retained_rows = captured["fit"]
    candidate_ids = inputs["fit"]["sample_ids"]
    retained = set(retained_ids)
    mask = [identifier in retained for identifier in candidate_ids]
    expected_ids = [
        identifier for identifier, keep in zip(candidate_ids, mask, strict=True) if keep
    ]
    if retained_ids != expected_ids or not 0 < len(retained_ids) < len(candidate_ids):
        raise ValueError(
            f"{scenario}: expected a nontrivial, ordered calibration keep mask"
        )
    if not np.array_equal(
        retained_rows,
        np.asarray(inputs["fit"]["x"], dtype=np.float32)[mask],
        equal_nan=True,
    ):
        raise ValueError(
            f"{scenario}: SDK exclusion changed or misaligned retained features"
        )
    evaluate_ids, evaluate_rows = captured["evaluate"]
    if evaluate_ids != inputs["evaluate"]["sample_ids"] or not np.array_equal(
        evaluate_rows, inputs["evaluate"]["x"]
    ):
        raise ValueError(
            f"{scenario}: SDK exclusion changed the declared test partition"
        )
    return (
        {
            "name": "calibration-keep-mask",
            "input_partition": "fit",
            "sample_ids": candidate_ids,
            "values": mask,
            "retained_ids": retained_ids,
        },
        {**receipt, "sdk_execution": execution},
        elapsed_ms,
    )


def filter_cases(method: str) -> Iterator[tuple[str, np.ndarray, np.ndarray, dict]]:
    quality = {
        "max_nan_ratio": 0.25,
        "max_zero_ratio": 0.5,
        "min_variance": 0.02,
        "min_value": -1,
        "max_value": 3,
    }
    for seed, n, p in ((112, 47, 5), (218, 29, 8)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, p)) * np.linspace(0.5, 2.0, p)
        x[-2:] *= 6
        y = np.r_[rng.lognormal(mean=1.2, sigma=0.6, size=n - 2), 0.08, 60]
        if method == "filters.y_outlier":
            for strategy in ("iqr", "zscore", "percentile", "mad"):
                yield (
                    f"{strategy}-{seed}",
                    x,
                    y,
                    {
                        "method": strategy,
                        "threshold": 1.5,
                        "lower_percentile": 10,
                        "upper_percentile": 85,
                    },
                )
        elif method == "filters.x_outlier":
            for strategy in ("mahalanobis", "pca_residual", "pca_leverage"):
                params = {"method": strategy, "n_components": 2}
                if strategy == "mahalanobis":
                    params = {"method": strategy}
                yield f"{strategy}-{seed}", x, y, params
            # Three components of five or eight columns: the PCA-score path.
            yield f"mahalanobis-pca3-{seed}", x, y, {"method": "mahalanobis", "n_components": 3}
        elif method == "filters.high_leverage":
            for strategy, components, center, cutoff in (
                ("hat", 0, True, None),
                ("hat", 0, False, 0.3),
                ("pca", 2, True, 0.2),
            ):
                yield (
                    f"{strategy}-center{int(center)}-{seed}",
                    x,
                    y,
                    {
                        "method": strategy,
                        "n_components": components,
                        "center": center,
                        "absolute_threshold": cutoff,
                    },
                )
        elif method == "filters.spectral_quality":
            spectra = np.tile(np.linspace(0.5, 1.5, p), (9, 1))
            spectra[1, 0] = np.nan
            spectra[2, : p // 2] = np.nan
            spectra[3, : p // 2] = 0
            spectra[4, : p // 2 + 1] = 0
            spectra[5] = 1
            spectra[6, 0] = -2
            spectra[7, -1] = 4
            yield f"quality-checks-{p}", spectra, y[: len(spectra)], quality
        elif method == "filters.composite":
            spectra = rng.normal(loc=1, scale=0.3, size=(n, p))
            spectra[-4] = 0
            spectra[-3] = 1
            spectra[-2] = 2.9
            spectra[-1] = 6.0
            cfg = {
                "method": "hat",
                "n_components": 0,
                "center": True,
                "absolute_threshold": 0.3,
            }
            for mode in ("any", "all"):
                yield (
                    f"exclude-{mode}-{seed}",
                    spectra,
                    y,
                    {"mode": mode, "leverage": cfg, "quality": quality},
                )


def experiment(method: str, library: Path) -> dict:
    native_runtime, sdk_runtime = runtime_versions(library)
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    rows = []
    for identifier, x, y, params in filter_cases(method):
        fit_matrix = x.astype(np.float32)
        inputs = {
            "fit": {
                "x": [
                    [float(v) if not np.isnan(v) else None for v in row]
                    for row in fit_matrix
                ],
                "y": y.astype(np.float32).reshape(-1, 1).tolist(),
                "sample_ids": [f"calibration-{17 + i * 31}" for i in range(len(x))],
            },
            "evaluate": {
                "x": np.vstack(
                    [np.zeros(x.shape[1]), np.full(x.shape[1], 500)]
                ).tolist(),
                "y": [[-100], [1000]],
                "sample_ids": ["retained-17", "retained-61"],
            },
        }
        runs = []
        for role, operator, runtime in (
            ("binding", OPERATORS[method], {**sdk_runtime, **native_runtime}),
            (
                "reference",
                REFERENCES[method],
                {
                    **sdk_runtime,
                    "reference_versions": {
                        "numpy": version("numpy"),
                        "scipy": version("scipy"),
                    },
                },
            ),
        ):
            recipe = {
                "language": "python",
                "profile": PROFILE,
                "pipeline": [
                    {
                        "id": "test",
                        "kind": "exclude",
                        "method": method,
                        "operator": operator,
                        "operand": role,
                        "params": params,
                    },
                    {"id": "observe", "kind": "filter_observer", "operator": CAPTURE},
                ],
            }
            output, receipt, elapsed_ms = sdk_filter(identifier, inputs, recipe)
            runs.append(
                {
                    "role": role,
                    "mode": "in-n4a",
                    "recipe": recipe,
                    "outputs": [output],
                    "runtime": {
                        **runtime,
                        "engine_receipt": receipt,
                        "execution_engine": receipt["engine"],
                        "elapsed_ms": elapsed_ms,
                        "timing_scope": "Full Python SDK calibration exclusion and retained-ID capture",
                    },
                }
            )
        result = compare_retention(*(run["outputs"][0] for run in runs))
        rows.append(
            {"id": identifier, "inputs": inputs, "runs": runs, "comparisons": [result]}
        )
    return {"method_id": method, "cases": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=sorted(OPERATORS))
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            archived = read_archive(archive, args.core_sdk, args.node)
            recipe = archived["recipe"]
            if recipe.get("profile") != PROFILE:
                raise ValueError("Unsupported filter qualification recipe")
            fresh, _, _ = sdk_filter(
                archived["run"]["scenario"], archived["dataset"], recipe
            )
            report.append(
                {
                    "archive": str(archive),
                    "exact_replay": [fresh] == archived["result"]["outputs"],
                }
            )
        print(json.dumps(report, indent=2))
        return int(not all(item["exact_replay"] for item in report))
    if args.out is None or args.method is None:
        parser.error("--method and --out are required for new experiments")
    results = experiment(args.method, Path(os.environ["N4M_LIB_PATH"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    collect(results, "test", args.out, args.core_sdk, args.node)
    return int(any(not row["comparisons"][0]["passed"] for row in results["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
