"""Measure supervised Methods selectors and live references through the Python SDK."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import warnings
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nirs4all
import numpy as np
from n4m import roles
from n4m.feature_selection import Selector
from n4m.roles._base import NativeSelector
from nirs4all.controllers.controller import OperatorController
from nirs4all.controllers.registry import register_controller
from nirs4all.data.dataset import SpectroDataset
from scipy.stats import pearsonr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    compare_selection,
    read_archive,
)
from benchmarks.cross_binding.qualify_registry_selectors import Case, cases
from benchmarks.cross_binding.run_transform_qualification import runtime_versions
from benchmarks.cross_binding.selector_library_evidence import ALTERNATIVES
from benchmarks.cross_binding.spectral_estimator_probe import probe_transform
from benchmarks.parity_timing import registry

UNIT = "cm-1"
CAPTURE = "qualification_capture_selection"
PROFILE = "python-sdk-supervised-selection-v1"
COLUMN_FILTER_PROFILE = "python-sdk-column-filter-v1"
INTERVAL_METHOD = "selection.interval"
INTERVAL_OPERATOR = "n4m.feature_selection.Selector(interval_select)"
COLUMN_REFERENCES = {
    "filters.correlation": ("scipy.stats.pearsonr", "scipy"),
    "filters.variance": ("sklearn.feature_selection.VarianceThreshold", "scikit-learn"),
}


def alternative_versions(package: str, language: str, adapter) -> dict:
    if language == "R":
        return {
            "R": registry.R_PACKAGE_VERSIONS["base"],
            package: registry.R_PACKAGE_VERSIONS[package.lower()],
        }
    octave, env = registry._resolve_octave()
    if octave is None:
        raise RuntimeError("Octave is required for the selected libPLS procedure")
    release = subprocess.check_output(
        [octave, "--quiet", "--eval", "disp(version());"], env=env, text=True
    ).strip()
    return {language: release, package: adapter.library_version}


SELECTORS = {
    cls._method_id: cls
    for cls in vars(roles).values()
    if isinstance(cls, type)
    and issubclass(cls, NativeSelector)
    and cls is not NativeSelector
}


class MeasuredSelector(TransformerMixin, BaseEstimator):
    """Adapt both owner and reference selectors to the SDK's supervised transform protocol."""

    fit_rows: tuple[np.ndarray, np.ndarray] | None = None
    selected_columns: np.ndarray | None = None

    def __init__(
        self,
        method: str,
        registry_id: str,
        params: dict,
        role: str,
        fold_ids: list[int] | None = None,
        alternative: str | None = None,
        native_probe: dict[str, str] | None = None,
    ):
        self.method = method
        self.registry_id = registry_id
        self.params = params
        self.role = role
        self.fold_ids = fold_ids
        self.alternative = alternative
        self.native_probe = native_probe

    def fit(self, X: np.ndarray, y: np.ndarray):
        if type(self).fit_rows is not None:
            raise RuntimeError(
                "The selection qualification profile expects one calibration fit"
            )
        type(self).fit_rows = (X.copy(), y.reshape(-1, 1).copy())
        if self.native_probe is not None:
            probe = self.native_probe
            mask, _ = probe_transform(
                Path(probe["executable"]), Path(probe["library"]), probe["revision"],
                probe["version"], self.method, self.params, X, None, y, None, False,
                role="selected_indices", threads=1, fold_ids=self.fold_ids,
            )
            support = mask[0]
        elif self.role == "binding" and self.method == INTERVAL_METHOD:
            # The public fixed-window selector uses three contiguous validation
            # folds on these fixtures rather than accepting a fold vector.
            expected = np.minimum(np.arange(len(X)) // (len(X) // 3), 2).tolist()
            if self.fold_ids != expected:
                raise ValueError(
                    "Archived interval folds differ from the public selector policy"
                )
            self.selector_ = Selector(
                method="interval_select",
                n_components=self.params["n_components"],
                method_params={
                    "interval_width": self.params["interval_width"],
                    "step": self.params["interval_step"],
                },
            ).fit(X, y.ravel())
            support = self.selector_.get_support(indices=False)
        elif self.role == "binding":
            folds = (
                {}
                if self.fold_ids is None
                else {"fold_ids": np.asarray(self.fold_ids, dtype=np.int64)}
            )
            selector = SELECTORS[self.method](**self.params)
            target = None if selector.input_requirements()["y"] == "none" else y
            self.selector_ = selector.fit(X, target, **folds)
            support = self.selector_.get_support(indices=False)
        elif self.method == "filters.variance":
            support = (
                VarianceThreshold(threshold=self.params["threshold"])
                .fit(X)
                .get_support()
            )
        elif self.method == "filters.correlation":
            x64 = X.astype(np.float64)
            target = y.astype(np.float64).ravel()
            threshold = self.params["threshold"]
            support = np.array(
                [
                    np.ptp(column) > 0
                    and abs(pearsonr(column, target).statistic) >= threshold
                    for column in x64.T
                ]
            )
        elif self.role in {"reference", "third_party"}:
            x64 = X.astype(np.float64)
            spec = registry.get_method(self.registry_id)
            factory = (
                spec.r_reference
                if self.role == "reference"
                else dict(spec.extra_references)[self.alternative]
            )
            self.selector_ = factory(**self.params)
            if self.selector_ is None:
                raise RuntimeError(
                    f"Selector reference {self.alternative} is unavailable"
                )
            self.selector_.fit(x64, y.astype(np.float64).reshape(-1, 1))
            support = np.asarray(self.selector_.predict(x64)).ravel()
        else:
            raise ValueError(f"Unknown selector operand {self.role}")
        if (
            support.shape != (X.shape[1],)
            or not np.isin(support, (0, 1)).all()
            or not support.any()
        ):
            raise ValueError(
                "A fitted selector must emit a nonempty binary support mask for the input columns"
            )
        self.columns_ = np.flatnonzero(support)
        type(self).selected_columns = self.columns_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.role == "binding" and self.native_probe is None:
            return self.selector_.transform(X)
        return X[:, self.columns_]


@register_controller
class CaptureSelection(OperatorController):
    captured: tuple[list[str], np.ndarray] | None = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        selector = context.with_partition("test").selector
        metadata = dataset.metadata(selector, columns=["sample_id"])
        type(self).captured = (metadata["sample_id"].to_list(), dataset.x(selector))
        return context, None


def sdk_select(
    scenario: str, inputs: dict, recipe: dict, *, native_probe: dict[str, str] | None = None,
) -> tuple[dict, dict, float]:
    """Run one real SDK transform and verify calibration-only fit and held-out projection."""
    step, observer = recipe["pipeline"]
    dataset = SpectroDataset(scenario)
    for role, partition in (("fit", "train"), ("evaluate", "test")):
        data = inputs[role]
        dataset.add_samples(
            np.asarray(data["x"], dtype=np.float32),
            indexes={"partition": partition},
            headers=[str(v) for v in data["axis"]],
            header_unit=data["axis_unit"],
        )
        dataset.add_targets(np.asarray(data["y"], dtype=np.float32))
        dataset.add_metadata(np.array(data["sample_ids"])[:, None], ["sample_id"])

    operand = MeasuredSelector(
        step["method"],
        step["registry_id"],
        step["params"],
        step["operand"],
        inputs["fit"].get("fold_ids"),
        step.get("alternative"),
        native_probe=native_probe,
    )
    MeasuredSelector.fit_rows = MeasuredSelector.selected_columns = (
        CaptureSelection.captured
    ) = None
    with (
        TemporaryDirectory() as workspace,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        started = perf_counter()
        nirs4all.run(
            [operand, {observer["operator"]: True}],
            dataset,
            engine="legacy",
            workspace_path=workspace,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        elapsed_ms = (perf_counter() - started) * 1000
    receipts = [
        json.loads(str(warning.message))
        for warning in caught
        if warning.category.__name__ == "LegacyEngineUsageWarning"
    ]
    fitted = MeasuredSelector.fit_rows
    columns = MeasuredSelector.selected_columns
    captured = CaptureSelection.captured
    if (
        len(receipts) != 1
        or receipts[0]["engine"] != "legacy"
        or fitted is None
        or columns is None
        or captured is None
    ):
        raise RuntimeError(
            f"{scenario}: explicit SDK selector did not produce held-out observations"
        )
    for actual, expected in zip(
        fitted, (inputs["fit"]["x"], inputs["fit"]["y"]), strict=True
    ):
        if not np.array_equal(actual, expected):
            raise ValueError(
                f"{scenario}: selector fit did not receive exactly the archived calibration matrix and targets"
            )
    ids, values = captured
    evaluate = inputs["evaluate"]
    if ids != evaluate["sample_ids"] or not np.array_equal(
        values, np.asarray(evaluate["x"])[:, columns]
    ):
        raise ValueError(
            f"{scenario}: transformed SDK data differs from the selected input columns"
        )
    axis = np.asarray(evaluate["axis"], dtype=float)
    return (
        {
            "name": "selected-spectra",
            "sample_ids": ids,
            "values": values.tolist(),
            "dtype": str(values.dtype),
            "selected_columns": columns.tolist(),
            "selected_axis": axis[columns].tolist(),
            "selected_axis_unit": evaluate["axis_unit"],
            "axis_provenance": "Archived physical input coordinates indexed by fitted selector support",
        },
        receipts[0],
        elapsed_ms,
    )


def column_filter_cases():
    for seed, n, p in ((1089, 48, 16), (1193, 58, 20)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, p))
        x[:, 0] = 4.0
        y = 2.0 * x[:, 2] + x[:, 3]
        variance_input = x.copy()
        variance_input[:, 1] *= 0.05
        for method, matrix, thresholds in (
            ("filters.correlation", x, (0.2, 0.55)),
            ("filters.variance", variance_input, (0.0, 0.02)),
        ):
            for threshold in thresholds:
                label = method.split(".")[1] + f"-threshold{threshold}"
                params = {"threshold": threshold}
                yield Case(
                    method, label, seed, {"X": matrix, "Y": y[:, None]}, params, params
                )


def experiment(method: str, library: Path, third_party: bool = False) -> dict:
    native_runtime, sdk_runtime = runtime_versions(library)
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    versions = registry.R_PACKAGE_VERSIONS
    rows = []
    for case in column_filter_cases() if method in COLUMN_REFERENCES else cases():
        if case.method != method:
            continue
        x, y = (case.inputs[key].astype(np.float32) for key in ("X", "Y"))
        rng = np.random.default_rng(case.seed + 1)
        evaluate = rng.normal(size=(5, x.shape[1])).astype(np.float32)
        axis = (975 + np.arange(x.shape[1]) * 7.25).tolist()
        inputs = {
            "fit": {
                "x": x.tolist(),
                "y": y.tolist(),
                "axis": axis,
                "axis_unit": UNIT,
                "sample_ids": [f"calibration-{case.seed}-{i}" for i in range(len(x))],
            },
            "evaluate": {
                "x": evaluate.tolist(),
                "y": rng.normal(loc=300, size=(len(evaluate), 1))
                .astype(np.float32)
                .tolist(),
                "axis": axis,
                "axis_unit": UNIT,
                "sample_ids": [
                    f"evaluation-{case.seed}-{101 + i * 7}"
                    for i in range(len(evaluate))
                ],
            },
        }
        if "fold_ids" in case.inputs:
            inputs["fit"]["fold_ids"] = case.inputs["fold_ids"].tolist()
        identifier = f"{case.registry_method}-{x.shape[0]}x{x.shape[1]}-{case.seed}"
        if method in COLUMN_REFERENCES:
            reference_symbol, package = COLUMN_REFERENCES[method]
            reference_versions = {package: version(package)}
            profile = COLUMN_FILTER_PROFILE
        else:
            reference = registry.get_method(case.registry_method).r_reference(
                **case.reference_parameters
            )
            reference_symbol = type(reference).__name__
            reference_versions = {"R": versions["base"], "pls": versions["pls"]}
            profile = PROFILE
        runs = []
        operands = [
            (
                "binding",
                INTERVAL_OPERATOR
                if method == INTERVAL_METHOD
                else f"n4m.roles.{SELECTORS[method].__name__}",
                case.parameters,
                {**sdk_runtime, **native_runtime},
            ),
            (
                "reference",
                reference_symbol,
                case.reference_parameters,
                {
                    **sdk_runtime,
                    "reference_versions": reference_versions,
                },
            ),
        ]
        if third_party:
            for alternative, (package, operator, language, _) in ALTERNATIVES[
                method
            ].items():
                spec = registry.get_method(case.registry_method)
                params = {**spec.cell_params, **case.reference_parameters}
                adapter = dict(spec.extra_references)[alternative](**params)
                if adapter is None:
                    raise RuntimeError(
                        f"{method}: reference {alternative} is unavailable"
                    )
                operands.append(
                    (
                        "third_party",
                        operator,
                        params,
                        {
                            **sdk_runtime,
                            "alternative": alternative,
                            "reference_versions": alternative_versions(
                                package, language, adapter
                            ),
                        },
                    )
                )
        for role, operator, params, runtime in operands:
            recipe = {
                "language": "python",
                "profile": profile,
                "pipeline": [
                    {
                        "id": "test",
                        "kind": "selector",
                        "method": method,
                        "registry_id": case.registry_method,
                        "operator": operator,
                        "operand": role,
                        "params": params,
                    },
                    {
                        "id": "observe",
                        "kind": "selection_observer",
                        "operator": CAPTURE,
                    },
                ],
            }
            route = {}
            if role == "third_party":
                alternative = runtime["alternative"]
                recipe["pipeline"][0]["alternative"] = alternative
                route["id"] = f"python-third-party-{alternative}"
            output, receipt, elapsed_ms = sdk_select(identifier, inputs, recipe)
            runs.append(
                {
                    **route,
                    "role": role,
                    "mode": "in-n4a",
                    "recipe": recipe,
                    "outputs": [output],
                    "runtime": {
                        **runtime,
                        "engine_receipt": receipt,
                        "elapsed_ms": elapsed_ms,
                        "timing_scope": "Full Python SDK selection and held-out projection capture",
                    },
                }
            )
        binding, reference, *alternatives = [run["outputs"][0] for run in runs]
        comparisons = [compare_selection(binding, reference)]
        for run, output in zip(runs[2:], alternatives, strict=True):
            comparisons.append(
                {
                    "route": run["id"],
                    "status": "informational",
                    "different_columns": compare_selection(output, reference)[
                        "different_columns"
                    ],
                }
            )
        rows.append(
            {
                "id": identifier,
                "inputs": inputs,
                "runs": runs,
                "comparisons": comparisons,
            }
        )
    return {"method_id": method, "cases": rows}


def main() -> int:
    available = (
        {case.method for case in cases()} | COLUMN_REFERENCES.keys()
    ) & SELECTORS.keys()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-sdk", required=True, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--method", choices=sorted(available | {INTERVAL_METHOD}))
    parser.add_argument("--third-party", action="store_true")
    parser.add_argument("--replay", type=Path, action="append")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            archived = read_archive(archive, args.core_sdk, args.node)
            recipe = archived["recipe"]
            if recipe.get("profile") not in {PROFILE, COLUMN_FILTER_PROFILE}:
                raise ValueError("Unsupported selector qualification recipe")
            fresh, _, _ = sdk_select(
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
    if args.third_party and args.method not in ALTERNATIVES:
        parser.error(f"--third-party supports: {', '.join(sorted(ALTERNATIVES))}")
    results = experiment(
        args.method, Path(os.environ["N4M_LIB_PATH"]), args.third_party
    )
    collect(results, "test", args.out, args.core_sdk, args.node)
    return int(any(not row["comparisons"][0]["passed"] for row in results["cases"]))


if __name__ == "__main__":
    raise SystemExit(main())
