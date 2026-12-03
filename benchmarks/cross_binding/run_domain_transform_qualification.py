# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run explicit paired-domain qualification controllers through the Python SDK."""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import nirs4all
import numpy as np
from n4m import roles
from n4m._ffi import library_path
from n4m.domain_adaptation.orthogonalization import EPO
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Ridge

from benchmarks.cross_binding.pipeline_qualification import (
    collect,
    read_archive,
    recipe_alternatives,
)
from benchmarks.cross_binding.run_transform_qualification import (
    CAPTURE,
    UNIT,
    CaptureSpectra,
    compare,
    runtime_versions,
    sdk_run_runtime,
)
from benchmarks.cross_binding.spectral_live_evidence import transfer_cases

PAIRED = "qualification_paired_calibration"
EXTERNAL = "qualification_external_parameter"


class TransferReference:
    """Independent scikit-learn calibration fitted to the identified row pairs."""

    def __init__(
        self,
        *,
        fit_intercept=True,
        ridge=0.0,
        half_width=None,
        trim_quantile=None,
        max_iter=1,
        score_weight=None,
        n_components=2,
    ):
        self.fit_intercept = fit_intercept
        self.ridge = ridge
        self.half_width = half_width
        self.trim_quantile = trim_quantile
        self.max_iter = max_iter
        self.score_weight = score_weight
        self.n_components = n_components

    def _regressor(self):
        if self.ridge:
            return Ridge(
                alpha=self.ridge,
                solver="svd",
                fit_intercept=self.fit_intercept and self.score_weight is None,
            )
        return LinearRegression(fit_intercept=self.fit_intercept)

    def _expand(self, X):
        if self.score_weight is None:
            return X
        design = np.column_stack((X, self.score_weight * self.pca_.transform(X)))
        # SAPS penalizes the intercept along with the other coefficients.
        return (
            np.column_stack((design, np.ones(len(X)))) if self.fit_intercept else design
        )

    def fit(self, X, *, X_target):
        if self.half_width is not None:
            self.windows_ = [
                slice(max(0, j - self.half_width), j + self.half_width + 1)
                for j in range(X.shape[1])
            ]
            self.models_ = [
                self._regressor().fit(X[:, window], target)
                for window, target in zip(self.windows_, X_target.T, strict=True)
            ]
        else:
            if self.score_weight is not None:
                self.pca_ = PCA(n_components=self.n_components, svd_solver="full").fit(
                    X
                )
            expanded = self._expand(X)
            keep = np.ones(len(X), dtype=bool)
            for _ in range(self.max_iter):
                self.model_ = self._regressor().fit(expanded[keep], X_target[keep])
                if self.trim_quantile is not None:
                    residual = np.linalg.norm(
                        self.model_.predict(expanded) - X_target, axis=1
                    )
                    keep = residual <= np.quantile(residual, self.trim_quantile)
                    if np.count_nonzero(keep) <= X.shape[1]:
                        keep[:] = True
        return self

    def transform(self, X):
        if self.half_width is not None:
            return np.column_stack(
                [
                    model.predict(X[:, window])
                    for model, window in zip(self.models_, self.windows_, strict=True)
                ]
            )
        return self.model_.predict(self._expand(X))


class CenteringReference:
    """Compute the trained column offsets from paired calibration spectra."""

    def fit(self, X, *, X_target):
        self.offset_ = (X_target - X).mean(axis=0)
        return self

    def transform(self, X):
        return X + self.offset_


class ExternalParameterReference:
    """Regress the spectral disturbance on the measured external parameter."""

    def __init__(self, scale):
        self.scale = scale

    def fit(self, X, d):
        self.coefficients_ = (
            LinearRegression(fit_intercept=self.scale).fit(d[:, None], X).coef_[:, 0]
        )
        self.center_ = d.mean() if self.scale else 0
        return self

    def transform_with_d(self, X, d):
        return X - np.outer(d - self.center_, self.coefficients_)


def aligned_values(ids, block, value_key):
    keys = block["source_sample_ids"]
    values = np.asarray(block[value_key], dtype=np.float64)
    if len(keys) != len(values) or len(keys) != len(set(keys)) or set(keys) != set(ids):
        raise ValueError(
            f"{value_key} must identify exactly the SDK partition's samples"
        )
    order = {identifier: index for index, identifier in enumerate(keys)}
    return values[[order[identifier] for identifier in ids]]


@register_controller
class QualificationDomainController(OperatorController):
    """Feed explicit, identity-aligned auxiliary inputs to a tested transform."""

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword in {PAIRED, EXTERNAL}

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        config = step_info.original_step[step_info.keyword]
        step = config["step"]
        operator = step["operator"]
        if operator.startswith("n4m.roles."):
            factory = PAIRED_METHODS[step["method"]]
            if operator != f"n4m.roles.{factory.__name__}":
                raise ValueError(f"Unexpected binding for {step['method']}: {operator}")
        elif operator in {
            "n4m.domain_adaptation.orthogonalization.EPO",
            "n4m._impl.feature_extraction.EPO",
        }:
            factory = EPO
        else:
            factory = REFERENCE_FACTORIES[operator]
        estimator = factory(**step["params"])
        train = context.with_partition("train").selector
        fit_ids = dataset.metadata(train, columns=["sample_id"])["sample_id"].to_list()
        all_ids = dataset.metadata(context.selector, columns=["sample_id"])[
            "sample_id"
        ].to_list()
        fit = np.asarray(dataset.x(train), dtype=np.float64)
        source = np.asarray(dataset.x(context.selector), dtype=np.float64)
        if step_info.keyword == PAIRED:
            domain = config["domain"]
            if (
                domain["domain_id"] != "target_instrument"
                or domain["axis"] != dataset.wavelengths_cm1().tolist()
                or domain["axis_unit"] != dataset.header_unit(0)
                or len(domain["sample_ids"]) != len(fit_ids)
                or len(set(domain["sample_ids"])) != len(fit_ids)
                or set(domain["sample_ids"]) & set(all_ids)
            ):
                raise ValueError("Invalid target-domain identity or physical axis")
            target = aligned_values(fit_ids, domain, "x")
            if target.shape != fit.shape:
                raise ValueError("Paired calibration spectra must share shape")
            corrected = estimator.fit(fit, X_target=target).transform(source)
        else:
            d_fit = aligned_values(fit_ids, config["calibration_d"], "values")
            d_all = aligned_values(all_ids, config["all_d"], "values")
            all_rows = {identifier: index for index, identifier in enumerate(all_ids)}
            if not np.array_equal(
                d_fit, d_all[[all_rows[identifier] for identifier in fit_ids]]
            ):
                raise ValueError(
                    "Calibration rows must have the same measured d at fit and apply"
                )
            corrected = estimator.fit(fit, d_fit).transform_with_d(source, d_all)
        if corrected.shape != source.shape or not np.isfinite(corrected).all():
            raise ValueError(
                "Domain correction changed observation shape or emitted nonfinite values"
            )
        processing = dataset.features_processings(0)
        dataset.replace_features(processing, corrected, processing, source=0)
        return context, None


PAIRED_METHODS = {
    "preprocessing.transfer.direct_standardization": roles.DirectStandardization,
    "preprocessing.transfer.piecewise_direct_standardization": roles.PiecewiseDirectStandardization,
    "preprocessing.transfer.robust_direct_standardization": roles.RobustDirectStandardization,
    "preprocessing.scatter.local_centering": roles.LocalCentering,
    "preprocessing.baselines.saps": roles.ScoreAugmentedProjectionStandardization,
    "models.transfer.ds": roles.DS,
    "models.transfer.pds": roles.PDS,
}
REFERENCE_FACTORIES = {
    "sklearn.linear_model (paired transfer)": TransferReference,
    "numpy.mean (paired local centering)": CenteringReference,
    "sklearn.linear_model (external-parameter regression)": ExternalParameterReference,
}


def sdk_run(scenario, inputs, recipe):
    data = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        data.add_samples(
            np.asarray(block["x"], dtype=np.float32),
            indexes={"partition": partition},
            headers=[str(v) for v in block["axis"]],
            header_unit=block["axis_unit"],
        )
        data.add_targets(np.arange(len(block["x"]), dtype=float))
        data.add_metadata(np.asarray(block["sample_ids"])[:, None], ["sample_id"])

    step, observer = recipe["pipeline"]
    route = step["controller"]
    if route == PAIRED:
        config = {"step": step, "domain": inputs["target_domain"]}
    elif route == EXTERNAL:
        config = {
            "step": step,
            "calibration_d": inputs["calibration_d"],
            "all_d": inputs["all_d"],
        }
    else:
        raise ValueError(f"Unknown SDK qualification controller {route}")
    CaptureSpectra.captured = None
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        start = perf_counter()
        nirs4all.run(
            [{route: config}, {observer["operator"]: True}],
            data,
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
    if len(receipts) != 1 or CaptureSpectra.captured is None:
        raise ValueError(
            "The explicit SDK legacy route did not capture held-out spectra"
        )
    result = CaptureSpectra.captured
    if (
        result["sample_ids"] != inputs["evaluate"]["sample_ids"]
        or result["axis"] != inputs["evaluate"]["axis"]
        or result["axis_unit"] != inputs["evaluate"]["axis_unit"]
    ):
        raise ValueError("SDK correction changed held-out identities or coordinates")
    return result, receipts[0], elapsed


def observations(name, fit, evaluate):
    axis = np.linspace(4100.0, 6200.0, fit.shape[1]).tolist()
    return {
        label: {
            "sample_ids": [f"{name}-{label}-{i + 1}" for i in range(len(X))],
            "x": X.astype(np.float32).tolist(),
            "x_dtype": "float32",
            "axis": axis,
            "axis_unit": UNIT,
        }
        for label, X in (("fit", fit), ("evaluate", evaluate))
    }


def paired_cases():
    for width in (4, 9):
        x = np.empty((2 * width, 8))
        for case in transfer_cases(x):
            if case.target_domain is None:
                continue
            method = case.method
            model = PAIRED_METHODS[method]
            profile = [(method, model, case.params, case.params, case.target_domain)]
            if method == "preprocessing.transfer.direct_standardization":
                saps = {"n_components": 2, "score_weight": 0.6, "ridge": 0.25}
                profile += [
                    (
                        "models.transfer.ds",
                        roles.DS,
                        {},
                        {"ridge": 1e-6},
                        case.target_domain,
                    ),
                    (
                        "preprocessing.baselines.saps",
                        roles.ScoreAugmentedProjectionStandardization,
                        saps,
                        saps,
                        case.target_domain,
                    ),
                ]
            if method == "preprocessing.transfer.piecewise_direct_standardization":
                profile[0] = (
                    method,
                    model,
                    case.params,
                    {"half_width": 0},
                    case.target_domain,
                )
                profile.append(
                    (
                        "models.transfer.pds",
                        roles.PDS,
                        {"window_half_width": 1},
                        {"half_width": 1, "fit_intercept": False, "ridge": 1e-6},
                        case.x * np.linspace(0.6, 1.4, width),
                    )
                )
            for method_id, factory, params, donor_params, target in profile:
                name = f"{case.variant}-width{width}"
                inputs = observations(name, case.x, case.evaluation)
                fit = inputs["fit"]
                order = np.random.default_rng(width).permutation(len(target))
                ordered_ids = [fit["sample_ids"][i] for i in order]
                inputs["target_domain"] = {
                    "domain_id": "target_instrument",
                    "source_sample_ids": ordered_ids,
                    "sample_ids": [
                        f"target:{identifier}" for identifier in ordered_ids
                    ],
                    "x": target[order].astype(np.float32).tolist(),
                    "axis": fit["axis"],
                    "axis_unit": fit["axis_unit"],
                }
                donor = (
                    "numpy.mean (paired local centering)"
                    if factory is roles.LocalCentering
                    else "sklearn.linear_model (paired transfer)"
                )
                yield (
                    method_id,
                    name,
                    PAIRED,
                    inputs,
                    donor,
                    donor_params,
                    f"n4m.roles.{factory.__name__}",
                    params,
                )


def epo_cases():
    rng = np.random.default_rng(20261203)
    fit = rng.normal(size=(64, 21))
    test = rng.normal(size=(16, 21))
    d_fit, d_test = rng.uniform(-0.2, 1.1, len(fit)), rng.uniform(-0.2, 1.1, len(test))
    disturbance = np.sin(np.linspace(0, 3 * np.pi, fit.shape[1]))
    for centered in (False, True):
        name = f"external-d-centered-{str(centered).lower()}"
        inputs = observations(
            name,
            fit + np.outer(d_fit, disturbance),
            test + np.outer(d_test, disturbance),
        )
        inputs["calibration_d"] = {
            "source_sample_ids": inputs["fit"]["sample_ids"][::-1],
            "values": d_fit[::-1].tolist(),
        }
        inputs["all_d"] = {
            "source_sample_ids": inputs["evaluate"]["sample_ids"]
            + inputs["fit"]["sample_ids"],
            "values": np.r_[d_test, d_fit].tolist(),
        }
        params = {"scale": centered}
        yield (
            "preprocessing.orthogonalization.epo",
            name,
            EXTERNAL,
            inputs,
            "sklearn.linear_model (external-parameter regression)",
            params,
            "n4m.domain_adaptation.orthogonalization.EPO",
            params,
        )


def collect_campaign(out, core_sdk, node):
    out.mkdir(parents=True, exist_ok=False)
    native, sdk = runtime_versions(Path(library_path()).resolve())
    by_method = defaultdict(list)
    for (
        method,
        name,
        controller,
        inputs,
        donor,
        donor_params,
        binding,
        binding_params,
    ) in [*paired_cases(), *epo_cases()]:
        template = {
            "language": "Python",
            "engine": "legacy",
            "pipeline": [
                {"id": "domain-transform", "kind": controller},
                {"id": "observer", "operator": CAPTURE},
            ],
        }
        planned = recipe_alternatives(
            template,
            "domain-transform",
            [
                {
                    "id": f"python-{role}",
                    "role": role,
                    "implementation": {
                        "operator": operator,
                        "params": params,
                        "controller": controller,
                        "method": method,
                    },
                }
                for role, operator, params in (
                    ("reference", donor, donor_params),
                    ("binding", binding, binding_params),
                )
            ],
        )
        runs = []
        for recipe in planned:
            result, receipt, elapsed = sdk_run(name, inputs, recipe["recipe"])
            versions = (
                native
                if recipe["role"] == "binding"
                else {"scikit_learn": version("scikit-learn")}
            )
            runs.append(
                {
                    **recipe,
                    "mode": "in-n4a",
                    "outputs": [result],
                    "runtime": {
                        **sdk_run_runtime({**sdk, **versions}, receipt, elapsed),
                        "qualification_controller": controller,
                    },
                }
            )
        reference, result = (run["outputs"][0] for run in runs)
        check = compare(
            result,
            reference,
            "Methods and independent domain reference",
            5e-7,
            record_failure=True,
        )
        check["basis_note"] = (
            "Both Python SDK recipes explicitly join only calibration rows to the separate target domain."
            if controller == PAIRED
            else "Both Python SDK recipes fit with calibration d and apply using the measured d for each sample."
        )
        by_method[method].append(
            {"id": name, "inputs": inputs, "runs": runs, "comparisons": [check]}
        )
    for method, cases in by_method.items():
        collect(
            {"method_id": method, "cases": cases},
            "domain-transform",
            out / method,
            core_sdk,
            node,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument("--replay", type=Path, action="append")
    parser.add_argument("--core-sdk", type=Path, required=True)
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    if args.replay:
        report = []
        for archive in args.replay:
            contents = read_archive(archive, args.core_sdk, args.node)
            run = contents["run"]
            result, _, _ = sdk_run(
                run["scenario"], contents["dataset"], contents["recipe"]
            )
            (saved,) = contents["result"]["outputs"]
            report.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": contents["sha256"],
                    **compare(result, saved, "Python SDK domain replay", 0),
                }
            )
        print(json.dumps(report, indent=2))
    else:
        collect_campaign(args.out, args.core_sdk, args.node)


if __name__ == "__main__":
    main()
