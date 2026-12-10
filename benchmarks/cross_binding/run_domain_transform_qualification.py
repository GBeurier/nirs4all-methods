# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Run explicit paired-domain qualification controllers through the Python SDK."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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
from n4m.decomposition import GCU, LVSE
from n4m.domain_adaptation.orthogonalization import EPO
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from sklearn.decomposition import NMF, PCA
from sklearn.linear_model import LinearRegression, Ridge

from benchmarks.cross_binding.pipeline_qualification import (
    CPP_ENCODER_CONTROLLER,
    CPP_REFERENCE_OPERATOR,
    GCU_REFERENCE,
    LVSE_REFERENCE,
    collect,
    read_archive,
    recipe_alternatives,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.run_transform_qualification import (
    CAPTURE,
    UNIT,
    CaptureSpectra,
    compare,
    runtime_versions,
    sdk_run_runtime,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    fit_external_parameter,
    paired_calibration_offset,
    spectral_encoding_cases,
    transfer_cases,
)

PAIRED = "qualification_paired_calibration"
EXTERNAL = "qualification_external_parameter"
AXIS_CONVERSION = "qualification_axis_conversion"
ENCODING = CPP_ENCODER_CONTROLLER
PAIRED_TRANSFER_REFERENCE = "sklearn.linear_model (paired transfer)"
PAIRED_FIXTURE_FEATURES = 8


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
        self.offset_ = paired_calibration_offset(X, X_target)
        return self

    def transform(self, X):
        return X + self.offset_


class ExternalParameterReference:
    """Regress the spectral disturbance on the measured external parameter."""

    def __init__(self, scale):
        self.scale = scale

    def fit(self, X, d):
        self.coefficients_, self.center_ = fit_external_parameter(X, d, self.scale)
        return self

    def transform_with_d(self, X, d):
        return X - np.outer(d - self.center_, self.coefficients_)


_ASTROPY_SCRIPT = """
from importlib.metadata import version
import json
import sys
import astropy.units as u
from astropy.constants import c
import numpy as np

record = json.load(sys.stdin)
units = {"nm": u.nm, "cm-1": u.cm**-1}
source, target = record["source_unit"], record["target_unit"]
source_unit, target_unit = units[source], units[target]
in_axis = np.array(record["axis"]) * source_unit
out_axis = in_axis.to_value(target_unit, equivalencies=u.spectral())
scale = np.ones(len(in_axis))
if record["spectral_density"]:
    flux = u.W / u.m**2
    physical_flux = scale * flux / source_unit
    equivalency = u.spectral_density(in_axis)
    c_cm = c.to(u.cm / u.s)
    if source == "cm-1":
        physical_flux = (physical_flux / c_cm).to(flux / u.Hz)
    if target == "cm-1":
        physical_flux = physical_flux.to(flux / u.Hz, equivalencies=equivalency) * c_cm
    scale = physical_flux.to_value(flux / target_unit, equivalencies=equivalency)
order = np.argsort(out_axis)
print(json.dumps({
    "axis": out_axis[order].tolist(), "columns": order.tolist(),
    "scale": scale.tolist(), "astropy": version("astropy"),
}))
"""


class AstropyAxisReference:
    """Compute physical conversion and optional density scaling with Astropy."""

    def __init__(self, source_unit, target_unit, spectral_density):
        self.source_unit = source_unit
        self.target_unit = target_unit
        self.spectral_density = spectral_density

    def fit(self, X, *, axis):
        python = os.environ.get("N4M_ASTROPY_PYTHON", sys.executable)
        self.fit_result_ = json.loads(
            subprocess.check_output(
                [python, "-c", _ASTROPY_SCRIPT],
                text=True,
                input=json.dumps(
                    {
                        "axis": axis.tolist(),
                        "source_unit": self.source_unit,
                        "target_unit": self.target_unit,
                        "spectral_density": self.spectral_density,
                    }
                ),
            )
        )
        return self

    def transform(self, X):
        return (X * self.fit_result_["scale"])[:, self.fit_result_["columns"]]


class LocalVarianceReference:
    """Independent SVD of each standardized calibration window."""

    def __init__(self, width, rank):
        self.width = width
        self.rank = rank

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.scale_ = np.maximum(X.std(axis=0), 1e-8)
        train = (X - self.mean_) / self.scale_
        self.projections_ = []
        for start in range(0, X.shape[1], self.width):
            bands = slice(start, start + self.width)
            _, _, directions = np.linalg.svd(train[:, bands], full_matrices=False)
            self.projections_.append((bands, directions[: self.rank]))
        return self

    def transform(self, X):
        standardized = (X - self.mean_) / self.scale_
        return np.hstack(
            [
                standardized[:, bands] @ projection.T
                for bands, projection in self.projections_
            ]
        )


class NonnegativeCodeReference:
    """Independent rank-one NMF with training-only minima and global scale."""

    def __init__(self, rank, max_iter, tol):
        self.rank = rank
        self.max_iter = max_iter
        self.tol = tol

    def _normalize(self, X):
        return np.maximum((X - self.minimum_) / self.scale_, 0)

    def fit(self, X):
        self.minimum_ = X.min(axis=0)
        self.scale_ = X.std()
        self.model_ = NMF(
            n_components=self.rank,
            init="nndsvda",
            solver="cd",
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=0,
        ).fit(self._normalize(X))
        return self

    def transform(self, X):
        return self.model_.transform(self._normalize(X))


def aligned_values(ids, block, value_key):
    keys = block["source_sample_ids"]
    values = np.asarray(block[value_key], dtype=np.float64)
    if len(keys) != len(values) or len(keys) != len(set(keys)) or set(keys) != set(ids):
        raise ValueError(
            f"{value_key} must identify exactly the SDK partition's samples"
        )
    order = {identifier: index for index, identifier in enumerate(keys)}
    return values[[order[identifier] for identifier in ids]]


def native_encoding_params(kind, params):
    """Translate the two declared SDK spectral encoding profiles to the C ABI."""
    if kind == 0 and params.keys() == {"width", "rank"}:
        return {"kind": 0, "width": params["width"], "rank": params["rank"], "max_iter": 60, "tol": 1e-3}
    if kind == 1 and params.keys() == {"rank", "max_iter", "tol"}:
        return {"kind": 1, "width": 64, "rank": params["rank"], "max_iter": params["max_iter"], "tol": params["tol"]}
    raise ValueError("Unsupported C++ spectral encoding profile")


@register_controller
class QualificationDomainController(OperatorController):
    """Feed explicit, identity-aligned auxiliary inputs to a tested transform."""

    raw_axis = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword in {PAIRED, EXTERNAL, AXIS_CONVERSION, ENCODING}

    @classmethod
    def use_multi_source(cls):
        return False

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        config = step_info.original_step[step_info.keyword]
        step = config["step"]
        operator = step["operator"]
        if operator == CPP_REFERENCE_OPERATOR:
            from benchmarks.cross_binding.cpp_pipeline_spectral import (
                CppProbeTransformer,
            )

            params = step["params"]
            if step_info.keyword == ENCODING:
                params = native_encoding_params(step["encoding_kind"], params)
            estimator = CppProbeTransformer(
                step["method"], params, **config["native_probe"],
                output_axis=step_info.keyword == AXIS_CONVERSION,
                with_target=step_info.keyword == EXTERNAL, record_inputs=True,
            )
        elif step_info.keyword == ENCODING:
            factory = (
                ENCODERS[operator.rsplit(".", 1)[-1]]
                if operator.startswith("n4m.")
                else REFERENCE_FACTORIES[operator]
            )
        elif operator.startswith("n4m.roles."):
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
        if operator != CPP_REFERENCE_OPERATOR:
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
        elif step_info.keyword == AXIS_CONVERSION:
            params = step["params"]
            unit = dataset.header_unit(0)
            if unit != params["source_unit"]:
                raise ValueError(
                    f"Expected fitted input axis unit {params['source_unit']}, got {unit}"
                )
            axis = dataset.float_headers(0)
            corrected = estimator.fit(fit, axis=axis).transform(source)
            target_axis = np.asarray(
                estimator.fit_result_["axis"], dtype=np.float64
            ).ravel()
            if target_axis.shape != axis.shape or not np.all(np.diff(target_axis) > 0):
                raise ValueError(
                    "Axis conversion must emit ascending physical coordinates of the fitted width"
                )
            type(self).raw_axis = target_axis.tolist()
        elif step_info.keyword == ENCODING:
            try:
                estimator.fit(fit)
                corrected = estimator.transform(source)
                if isinstance(estimator, (LVSE, LocalVarianceReference)) or step.get("encoding_kind") == 0:
                    calibration = estimator.transform(fit)
                    peak = calibration[
                        np.argmax(np.abs(calibration), axis=0),
                        np.arange(calibration.shape[1]),
                    ]
                    corrected *= np.copysign(1, peak)
            finally:
                if isinstance(estimator, (LVSE, GCU)):
                    estimator.close()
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
        if (
            corrected.ndim != 2
            or corrected.shape[0] != source.shape[0]
            or not corrected.shape[1]
            or (step_info.keyword != ENCODING and corrected.shape != source.shape)
            or not np.isfinite(corrected).all()
        ):
            raise ValueError(
                "Domain correction changed observation shape or emitted nonfinite values"
            )
        processing = dataset.features_processings(0)
        dataset.replace_features(processing, corrected, processing, source=0)
        if step_info.keyword == AXIS_CONVERSION:
            # Follow the SDK resampler's header update, retaining the raw fitted
            # coordinates separately and using a common display precision.
            headers = [f"{value:.12g}" for value in target_axis]
            dataset._features.sources[0].set_headers(
                headers, unit=params["target_unit"]
            )
        return context, None


PAIRED_METHODS = {
    "preprocessing.transfer.direct_standardization": roles.DirectStandardization,
    "preprocessing.transfer.piecewise_direct_standardization": roles.PiecewiseDirectStandardization,
    "preprocessing.transfer.robust_direct_standardization": roles.RobustDirectStandardization,
    "preprocessing.scatter.local_centering": roles.LocalCentering,
    "preprocessing.baselines.saps": roles.ScoreAugmentedProjectionStandardization,
    "models.transfer.ds": roles.DS,
    "models.transfer.pds": roles.PDS,
    "preprocessing.resampling.axis_unit_conversion": roles.AxisUnitConversion,
}
ENCODERS = {"LVSE": LVSE, "GCU": GCU}
REFERENCE_FACTORIES = {
    LVSE_REFERENCE: LocalVarianceReference,
    GCU_REFERENCE: NonnegativeCodeReference,
    PAIRED_TRANSFER_REFERENCE: TransferReference,
    "numpy.mean (paired local centering)": CenteringReference,
    "astropy.units.spectral (physical axis conversion)": AstropyAxisReference,
    "sklearn.linear_model (external-parameter regression)": ExternalParameterReference,
}


def sdk_run(scenario, inputs, recipe, *, native_probe=None):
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
    elif route in {AXIS_CONVERSION, ENCODING}:
        config = {"step": step}
    else:
        raise ValueError(f"Unknown SDK qualification controller {route}")
    if native_probe is not None:
        config["native_probe"] = native_probe
    CaptureSpectra.captured = None
    QualificationDomainController.raw_axis = None
    with (
        TemporaryDirectory() as work,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        path = Path(work) / "pipeline.json"
        steps = [{route: config}, {observer["operator"]: observer.get("output", True)}]
        execution = write_sdk_pipeline(path, steps)
        start = perf_counter()
        nirs4all.run(
            str(path),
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
    if route == AXIS_CONVERSION:
        raw = QualificationDomainController.raw_axis
        if raw is None or result["axis_unit"] != step["params"]["target_unit"]:
            raise ValueError("Missing or unusable SDK output axis")
        result["raw_fitted_axis"] = raw
    elif route == ENCODING:
        if (
            result["name"] != "component_scores"
            or result["axis_unit"] != "component index"
        ):
            raise ValueError(
                "Spectral encoding must emit nonphysical component indices"
            )
    elif (
        result["axis"] != inputs["evaluate"]["axis"]
        or result["axis_unit"] != inputs["evaluate"]["axis_unit"]
    ):
        raise ValueError("SDK correction changed held-out coordinates")
    if result["sample_ids"] != inputs["evaluate"]["sample_ids"]:
        raise ValueError("SDK correction changed held-out identities or coordinates")
    return result, {**receipts[0], "sdk_execution": execution}, elapsed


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
        x = np.empty((2 * width, PAIRED_FIXTURE_FEATURES))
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
                    else PAIRED_TRANSFER_REFERENCE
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


def axis_conversion_cases():
    rng = np.random.default_rng(20261203)
    fit = rng.uniform(0.1, 0.9, size=(12, 5))
    evaluation = rng.uniform(0.1, 0.9, size=(4, 5))
    method = "preprocessing.resampling.axis_unit_conversion"
    source_axes = {
        "nm": [975.0, 1200.0, 1640.0, 2115.0, 2450.0],
        "cm-1": [4100.0, 4800.0, 5900.0, 6900.0, 8050.0],
    }
    for source, target in (("nm", "cm-1"), ("cm-1", "nm")):
        for density in (False, True):
            name = f"{source}-to-{target}-density-{str(density).lower()}"
            inputs = observations(name, fit, evaluation)
            for block in inputs.values():
                block.update(axis=source_axes[source], axis_unit=source)
            params = {
                "source_unit": source,
                "target_unit": target,
                "spectral_density": density,
            }
            yield (
                method,
                name,
                AXIS_CONVERSION,
                inputs,
                "astropy.units.spectral (physical axis conversion)",
                params,
                "n4m.roles.AxisUnitConversion",
                params,
            )


def spectral_encoding_witnesses():
    for case in spectral_encoding_cases(np.empty((8, 48))):
        if case.params["kind"] == 0:
            operator, binding = LVSE_REFERENCE, "n4m.decomposition.LVSE"
            keys = ("width", "rank")
        else:
            operator, binding = (
                GCU_REFERENCE,
                "n4m.decomposition.GCU",
            )
            keys = ("rank", "max_iter", "tol")
        params = {name: case.params[name] for name in keys}
        name = "lvse-heldout-scores" if case.params["kind"] == 0 else case.variant
        yield (
            case.method,
            name,
            ENCODING,
            observations(name, case.x, case.evaluation),
            operator,
            params,
            binding,
            params,
        )


def collect_campaign(out, core_sdk, node, *, axis_only, encoding_only):
    out.mkdir(parents=True, exist_ok=False)
    native, sdk = runtime_versions(Path(library_path()).resolve())
    by_method = defaultdict(list)
    if axis_only:
        witnesses = axis_conversion_cases()
    elif encoding_only:
        witnesses = spectral_encoding_witnesses()
    else:
        witnesses = [*paired_cases(), *epo_cases()]
    for (
        method,
        name,
        controller,
        inputs,
        donor,
        donor_params,
        binding,
        binding_params,
    ) in witnesses:
        template = {
            "language": "Python",
            "engine": "legacy",
            "pipeline": [
                {"id": "domain-transform", "kind": controller},
                {
                    "id": "observer",
                    "operator": CAPTURE,
                    **(
                        {"output": "component_scores"} if controller == ENCODING else {}
                    ),
                },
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
            if recipe["role"] == "binding":
                versions = native
            elif controller == AXIS_CONVERSION:
                python = os.environ.get("N4M_ASTROPY_PYTHON", sys.executable)
                actual = subprocess.check_output(
                    [
                        python,
                        "-c",
                        "from importlib.metadata import version;print(version('astropy'))",
                    ],
                    text=True,
                ).strip()
                versions = {"astropy": actual}
            else:
                versions = {"scikit_learn": version("scikit-learn")}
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
            "Methods and independent spectral encoder"
            if controller == ENCODING
            else "Methods and independent domain reference",
            5e-7,
            record_failure=True,
        )
        if controller == AXIS_CONVERSION:
            np.testing.assert_allclose(
                result["raw_fitted_axis"],
                reference["raw_fitted_axis"],
                rtol=2e-15,
                atol=0,
            )
            check["max_raw_axis_error"] = float(
                np.max(
                    np.abs(
                        np.asarray(result["raw_fitted_axis"])
                        - reference["raw_fitted_axis"]
                    )
                )
            )
            check["basis_note"] = (
                "The SDK qualification controller publishes the fitted physical coordinates in the new unit. "
                "Raw axes are retained and compared within 2e-15 relative tolerance; SDK headers use 12 significant digits."
            )
        elif controller == ENCODING:
            check["basis_note"] = (
                "The explicit SDK qualification controller fits and transforms in memory. "
                "The archive records held-out component scores by nonphysical component index."
            )
            if name == "lvse-heldout-scores":
                left, right = (
                    np.asarray(result["values"]),
                    np.asarray(reference["values"]),
                )
                gram_error = float(np.max(np.abs(left @ left.T - right @ right.T)))
                check["max_score_gram_error"] = gram_error

        elif controller == PAIRED:
            check["basis_note"] = (
                "Both Python SDK recipes explicitly join only calibration rows to the separate target domain."
            )
        else:
            check["basis_note"] = (
                "Both Python SDK recipes fit with calibration d and apply using the measured d for each sample."
            )
        by_method[method].append(
            {"id": name, "inputs": inputs, "runs": runs, "comparisons": [check]}
        )
    for method, cases in by_method.items():
        if encoding_only:
            first, changed = (
                {case["id"]: case for case in cases}[name]
                for name in ("gcu-heldout", "gcu-changed-other-rows")
            )
            if (
                first["inputs"]["fit"]["x"] != changed["inputs"]["fit"]["x"]
                or first["inputs"]["evaluate"]["x"][0]
                != changed["inputs"]["evaluate"]["x"][0]
                or any(
                    left["outputs"][0]["values"][0] != right["outputs"][0]["values"][0]
                    for left, right in zip(first["runs"], changed["runs"], strict=True)
                )
            ):
                raise ValueError(
                    "GCU must leave the fixed held-out row's code invariant"
                )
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
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--axis-only", action="store_true")
    profiles.add_argument("--encoding-only", action="store_true")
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
            if result.get("raw_fitted_axis") != saved.get("raw_fitted_axis"):
                raise ValueError("Replayed raw fitted axis differs")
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
        collect_campaign(
            args.out,
            args.core_sdk,
            args.node,
            axis_only=args.axis_only,
            encoding_only=args.encoding_only,
        )


if __name__ == "__main__":
    main()
