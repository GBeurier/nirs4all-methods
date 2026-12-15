# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Measure a transformer through Methods and the Python SDK and archive SDK results."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from collections.abc import Callable
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, replace
from importlib.metadata import version
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import n4m
import nirs4all
import numpy as np
from n4m._ffi import lib, library_path
from n4m.roles import (
    BEADS,
    EMSC,
    LSNV,
    MSC,
    OSC,
    RNV,
    SNIP,
    SNV,
    AirPLS,
    AOMPreprocessing,
    AreaNormalization,
    ArPLS,
    AsLS,
    BaselineCenter,
    BlockRms,
    CorrelationOptimizedWarping,
    CorrelationWeightedSNV,
    CropTransformer,
    CrossCorrelationAlignment,
    Derivate,
    Detrend,
    DynamicTimeWarpingAlignment,
    FCKStaticTransformer,
    FirstDerivative,
    FlexiblePCA,
    FlexibleSVD,
    FractionToPercent,
    FromAbsorbance,
    FromKubelkaMunk,
    Gaussian,
    Haar,
    IAsLS,
    IcoshiftAlignment,
    IModPoly,
    IntegerKBinsDiscretizer,
    IntervalGenerator,
    KubelkaMunk,
    LocalizedMSC,
    LogTransform,
    ModPoly,
    Normalize,
    NorrisWilliams,
    PercentToFraction,
    PiecewiseMSC,
    PiecewiseSNV,
    RangeDiscretizer,
    ReflectanceFromReferences,
    ResampleTransformer,
    RollingBall,
    RowL2Normalize,
    SavitzkyGolay,
    SecondDerivative,
    SimpleScale,
    SlopeBiasCorrection,
    SpliceCorrection,
    StandardScale,
    ToAbsorbance,
    Wavelet,
    WaveletDenoise,
    WaveletFeatures,
    WaveletPCA,
    WaveletSVD,
    WeightedSNV,
)
from n4m.roles import Resampler as MethodsResampler
from nirs4all.controllers import OperatorController, register_controller
from nirs4all.data import SpectroDataset
from nirs4all.operators.base.spectra_mixin import SpectraTransformerMixin
from nirs4all.operators.transforms import Resampler
from numpy.lib.stride_tricks import sliding_window_view
from scipy.integrate import trapezoid
from scipy.interpolate import interp1d, make_interp_spline
from scipy.linalg import lstsq
from scipy.ndimage import convolve1d, gaussian_filter1d, grey_opening, uniform_filter1d
from scipy.signal import correlate, detrend, savgol_filter
from scipy.stats import entropy, median_abs_deviation
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    MinMaxScaler,
    Normalizer,
    StandardScaler,
)
from sklearn.preprocessing import normalize as sklearn_normalize
from sklearn.preprocessing import scale as sklearn_scale

from benchmarks.cross_binding.matched_typed_evidence import compare
from benchmarks.cross_binding.pipeline_qualification import (
    SDK_ENGINE,
    collect,
    read_archive,
    recipe_alternatives,
    run_sdk_strict,
    write_sdk_pipeline,
)
from benchmarks.cross_binding.qualification_scenarios import SCENARIOS, generate
from benchmarks.cross_binding.reference_identity_proof import worker_module
from benchmarks.cross_binding.reference_identity_worker import (
    ASTROPY_FLOORED_ABSORBANCE,
    ASTROPY_RAW_ABSORBANCE,
    calibration_column_norms,
)
from benchmarks.cross_binding.sdk_execution_attestation import (
    attestation_for,
    attesting,
    canonical_declarations,
    observe_sdk_run,
)
from benchmarks.cross_binding.spectral_estimator_probe import (
    SYMBOL,
    TIMING_SCOPE,
    find_probe,
    probe_transform,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    ABSORBANCE,
    BEADS_PARAMS,
    BEADS_TOOLBOX_VERSION,
    FITTED_LOG_REFERENCE,
    POSITIONAL_CROP_REFERENCE,
    absorbance_inputs,
    alignment_cases,
    exhaustive_cow,
    exhaustive_dtw,
    fitted_log_offset,
    fraction_signal,
    intervals_reference,
    log_with_offset,
    octave_beads,
    positional_crop,
    standard_normal_variate,
    verify_declared_unit,
)
from benchmarks.cross_binding.spectral_live_evidence import (
    spectra as live_spectra,
)
from benchmarks.cross_binding.spectral_replay_evidence import (
    POSITIONAL_OUTPUT_UNITS,
    positional_output,
)

METHOD = "preprocessing.resampling.resampler"
UNIT = "cm-1"
CAPTURE = "qualification_capture_spectra"


def declared_unit(axis_unit, supplied: str) -> dict:
    """The recipe's declared unit as role keywords, which must be the unit the SDK
    supplies; absent stays unspecified and nothing is inferred."""
    if axis_unit not in (None, supplied):
        raise ValueError(
            f"The recipe declares axis_unit {axis_unit!r} but the SDK supplies {supplied} wavelengths"
        )
    return {} if axis_unit is None else {"axis_unit": axis_unit}


class MethodsSdkResampler(Resampler):
    """Adapt the SDK controller's wavelength argument to the Methods role.

    The SDK controller supplies cm-1 wavelengths; ``axis_unit`` forwards the
    unit the recipe declares for them and is never inferred from the dataset.
    """

    def __init__(
        self, target_wavelengths=None, method="linear", bounds_error=False, axis_unit=None
    ):
        super().__init__(
            target_wavelengths=target_wavelengths, method=method, bounds_error=bounds_error
        )
        self.axis_unit = axis_unit

    def fit(self, X, y=None, wavelengths=None):
        self.native_ = MethodsResampler(
            target_wavelengths=self.target_wavelengths,
            method=self.method,
            bounds_error=self.bounds_error,
            **declared_unit(self.axis_unit, UNIT),
        ).fit(X, axis=wavelengths)
        verify_declared_unit(self.native_, self.axis_unit)
        self.interpolator_params_ = {
            "target_wavelengths": np.array(
                self.native_.get_params()["target_wavelengths"]
            ),
        }
        return self

    def transform(self, X):
        return self.native_.transform(X)


# Every option of the native splice operator the qualification invokes. Archives
# record all of them, so a recipe never depends on a native default or on the
# harness that collected it.
SPLICE_OPTIONS = ("splices", "reference_segment", "method", "window", "taper")


def missing_splice_options(params: dict) -> list[str]:
    """Name the splice options an archived recipe leaves implicit."""
    return [name for name in SPLICE_OPTIONS if name not in params]


class MethodsSdkSplice(SpectraTransformerMixin):
    """Lower the SDK's wavelength fit input to the Methods axis keyword.

    The recipe carries the complete native invocation; this operator forwards
    it unchanged and supplies no default for any option. The SDK supplies nm
    wavelengths; ``axis_unit`` forwards the unit the recipe declares for them
    (records archived before it existed leave it unspecified, never guessed).
    """

    _requires_wavelengths = True

    def __init__(self, splices, reference_segment, method, window, taper, axis_unit=None):
        self.splices = splices
        self.reference_segment = reference_segment
        self.method = method
        self.window = window
        self.taper = taper
        self.axis_unit = axis_unit

    def fit(self, X, y=None, wavelengths=None):
        self.native_ = SpliceCorrection(
            splices=self.splices,
            reference_segment=self.reference_segment,
            method=self.method,
            window=self.window,
            taper=self.taper,
            **declared_unit(self.axis_unit, "nm"),
        ).fit(np.asarray(X, dtype=np.float64), axis=wavelengths)
        verify_declared_unit(self.native_, self.axis_unit)
        return self

    def _transform_impl(self, X, wavelengths):
        return self.native_.transform(np.asarray(X, dtype=np.float64))


def specdal_jump(rows, axis, splices, reference):
    import pandas as pd
    from specdal.operator import jump_correct

    values = [jump_correct(pd.Series(row, index=axis), splices, reference).tolist() for row in rows]
    return {"values": values, "specdal": version("specdal"), "pandas": version("pandas")}


class SpecdalReference(TransformerMixin, BaseEstimator):
    """Run specdal's adjacent-channel jump correction with the matching split convention."""

    def __init__(self, axis_nm, splices, reference_segment):
        self.axis_nm = axis_nm
        self.splices = splices
        self.reference_segment = reference_segment

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.asarray(
            specdal_jump(
                X.tolist(), self.axis_nm, self.splices, self.reference_segment
            )["values"]
        )


class SlopeBiasReference(TransformerMixin, BaseEstimator):
    """Fit one independent univariate calibration against the common target."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def fit(self, X, y):
        models = [LinearRegression().fit(channel[:, None], y) for channel in X.T]
        self.slopes_ = np.array([model.coef_[0] for model in models])
        self.intercepts_ = np.array([model.intercept_ for model in models])
        return self

    def transform(self, X):
        return X * self.slopes_ + self.intercepts_


class VectorizedSlopeBiasReference(SlopeBiasReference):
    """Solve all independent one-feature least-squares problems together."""

    def fit(self, X, y):
        mean = X.mean(axis=0)
        target = np.asarray(y, dtype=X.dtype).ravel()
        target_mean = target.mean()
        centered = X - mean
        variance = np.einsum("ij,ij->j", centered, centered)
        self.slopes_ = np.divide(
            centered.T @ (target - target_mean), variance,
            out=np.zeros_like(variance), where=variance != 0,
        )
        self.intercepts_ = target_mean - mean * self.slopes_
        return self


class Float64Transformer(TransformerMixin, BaseEstimator):
    """Run both transform alternatives in binary64 on identical SDK inputs."""

    # Set to a list to record the binary64 inputs that the SDK hands to fit and transform.
    input_digests: list[dict] | None = None

    def __init__(self, transformer, orient_components=False):
        self.transformer = transformer
        self.orient_components = orient_components

    def __sklearn_tags__(self):
        from sklearn.utils import get_tags

        tags = super().__sklearn_tags__()
        tags.target_tags.required = get_tags(self.transformer).target_tags.required
        return tags

    @classmethod
    def _record(cls, call: str, values: np.ndarray) -> None:
        if cls.input_digests is not None:
            cls.input_digests.append(
                {
                    "call": call,
                    "shape": list(values.shape),
                    "raw_f64le_sha256": hashlib.sha256(
                        np.ascontiguousarray(values, dtype="<f8").tobytes()
                    ).hexdigest(),
                }
            )

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=np.float64)
        type(self)._record("fit", values)
        self.transformer_ = clone(self.transformer).fit(values, y)
        if self.orient_components:
            scores = self.transformer_.transform(values)
            largest = scores[
                np.argmax(np.abs(scores), axis=0), np.arange(scores.shape[1])
            ]
            self.signs_ = np.copysign(1, largest)
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=np.float64)
        type(self)._record("transform", values)
        values = self.transformer_.transform(values)
        return values * self.signs_ if self.orient_components else values


def gradient(X, *, order, delta, edge_order, axis):
    """Apply the NumPy gradient operator once per requested derivative order."""
    for _ in range(order):
        X = np.gradient(X, delta, axis=axis, edge_order=edge_order)
    return X


def norris_williams(X, *, segment, gap, derivative_order, delta, axis):
    """Independent nearest-boundary segment smoothing and centered gap derivative."""
    stencil = np.zeros(2 * gap + 1)
    stencil[[0, -1]] = np.array([1.0, -1.0]) / (2 * gap * delta)
    for _ in range(derivative_order):
        X = uniform_filter1d(X, size=segment, axis=axis, mode="nearest")
        X = convolve1d(X, stencil, axis=axis, mode="nearest")
    return X


def robust_normal_variate(X, *, with_center, with_scale, k, axis):
    """Median-centered MAD, or median absolute magnitude for uncentered fitting."""
    output = X - np.median(X, axis=axis, keepdims=True) if with_center else X
    if not with_scale:
        return output
    scale = (
        np.expand_dims(median_abs_deviation(X, axis=axis), axis)
        if with_center
        else np.median(np.abs(X), axis=axis, keepdims=True)
    )
    return output / np.where(scale == 0, 1, k * scale)


def reflectance_to_km(X, *, is_percent, epsilon, axis):
    fraction = X / 100 if is_percent else X
    reflectance = np.clip(fraction, epsilon, 1 - epsilon)
    return (1 - reflectance) ** 2 / (2 * reflectance)


def km_to_reflectance(X, *, is_percent, axis):
    # The reciprocal form is the physical root of the reflectance quadratic.
    reflectance = 1 / (1 + X + np.sqrt(X * (X + 2)))
    return reflectance * (100 if is_percent else 1)


class LeastSquaresMSC(TransformerMixin, BaseEstimator):
    """Fit the mean calibration spectrum and regress each evaluation spectrum on it."""

    def fit(self, X, y=None):
        center = X.mean(axis=0)
        self.design_ = np.column_stack((np.ones(center.size), center))
        return self

    def transform(self, X):
        offset, slope = lstsq(self.design_, X.T, lapack_driver="gelsd")[0]
        return (X - offset[:, None]) / slope[:, None]


class OSCReference(TransformerMixin, BaseEstimator):
    """Fit supervised orthogonal projections using PLS1 and least squares."""

    def __init__(self, n_components):
        self.n_components = n_components

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.target_tags.required = True
        return tags

    def fit(self, X, y):
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0, ddof=1)
        train = (X - self.mean_) / self.scale_
        pls = PLSRegression(n_components=1, scale=False).fit(train, y)
        predictive = pls.x_weights_[:, 0]
        self.projections_ = []
        for iteration in range(self.n_components):
            if iteration:
                pls.fit(train, y)
            loading = pls.x_loadings_[:, 0]
            orthogonal = loading - np.dot(loading, predictive) * predictive
            orthogonal /= np.linalg.norm(orthogonal)
            scores = (train @ orthogonal)[:, None]
            coef = LinearRegression(fit_intercept=False).fit(scores, train).coef_[:, 0]
            train -= scores * coef
            self.projections_.append((orthogonal, coef))
        return self

    def transform(self, X):
        test = (X - self.mean_) / self.scale_
        for orthogonal, coef in self.projections_:
            test -= (test @ orthogonal)[:, None] * coef
        return test * self.scale_ + self.mean_


class BlockRmsReference(TransformerMixin, BaseEstimator):
    """Scale by the root mean squared Euclidean norm of calibration rows."""

    def fit(self, X, y=None):
        self.scale_ = np.linalg.norm(X) / np.sqrt(len(X))
        return self

    def transform(self, X):
        return X / (self.scale_ or 1.0)


class CalibrationColumnL2(TransformerMixin, BaseEstimator):
    """Use the L2 norm of each calibration feature as its held-out scale."""

    def fit(self, X, y=None):
        self.scale_ = calibration_column_norms(X)
        return self

    def transform(self, X):
        return X / self.scale_


class SklearnCalibrationColumnL2(TransformerMixin, BaseEstimator):
    """Apply the scales returned by sklearn's dense column normalization."""

    def __init__(self, axis: int = 0):
        self.axis = axis

    def fit(self, X, y=None):
        _, self.scale_ = sklearn_normalize(X, axis=self.axis, return_norm=True)
        return self

    def transform(self, X):
        return X / self.scale_


class LogReference(TransformerMixin, BaseEstimator):
    """Fit the offset to calibration and apply the prescribed logarithm domain."""

    def __init__(self, base, offset, auto_offset, min_value):
        self.base = base
        self.offset = offset
        self.auto_offset = auto_offset
        self.min_value = min_value

    def fit(self, X, y=None):
        self.offset_ = fitted_log_offset(X, self.offset, self.auto_offset, self.min_value)
        return self

    def transform(self, X):
        return log_with_offset(X, self.offset_, self.base, self.min_value)


class WindowedMSCReference(TransformerMixin, BaseEstimator):
    """Compute each independent window regression with an SVD least-squares solve."""

    def __init__(self, window_size, localized, use_numpy=False):
        self.window_size = window_size
        self.localized = localized
        self.use_numpy = use_numpy

    def fit(self, X, y=None):
        self.reference_ = X.mean(axis=0)
        return self

    def transform(self, X):
        width = X.shape[1]
        corrected = np.empty_like(X)
        if self.localized:
            half = self.window_size // 2
            windows = (
                (slice(max(0, j - half), j + half + 1), slice(j, j + 1))
                for j in range(width)
            )
        else:
            windows = (
                (slice(j, j + self.window_size), slice(j, j + self.window_size))
                for j in range(0, width, self.window_size)
            )
        for fit, apply in windows:
            center = self.reference_[fit]
            design = np.column_stack((np.ones(center.size), center))
            target = X[:, fit].T
            solution = (np.linalg.lstsq(design, target, rcond=None) if self.use_numpy
                        else lstsq(design, target, lapack_driver="gelsd"))
            offset, slope = solution[0]
            corrected[:, apply] = (X[:, apply] - offset[:, None]) / slope[:, None]
        return corrected


class EMSCReference(TransformerMixin, BaseEstimator):
    """Solve the mean-spectrum, constant and polynomial basis (Martens and Stark) by SVD."""

    def __init__(self, degree):
        self.degree = degree

    def fit(self, X, y=None):
        self.polynomials_ = np.vander(
            np.linspace(-1.0, 1.0, X.shape[1]), N=self.degree + 1, increasing=True
        )
        self.design_ = np.column_stack((X.mean(axis=0), self.polynomials_))
        return self

    def transform(self, X):
        coefficients = lstsq(self.design_, X.T, lapack_driver="gelsd")[0]
        return (X - (self.polynomials_ @ coefficients[1:]).T) / coefficients[0, :, None]


def weighted_snv_reference(X, *, weights, ddof=0, eps=1e-12, axis):
    center = np.average(X, weights=weights, axis=axis, keepdims=True)
    residual = X - center
    variance = np.average(residual**2, weights=weights, axis=axis, keepdims=True)
    width = X.shape[axis]
    if width > ddof:
        variance *= width / (width - ddof)
    return residual / np.sqrt(np.maximum(variance, eps))


class CorrelationWeightedSNVReference(TransformerMixin, BaseEstimator):
    """Weight bands by the magnitude of their correlation with the row mean."""

    def __init__(self, eps=1e-12):
        self.eps = eps

    def fit(self, X, y=None):
        row_means = X.mean(axis=1)
        correlations = np.corrcoef(X.T, row_means)[-1, :-1]
        self.weights_ = np.maximum(np.nan_to_num(np.abs(correlations)), self.eps)
        return self

    def transform(self, X):
        return weighted_snv_reference(X, weights=self.weights_, eps=self.eps, axis=1)


def local_snv_reference(X, *, window, pad_mode, constant_value, axis):
    half = window // 2
    kwargs = {"constant_values": constant_value} if pad_mode == "constant" else {}
    padded = np.pad(X, ((0, 0), (half, half)), mode=pad_mode, **kwargs)
    windows = sliding_window_view(padded, window, axis=axis)
    shifted = windows - X[..., None]
    scales = shifted.std(axis=-1)
    return -shifted.mean(axis=-1) / np.where(scales == 0, 1, scales)


def piecewise_snv_reference(X, *, window_size, ddof, eps, axis):
    bands = np.split(X, np.arange(window_size, X.shape[axis], window_size), axis=axis)
    return np.concatenate(
        [
            (band - band.mean(axis=axis, keepdims=True))
            / np.maximum(
                band.std(
                    axis=axis,
                    ddof=ddof if band.shape[axis] > ddof else 0,
                    keepdims=True,
                ),
                eps,
            )
            for band in bands
        ],
        axis=axis,
    )


def area_normalization_reference(X, *, method, axis):
    area = (
        trapezoid(X, axis=axis)
        if method == "trapz"
        else (np.abs(X) if method == "abs_sum" else X).sum(axis=axis)
    )
    return X / np.expand_dims(np.where(np.abs(area) < 1e-10, 1, area), axis)


PYBASELINES_METHODS = {
    f"pybaselines.Baseline.{method}": method
    for method in ("asls", "arpls", "airpls", "beads", "iasls", "modpoly", "imodpoly", "snip")
}


def subtract_pybaselines(X, *, method, params):
    """Subtract the independently estimated baseline of each input spectrum."""
    from pybaselines import Baseline

    fit = getattr(Baseline(), method)
    return np.array([row - fit(row, **params)[0] for row in X])


def subtract_rolling_ball(X, *, half_window, smooth_half_window, axis):
    """Use a grayscale opening and average over the available bands at each edge."""
    window = 2 * half_window + 1
    opening = grey_opening(X, size=(1, window), mode="nearest", axes=(0, axis))
    smooth_width = 2 * smooth_half_window + 1
    support = uniform_filter1d(np.ones(X.shape[axis]), smooth_width, mode="constant")
    baseline = uniform_filter1d(opening, smooth_width, axis=axis, mode="constant")
    return X - baseline / support


def baseline_rolling_ball_reference(X, *, half_window, smooth_half_window, axis):
    from benchmarks.cross_binding.model_references.rolling_ball import (
        baseline_rolling_ball,
    )

    return baseline_rolling_ball(
        X, half_window=half_window, smooth_half_window=smooth_half_window, axis=axis
    )[0]


def wavelet_denoise_reference(X, *, family, mode, level, axis):
    """Execute the same PyWavelets policy in the SDK and the direct witness."""
    return worker_module().wavelet_denoise(X, family=family, mode=mode, level=level, axis=axis)


def digitize_reference(X, *, edges, axis):
    return np.digitize(X, edges, right=False)


def align_reference(X, *, reference, max_shift, interval_size=None, axis, tie_break="first_lag"):
    """Match shifts by directly correlating edge-padded spectra in each interval."""
    width = X.shape[axis]
    interval = interval_size or width
    reference = np.asarray(reference)
    bands = []
    for start in range(0, width, interval):
        segment = reference[start : start + interval]
        if len(segment) == 1:
            bands.append(X[:, start : start + 1])
            continue
        rows = np.pad(
            X[:, start : start + interval],
            ((0, 0), (max_shift, max_shift)),
            mode="edge",
        )
        scores = [
            correlate(row, segment - segment.mean(), mode="valid", method="direct")
            for row in rows
        ]
        if tie_break == "last_lag":
            lags = 2 * max_shift - np.argmax(np.asarray(scores)[:, ::-1], axis=1)
        else:
            lags = np.argmax(scores, axis=1)
        bands.append(
            np.stack(
                [
                    row[lag : lag + len(segment)]
                    for row, lag in zip(rows, lags, strict=True)
                ]
            )
        )
    return np.hstack(bands)


def icoshift_reference(X, *, reference, max_shift, interval_size, axis):
    """icoshift 3.0 interval step: zero-padded raw cross-product, first maximum, previous-point filling."""
    width = X.shape[axis]
    reference = np.asarray(reference)
    out = np.empty_like(X, dtype=np.float64)
    for start in range(0, width, interval_size):
        stop = min(start + interval_size, width)
        target, size = reference[start:stop], stop - start
        for i, row in enumerate(X[:, start:stop]):
            full = correlate(row, target, mode="full", method="direct")
            shift = int(np.argmax(full[size - 1 - max_shift : size + max_shift])) - max_shift
            out[i, start:stop] = row[np.clip(np.arange(size) + shift, 0, size - 1)]
    return out


def gate_reference(X, *, gating_mode, axis):
    if gating_mode == "hard":
        return X.copy()
    padded = np.pad(X, ((0, 0), (1, 1)))
    centered = (padded[:, 2:] - padded[:, :-2]) / 2
    return (X + centered) / 2


def finite_difference_reference(X, *, order, delta, axis):
    return np.diff(X, n=order, axis=axis) / delta**order


def positional_crop_reference(X, *, start, end, axis):
    return positional_crop(X, start, end)


def positional_resample_reference(X, *, num_samples, axis):
    source = np.linspace(0, 1, X.shape[axis])
    target = np.linspace(0, 1, num_samples)
    return interp1d(source, X, kind="linear", axis=axis, assume_sorted=True)(target)


def fractional_bank_reference(X, *, kernel_size, alphas, sigmas, axis):
    offsets = np.arange(1, kernel_size // 2 + 1)
    bands = []
    for order, scale in product(alphas, sigmas):
        distances = offsets * scale
        envelope = np.exp(-(distances**2) / 18)
        if order < 0.1:
            kernel = np.r_[envelope[::-1], 1.0, envelope]
        else:
            positive = envelope * (distances + 1e-8) ** order
            kernel = np.r_[-positive[::-1], 0.0, positive]
        weights = kernel / (np.linalg.norm(kernel, ord=1) + 1e-8)
        bands.append(convolve1d(X, weights, axis=axis, mode="nearest"))
    return np.concatenate(bands, axis=axis)


def wavelet_coefficients(X, *, family, mode, axis):
    import pywt

    return np.concatenate(pywt.dwt(X, family, mode, axis=axis), axis=axis)


def wavelet_statistics(X, *, family, mode, max_level, axis):
    import pywt

    features = []
    level = min(max_level, pywt.dwt_max_level(X.shape[axis], family))
    for band in pywt.wavedec(X, family, mode, level=level, axis=axis):
        power = band**2
        features.extend(
            (
                band.mean(axis),
                band.std(axis),
                power.sum(axis),
                entropy(power, axis=axis),
            )
        )
    return np.column_stack(features)


class WaveletProjection(TransformerMixin, BaseEstimator):
    """Fit PCA or uncentered truncated SVD on the full wavelet coefficient matrix."""

    def __init__(self, family, mode, max_level, n_components, center):
        self.family = family
        self.mode = mode
        self.max_level = max_level
        self.n_components = n_components
        self.center = center

    def _coefficients(self, X):
        import pywt

        level = min(self.max_level, pywt.dwt_max_level(X.shape[1], self.family))
        return np.concatenate(
            pywt.wavedec(X, self.family, self.mode, level=level), axis=1
        )

    def fit(self, X, y=None):
        self.model_ = (
            PCA(n_components=self.n_components, svd_solver="full")
            if self.center
            else TruncatedSVD(
                n_components=self.n_components, algorithm="arpack", random_state=20
            )
        )
        self.model_.fit(self._coefficients(X))
        return self

    def transform(self, X):
        return self.model_.transform(self._coefficients(X))


def dtw_reference(X, *, reference, axis):
    return exhaustive_dtw(np.asarray(reference), X)


def dtw_dynamic_reference(X, *, reference, axis):
    """Evaluate the same absolute-cost alignments with dynamic programming."""
    reference = np.asarray(reference)
    width = reference.size
    aligned = np.empty_like(X)
    for row_index, row in enumerate(X):
        point_cost = np.abs(reference[:, None] - row)
        cost = np.full((width + 1, width + 1), np.inf)
        cost[0, 0] = 0
        for i in range(1, width + 1):
            for j in range(1, width + 1):
                cost[i, j] = point_cost[i - 1, j - 1] + min(
                    cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1],
                )
        path = []
        i = j = width
        while i and j:
            path.append((i - 1, j - 1))
            diagonal, above, left = cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]
            if diagonal <= min(above, left):
                i, j = i - 1, j - 1
            elif above <= left:
                i -= 1
            else:
                j -= 1
        source, target = np.asarray(path[::-1]).T
        aligned[row_index] = np.bincount(source, weights=row[target]) / np.bincount(source)
    return aligned


def cow_reference(X, *, reference, interval_size, max_shift, axis):
    return exhaustive_cow(np.asarray(reference), X, interval_size, max_shift)


def beads_toolbox_reference(X, *, axis):
    values, _, _ = octave_beads(X)
    return values


def _claimed(symbol: str, X, options: dict):
    """Run the identity-proof claim ``symbol`` on the block this SDK step transforms."""
    # Both claims read the evaluation block only: neither an astropy unit conversion nor the explicit white/dark pair of
    # the MinMaxScaler has a state fitted on the calibration rows, so the stateless SDK step is the same call.
    return worker_module().CLAIMS[symbol]["call"](None, X, options)


def astropy_dimensionless_to_percent(X, *, axis, **options):
    return _claimed("astropy.units dimensionless to percent", X, options)


def astropy_percent_to_dimensionless(X, *, axis, **options):
    return _claimed("astropy.units percent to dimensionless", X, options)


def astropy_dimensionless_to_dex(X, *, axis, **options):
    return _claimed(ASTROPY_RAW_ABSORBANCE, X, options)


def astropy_floored_dimensionless_to_dex(X, *, axis, **options):
    return _claimed(ASTROPY_FLOORED_ABSORBANCE, X, options)


def astropy_dex_to_dimensionless(X, *, axis, **options):
    return _claimed("astropy.units dex to dimensionless", X, options)


def min_max_scaler_white_dark(X, *, axis, **options):
    return _claimed("sklearn.preprocessing.MinMaxScaler", X, options)


# SDK reference nodes that are the third-party callable the identity proof names, not an equation for it. The claim
# table of the proof worker owns the call (units, calibration pair, option checks): the proof's standalone witness and the
# SDK run execute the same code, and the label of a node is the one its claim attests.
CLAIMED_REFERENCES = {
    "astropy.units dimensionless to percent": astropy_dimensionless_to_percent,
    "astropy.units percent to dimensionless": astropy_percent_to_dimensionless,
    ASTROPY_RAW_ABSORBANCE: astropy_dimensionless_to_dex,
    ASTROPY_FLOORED_ABSORBANCE: astropy_floored_dimensionless_to_dex,
    "astropy.units dex to dimensionless": astropy_dex_to_dimensionless,
    "sklearn.preprocessing.MinMaxScaler (white and dark reference rows)": min_max_scaler_white_dark,
}


TIMING_SPECTRAL_REFERENCES = {
    "preprocessing.alignment.dtw_align": "NumPy dynamic programming (DTW)",
    "preprocessing.transfer.slope_bias": "NumPy vectorized per-feature least squares",
}

REFERENCE_FUNCTIONS = {
    "numpy.pad (hard/soft operator gate)": gate_reference,
    "numpy.concatenate (ordered interval slices)": intervals_reference,
    "numpy.diff": finite_difference_reference,
    "numpy slicing (NumPy)": positional_crop_reference,
    POSITIONAL_CROP_REFERENCE: positional_crop_reference,
    "scipy.interpolate.interp1d (normalized position)": positional_resample_reference,
    "scipy.ndimage.convolve1d (fractional filter bank)": fractional_bank_reference,
    "pywt.dwt": wavelet_coefficients,
    "pywt.wavedec+scipy.stats.entropy": wavelet_statistics,
    "NumPy exhaustive monotone paths (DTW)": dtw_reference,
    TIMING_SPECTRAL_REFERENCES["preprocessing.alignment.dtw_align"]: dtw_dynamic_reference,
    "NumPy exhaustive layouts (COW)": cow_reference,
    "BEADS toolbox.beads": beads_toolbox_reference,
    "numpy.digitize": digitize_reference,
    "scipy.signal.correlate": align_reference,
    "scipy.signal.correlate (icoshift 3.0 interval rule)": icoshift_reference,
    "numpy.average (weighted SNV)": weighted_snv_reference,
    "pywt.wavedec+pywt.threshold+pywt.waverec": wavelet_denoise_reference,
    "numpy.pad+numpy.lib.stride_tricks.sliding_window_view": local_snv_reference,
    "numpy.split+numpy.mean+numpy.std": piecewise_snv_reference,
    "numpy.sum": area_normalization_reference,
    "numpy.abs+numpy.sum": area_normalization_reference,
    "scipy.integrate.trapezoid": area_normalization_reference,
    "scipy.ndimage.gaussian_filter1d": gaussian_filter1d,
    "scipy.signal.savgol_filter": savgol_filter,
    "numpy.gradient": gradient,
    "numpy.mean+numpy.std": standard_normal_variate,
    "scipy.stats.median_abs_deviation+numpy.median": robust_normal_variate,
    **CLAIMED_REFERENCES,
    "Kubelka–Munk equation (NumPy)": reflectance_to_km,
    "Inverse Kubelka–Munk equation (NumPy)": km_to_reflectance,
    "scipy.ndimage.uniform_filter1d+scipy.ndimage.convolve1d": norris_williams,
    "scipy.ndimage.grey_opening+scipy.ndimage.uniform_filter1d": subtract_rolling_ball,
    "baseline::baseline.rollingBall": baseline_rolling_ball_reference,
    "scipy.signal.detrend": detrend,
    "sklearn.preprocessing.scale": sklearn_scale,
}


@register_controller
class CaptureSpectra(OperatorController):
    captured = None

    @classmethod
    def matches(cls, step, operator, keyword):
        return keyword == CAPTURE

    @classmethod
    def use_multi_source(cls):
        return True

    def execute(self, step_info, dataset, context, runtime_context, **kwargs):
        selector = context.with_partition("test").selector
        ids = dataset.metadata(selector, columns=["sample_id"])["sample_id"].to_list()
        values = dataset.x(selector)
        kind = step_info.original_step[CAPTURE]
        if kind in POSITIONAL_OUTPUT_UNITS:
            if kind == "component_scores":
                if dataset.headers(0) is not None:
                    raise ValueError(
                        "Component scores must not inherit spectral coordinates"
                    )
            elif kind == "ordinal_bin_indices":
                if not np.all((values >= 0) & (values == np.trunc(values))):
                    raise ValueError("Ordinal bin indices must be nonnegative integers")
            elif dataset.header_unit(0) != "index":
                raise ValueError("Feature output requires a positional input axis")
            output = positional_output(kind, ids, values)
        else:
            unit = dataset.header_unit(0)
            if unit == UNIT:
                axis, accessor = dataset.wavelengths_cm1(), "wavelengths_cm1"
            elif unit == "nm":
                axis, accessor = dataset.wavelengths_nm(), "wavelengths_nm"
            else:
                raise ValueError(
                    f"Expected physical spectral coordinates, found {unit}"
                )
            output = spectra(ids, axis, values, f"SDK SpectroDataset.{accessor}()")
            output["axis_unit"] = unit
        type(self).captured = output
        return context, None


def spectra(ids: list[str], axis, values, axis_provenance: str) -> dict:
    values = np.asarray(values)
    if values.shape != (len(ids), len(axis)) or not np.isfinite(values).all():
        raise ValueError(
            "Spectral result must have one finite value per sample and axis position"
        )
    return {
        "name": "spectra",
        "sample_ids": ids,
        "axis": np.asarray(axis).tolist(),
        "axis_unit": UNIT,
        "axis_provenance": axis_provenance,
        "dtype": str(values.dtype),
        "shape": list(values.shape),
        "values": values.tolist(),
    }


def transform_estimator(symbol: str, params: dict):
    """Construct one named transform alternative from its recipe parameters."""
    if symbol in PYBASELINES_METHODS:
        return FunctionTransformer(
            subtract_pybaselines,
            kw_args={"method": PYBASELINES_METHODS[symbol], "params": params},
        )
    if symbol in REFERENCE_FUNCTIONS:
        return FunctionTransformer(
            REFERENCE_FUNCTIONS[symbol], kw_args={**params, "axis": 1}
        )
    operator = {
        "nirs4all.operators.transforms.Resampler": Resampler,
        "MethodsSdkResampler": MethodsSdkResampler,
        "sklearn.preprocessing.KBinsDiscretizer": KBinsDiscretizer,
        "n4m.roles.IntegerKBinsDiscretizer": IntegerKBinsDiscretizer,
        "n4m.roles.RangeDiscretizer": RangeDiscretizer,
        "n4m.roles.CrossCorrelationAlignment": CrossCorrelationAlignment,
        "n4m.roles.IcoshiftAlignment": IcoshiftAlignment,
        "sklearn.preprocessing.StandardScaler": StandardScaler,
        "sklearn.preprocessing.MinMaxScaler": MinMaxScaler,
        "sklearn.preprocessing.Normalizer": Normalizer,
        "sklearn.preprocessing.normalize": SklearnCalibrationColumnL2,
        "sklearn.cross_decomposition.PLSRegression+LinearRegression (OSC)": OSCReference,
        "n4m.roles.OSC": OSC,
        "numpy.linalg.norm (block RMS)": BlockRmsReference,
        "numpy.linalg.norm": CalibrationColumnL2,
        FITTED_LOG_REFERENCE: LogReference,
        "scipy.linalg.lstsq (windowed MSC)": WindowedMSCReference,
        "scipy.linalg.lstsq (EMSC)": EMSCReference,
        "numpy.corrcoef+numpy.average (correlation-weighted SNV)": CorrelationWeightedSNVReference,
        "n4m.roles.BlockRms": BlockRms,
        "n4m.roles.LogTransform": LogTransform,
        "n4m.roles.PiecewiseMSC": PiecewiseMSC,
        "n4m.roles.LocalizedMSC": LocalizedMSC,
        "n4m.roles.EMSC": EMSC,
        "n4m.roles.CorrelationWeightedSNV": CorrelationWeightedSNV,
        "n4m.roles.WeightedSNV": WeightedSNV,
        "n4m.roles.ReflectanceFromReferences": ReflectanceFromReferences,
        "n4m.roles.StandardScale": StandardScale,
        "pywt.wavedec+sklearn.decomposition": WaveletProjection,
        "n4m.roles.Haar": Haar,
        "n4m.roles.Wavelet": Wavelet,
        "n4m.roles.WaveletFeatures": WaveletFeatures,
        "n4m.roles.WaveletPCA": WaveletPCA,
        "n4m.roles.WaveletSVD": WaveletSVD,
        "MethodsSdkSplice": MethodsSdkSplice,
        "specdal.operator.jump_correct": SpecdalReference,
        "n4m.roles.SlopeBiasCorrection": SlopeBiasCorrection,
        "sklearn.linear_model.LinearRegression (per channel)": SlopeBiasReference,
        TIMING_SPECTRAL_REFERENCES["preprocessing.transfer.slope_bias"]: VectorizedSlopeBiasReference,
        "n4m.roles.CropTransformer": CropTransformer,
        "n4m.roles.Derivate": Derivate,
        "n4m.roles.ResampleTransformer": ResampleTransformer,
        "n4m.roles.FCKStaticTransformer": FCKStaticTransformer,
        "n4m.roles.AOMPreprocessing": AOMPreprocessing,
        "n4m.roles.IntervalGenerator": IntervalGenerator,
        "n4m.roles.BaselineCenter": BaselineCenter,
        "sklearn.decomposition.PCA": PCA,
        "sklearn.decomposition.TruncatedSVD": TruncatedSVD,
        "n4m.roles.FlexiblePCA": FlexiblePCA,
        "n4m.roles.FlexibleSVD": FlexibleSVD,
        "n4m.roles.BEADS": BEADS,
        "n4m.roles.DynamicTimeWarpingAlignment": DynamicTimeWarpingAlignment,
        "n4m.roles.CorrelationOptimizedWarping": CorrelationOptimizedWarping,
        "n4m.roles.AsLS": AsLS,
        "n4m.roles.ArPLS": ArPLS,
        "n4m.roles.AirPLS": AirPLS,
        "n4m.roles.IAsLS": IAsLS,
        "n4m.roles.ModPoly": ModPoly,
        "n4m.roles.IModPoly": IModPoly,
        "n4m.roles.Detrend": Detrend,
        "n4m.roles.RollingBall": RollingBall,
        "n4m.roles.SNIP": SNIP,
        "n4m.roles.Normalize": Normalize,
        "n4m.roles.RowL2Normalize": RowL2Normalize,
        "n4m.roles.SNV": SNV,
        "n4m.roles.LSNV": LSNV,
        "n4m.roles.PiecewiseSNV": PiecewiseSNV,
        "n4m.roles.AreaNormalization": AreaNormalization,
        "n4m.roles.MSC": MSC,
        "scipy.linalg.lstsq (gelsd, MSC)": LeastSquaresMSC,
        "n4m.roles.RNV": RNV,
        "n4m.roles.SimpleScale": SimpleScale,
        "n4m.roles.FractionToPercent": FractionToPercent,
        "n4m.roles.PercentToFraction": PercentToFraction,
        "n4m.roles.ToAbsorbance": ToAbsorbance,
        "n4m.roles.FromAbsorbance": FromAbsorbance,
        "n4m.roles.KubelkaMunk": KubelkaMunk,
        "n4m.roles.FromKubelkaMunk": FromKubelkaMunk,
        "n4m.roles.Gaussian": Gaussian,
        "n4m.roles.SavitzkyGolay": SavitzkyGolay,
        "n4m.roles.FirstDerivative": FirstDerivative,
        "n4m.roles.SecondDerivative": SecondDerivative,
        "n4m.roles.NorrisWilliams": NorrisWilliams,
        "n4m.roles.WaveletDenoise": WaveletDenoise,
    }[symbol]
    if operator is MinMaxScaler and isinstance(params.get("feature_range"), list):
        # JSON recipes and archives carry the range as an array.
        params = {**params, "feature_range": tuple(params["feature_range"])}
    if operator is MethodsSdkSplice and (missing := missing_splice_options(params)):
        # Archives collected before the options were recorded gave the native
        # operator defaults the archive does not attest, so refuse to infer them.
        raise ValueError(
            f"The archived splice recipe omits {missing}; its native invocation is "
            "not recorded, so it cannot be replayed faithfully"
        )
    return operator(**params)


def sdk_transform(
    scenario: str, inputs: dict, recipe: dict, *, estimator_factory=transform_estimator,
) -> tuple[dict, dict, float]:
    """Run the recipe through ``nirs4all.run``; inside ``attesting`` the run also records the callables it invoked."""
    with observe_sdk_run(recipe, (REFERENCE_FUNCTIONS,)) as observed:
        output, route, elapsed = _sdk_transform(scenario, inputs, recipe, estimator_factory=estimator_factory)
    observed.attach(route)
    return output, route, elapsed


def _sdk_transform(
    scenario: str, inputs: dict, recipe: dict, *, estimator_factory=transform_estimator,
) -> tuple[dict, dict, float]:
    if "controller" in recipe["pipeline"][0]:
        # Paired-domain, external-parameter, axis-conversion and encoding
        # archives carry their SDK controller; replay them through its owner.
        from benchmarks.cross_binding.run_domain_transform_qualification import (
            sdk_run,
        )

        return sdk_run(scenario, inputs, recipe)
    dataset = SpectroDataset(scenario)
    for partition, role in (("train", "fit"), ("test", "evaluate")):
        block = inputs[role]
        values = np.asarray(block["x"], dtype=block.get("x_dtype"))
        dataset.add_samples(
            values,
            indexes={"partition": partition},
            headers=[str(v) for v in block["axis"]],
            header_unit=block["axis_unit"],
        )
        # Unsupervised graphs still require bookkeeping targets in the SDK.
        target = block.get("y")
        dataset.add_targets(
            np.asarray(target, dtype=float)
            if target is not None
            else np.arange(len(block["x"]), dtype=float)
        )
        dataset.add_metadata(np.array(block["sample_ids"])[:, None], ["sample_id"])
        if "x_dtype" in block:
            stored = dataset.x({"partition": partition})
            if stored.dtype != values.dtype or not np.array_equal(stored, values):
                raise ValueError(
                    f"{scenario}: SDK changed the {role} input values or dtype"
                )

    transform, observer = recipe["pipeline"]
    estimator = estimator_factory(transform["operator"], transform["params"])
    output_kind = observer.get("params", {}).get("output", True)
    if recipe.get("compute_dtype") == "float64" and not isinstance(
        estimator, SpectraTransformerMixin
    ):
        estimator = Float64Transformer(
            estimator, orient_components=output_kind == "component_scores"
        )
    CaptureSpectra.captured = None
    with (
        TemporaryDirectory() as workspace,
        warnings.catch_warnings(record=True) as caught,
        redirect_stdout(sys.stderr),
    ):
        warnings.simplefilter("always")
        recipe_path = Path(workspace) / "pipeline.json"
        execution = write_sdk_pipeline(recipe_path, [estimator, {observer["operator"]: output_kind}])
        started = perf_counter()
        _, receipt = run_sdk_strict(
            str(recipe_path),
            dataset,
            engine=recipe.get("engine", SDK_ENGINE),
            workspace_path=workspace,
            save_artifacts=False,
            save_charts=False,
            refit=False,
            verbose=0,
        )
        # Stop before the harness removes its temporary workspace, as the other
        # public SDK drivers do: that cleanup is not part of the SDK run.
        elapsed_ms = (perf_counter() - started) * 1000
    if any(warning.category.__name__ == "LegacyEngineUsageWarning" for warning in caught):
        raise RuntimeError("The SDK reported a legacy execution during a strict DAG-ML run")
    if CaptureSpectra.captured is None:
        raise RuntimeError("The strict SDK route did not collect held-out spectra")
    route = {**receipt, "sdk_execution": execution}
    return CaptureSpectra.captured, route, elapsed_ms


def measure(
    scenario: str,
    source: list[float],
    target: list[float],
    train: list[list[float]],
    test: list[list[float]],
    native_runtime: dict,
    sdk_runtime: dict,
    probe: Path,
    library: Path,
) -> dict:
    inputs = {
        role: {
            "sample_ids": [f"{scenario}-{role}-{i + 1}" for i in range(len(values))],
            "x": values,
            "axis": source,
            "axis_unit": UNIT,
        }
        for role, values in (("fit", train), ("evaluate", test))
    }
    ids = inputs["evaluate"]["sample_ids"]
    params = {"target_wavelengths": target, "method": "linear", "bounds_error": True}
    # The Methods runs record the calibration unit of the source axis (the
    # fixture and the SDK controller both supply cm-1); SciPy has no such option.
    declared = {**params, "axis_unit": UNIT}
    independent = make_interp_spline(source, np.asarray(test), k=1, axis=1)
    reference = spectra(
        ids,
        target,
        independent(target, extrapolate=False),
        "SciPy evaluation coordinates",
    )
    method = MethodsResampler(**declared).fit(train, axis=source)
    verify_declared_unit(method, UNIT)
    if not np.array_equal(method.fit_result_["axis"].ravel(), target):
        raise ValueError(f"{scenario}: the published output axis differs from the control grid")
    binding = spectra(
        ids,
        method.get_params()["target_wavelengths"],
        method.transform(test),
        "Methods Resampler declared target grid",
    )
    values, elapsed = probe_transform(
        probe,
        library,
        native_runtime["library_revision"],
        n4m.version(),
        METHOD,
        declared,
        np.asarray(train),
        np.asarray(test),
        None,
        np.asarray(source),
        False,
    )
    native = spectra(
        ids, target, values, "Target grid supplied to the direct C ABI resampler"
    )
    runs = [
        {
            "mode": "out-n4a",
            "role": role,
            "runtime": {**runtime, "implementation": operator},
            "recipe": {
                "language": language,
                "pipeline": [
                    {"id": "transform", "operator": operator, "params": parameters}
                ],
            },
            "outputs": [output],
        }
        for role, language, operator, parameters, runtime, output in (
            (
                "reference",
                "Python",
                "scipy.interpolate.make_interp_spline",
                {"target_wavelengths": target, "k": 1, "axis": 1, "extrapolate": False},
                {
                    "python": platform.python_version(),
                    "scipy": version("scipy"),
                    "numpy": version("numpy"),
                },
                reference,
            ),
            (
                "native",
                "C++",
                SYMBOL,
                declared,
                {
                    **native_runtime,
                    "endpoint_sha256": hashlib.sha256(probe.read_bytes()).hexdigest(),
                    "elapsed_ms": elapsed,
                    "timing_scope": TIMING_SCOPE,
                },
                native,
            ),
            (
                "binding",
                "Python",
                "n4m.roles.Resampler",
                declared,
                {
                    **native_runtime,
                    "python": platform.python_version(),
                    "numpy": version("numpy"),
                },
                binding,
            ),
        )
    ]
    template = {
        "language": "Python",
        "pipeline": [
            {"id": "transform"},
            {
                "id": "capture",
                "operator": CAPTURE,
                "params": {"partition": "test", "source": 0},
            },
        ],
    }
    alternatives = [
        {
            "id": name,
            "role": role,
            "implementation": {"operator": operator, "params": operator_params},
        }
        for name, role, operator, operator_params in (
            (
                "python-reference",
                "reference",
                "nirs4all.operators.transforms.Resampler",
                params,
            ),
            ("python-binding", "binding", "MethodsSdkResampler", declared),
        )
    ]
    for planned in recipe_alternatives(template, "transform", alternatives):
        sdk_output, route, elapsed = sdk_transform(scenario, inputs, planned["recipe"])
        if planned["role"] == "binding":
            runtime = {**sdk_runtime, **native_runtime}
        else:
            runtime = {**sdk_runtime, "scipy": version("scipy")}
        runs.append(
            {
                **planned,
                "mode": "in-n4a",
                "runtime": sdk_run_runtime(runtime, route, elapsed),
                "outputs": [sdk_output],
            }
        )
    sdk_reference, sdk_binding = (run["outputs"][0] for run in runs[-2:])
    if sdk_reference["axis"] != target or sdk_binding["sample_ids"] != ids:
        raise ValueError(
            "SDK result axis or identities differ from the requested evaluation"
        )
    return {
        "id": scenario,
        "inputs": inputs,
        "runs": runs,
        "comparisons": [
            compare(
                native,
                reference,
                "Native C++ vs SciPy spline",
                1e-12,
            ),
            compare(binding, native, "Methods Python binding vs native C++", 0),
            {
                **compare(
                    sdk_binding,
                    sdk_reference,
                    "SDK-hosted Methods vs SDK Resampler",
                    5e-7,
                ),
                "left": "python-binding",
                "right": "python-reference",
            },
            compare(sdk_binding, native, "SDK-hosted Methods vs native C++", 5e-7),
        ],
    }


def runtime_versions(library: Path) -> tuple[dict, dict]:
    native_runtime = {
        "methods_version": n4m.version(),
        "abi_version": list(n4m.abi_version()),
        "library_revision": ctypes.string_at(lib.n4m_get_git_revision()).decode(),
        "native_library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
    }
    runner = Path(__file__).resolve()
    native_runtime["qualification_source_sha256"] = hashlib.sha256(
        runner.read_bytes()
    ).hexdigest()
    runner_git = ["git", "-C", str(runner.parent)]
    runner_revision = subprocess.run(
        [*runner_git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if runner_revision.returncode == 0:
        native_runtime["qualification_git_commit"] = runner_revision.stdout.strip()
        native_runtime["qualification_source_dirty"] = bool(
            subprocess.check_output([*runner_git, "status", "--porcelain"], text=True)
        )
    sdk_package = Path(nirs4all.__file__).resolve().parent
    head = subprocess.run(
        ["git", "-C", str(sdk_package), "rev-parse", "--show-prefix"],
        check=False,
        capture_output=True,
        text=True,
    )
    sdk_runtime = {
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "sdk": "nirs4all",
        "sdk_version": nirs4all.__version__,
        "engine": SDK_ENGINE,
        "entrypoint": "nirs4all.run",
    }
    if head.returncode == 0 and head.stdout.strip() == "nirs4all/":
        sdk_runtime["sdk_git_commit"] = subprocess.check_output(
            ["git", "-C", str(sdk_package), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        sdk_runtime["sdk_source_dirty"] = bool(
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(sdk_package),
                    "status",
                    "--porcelain",
                    "--untracked-files=no",
                ],
                text=True,
            )
        )
    return native_runtime, sdk_runtime


def collect_resampler(output: Path, core_sdk: Path, node: str) -> None:
    library = Path(library_path()).resolve()
    probe = find_probe(library)
    native_runtime, sdk_runtime = runtime_versions(library)
    cases = [
        measure(
            "linear-nonuniform-contracting",
            [4000.0, 4400.0, 5450.0, 6200.0],
            [4050.0, 5000.0, 5900.0],
            [[2.0, 4.0, 1.0, 5.0], [1.0, 6.0, 2.0, -2.0]],
            [[3.0, 1.0, 6.0, 8.0], [9.0, -2.0, 1.0, 4.0], [0.0, 2.0, 4.0, 2.0]],
            native_runtime,
            sdk_runtime,
            probe,
            library,
        ),
        measure(
            "linear-nonuniform-expanding",
            [3900.0, 4080.0, 4700.0, 5850.0, 6900.0],
            [3900.0, 4100.0, 4550.0, 5000.0, 5850.0, 6400.0, 6900.0],
            [
                [1.0, 6.0, 2.0, -2.0, 1.0],
                [2.0, 4.0, 1.0, 5.0, -4.0],
                [4.0, 2.0, 3.0, 1.0, 0.0],
            ],
            [[2.0, 6.0, 1.0, 8.0, 4.0], [1.0, -3.0, 5.0, 8.0, 2.0]],
            native_runtime,
            sdk_runtime,
            probe,
            library,
        ),
    ]
    collect({"method_id": METHOD, "cases": cases}, "transform", output, core_sdk, node)


@dataclass(frozen=True)
class TransformProfile:
    method: str
    reference: str
    reference_params: dict
    binding: str
    binding_params: dict
    reference_versions: dict
    variant: str | None = None
    input_domain: str | None = None
    prepare_input: Callable[[np.ndarray], np.ndarray] | None = None

    prepare_evaluation: Callable[[np.ndarray], np.ndarray] | None = None
    feature_count: int | None = None
    supervised: bool = False
    output_kind: str | None = None
    input_unit: str = UNIT
    record_failure: bool = False

    def alternatives(self) -> list[dict]:
        return recipe_alternatives(
            {
                "language": "Python",
                "engine": SDK_ENGINE,
                "compute_dtype": "float64",
                "pipeline": [
                    {"id": "transform"},
                    {
                        "id": "observer",
                        "operator": CAPTURE,
                        **(
                            {"params": {"output": self.output_kind}}
                            if self.output_kind
                            else {}
                        ),
                    },
                ],
            },
            "transform",
            [
                {
                    "id": "python-reference",
                    "role": "reference",
                    "implementation": {
                        "operator": self.reference,
                        "params": self.reference_params,
                    },
                },
                {
                    "id": "python-binding",
                    "role": "binding",
                    "implementation": {
                        "operator": self.binding,
                        "params": self.binding_params,
                    },
                },
            ],
        )


_SELECTED_METHODS: frozenset | None = None


@contextmanager
def selecting(methods):
    """Record only the profiles of these method ids (``None`` keeps every profile of the collector)."""
    global _SELECTED_METHODS
    previous, _SELECTED_METHODS = _SELECTED_METHODS, None if methods is None else frozenset(methods)
    try:
        yield
    finally:
        _SELECTED_METHODS = previous


def selected_profiles(profiles: list) -> list:
    """The profiles of the methods chosen with ``selecting``; unselected ones are neither run nor sealed."""
    if _SELECTED_METHODS is None:
        return profiles
    return [profile for profile in profiles if profile.method in _SELECTED_METHODS]


def sdk_run_runtime(runtime: dict, route: dict, elapsed_ms: float) -> dict:
    return {
        **runtime,
        "route": route,
        "execution_engine": route["engine"],
        "elapsed_ms": elapsed_ms,
        "timing_scope": (
            "One nirs4all.run call including SDK setup, fitting, transform, "
            "capture and report generation; excludes dataset construction and archive I/O"
        ),
        **attestation_for(route),
    }


def collect_same_width(
    profiles: list[TransformProfile],
    output: Path,
    core_sdk: Path,
    node: str,
    *,
    record_failure: bool = False,
    comparison_note: str | None = None,
) -> None:
    native, sdk = runtime_versions(Path(library_path()).resolve())
    output.mkdir(parents=True, exist_ok=False)
    cases_by_method = {}
    for profile in selected_profiles(profiles):
        alternatives = profile.alternatives()
        for scenario in SCENARIOS[:3]:
            if (
                profile.feature_count is not None
                and scenario.features != profile.feature_count
            ):
                continue
            design = generate(scenario)
            scenario_id = (
                f"{scenario.id}-{profile.variant}" if profile.variant else scenario.id
            )
            delta = profile.binding_params.get("delta")
            if profile.input_unit == "index":
                axis = np.arange(1, scenario.features + 1).tolist()
            elif profile.input_unit == "nm":
                axis = (850.0 + np.arange(scenario.features)).tolist()
            elif delta is not None:
                axis = (4100.0 + np.arange(scenario.features) * delta).tolist()
            else:
                axis = np.linspace(4100.0, 6200.0, scenario.features).tolist()
            inputs = {}
            for role, values in (
                ("fit", design["x_train"]),
                ("evaluate", design["x_eval"]),
            ):
                prepare = profile.prepare_input
                if role == "evaluate" and profile.prepare_evaluation is not None:
                    prepare = profile.prepare_evaluation
                inputs[role] = {
                    "sample_ids": [
                        f"{scenario.id}-{role}-{i + 1}" for i in range(len(values))
                    ],
                    "x": np.asarray(
                        prepare(values) if prepare else values,
                        dtype=np.float32,
                    ).tolist(),
                    "x_dtype": "float32",
                    "axis": axis,
                    "axis_unit": profile.input_unit,
                }
            if profile.supervised:
                inputs["fit"]["y"] = design["y_train"][:, 0].tolist()
                inputs["evaluate"]["y"] = design["y_eval"][:, 0].tolist()
            if profile.input_domain is not None:
                for block in inputs.values():
                    block["signal_domain"] = profile.input_domain
            runs = []
            for recipe in alternatives:
                result, route, elapsed = sdk_transform(
                    scenario_id, inputs, recipe["recipe"]
                )
                if profile.output_kind:
                    expected_axis = list(range(1, result["shape"][1] + 1))
                    expected_unit = POSITIONAL_OUTPUT_UNITS[profile.output_kind]
                else:
                    expected_axis, expected_unit = axis, profile.input_unit
                if (
                    result["axis"] != expected_axis
                    or result["sample_ids"] != inputs["evaluate"]["sample_ids"]
                    or result["axis_unit"] != expected_unit
                ):
                    raise ValueError(
                        f"{scenario_id}: altered evaluation coordinates or identities"
                    )
                runtime = {
                    **sdk,
                    **(
                        native
                        if recipe["role"] == "binding"
                        else profile.reference_versions
                    ),
                }
                runs.append(
                    {
                        **recipe,
                        "mode": "in-n4a",
                        "runtime": sdk_run_runtime(runtime, route, elapsed),
                        "outputs": [result],
                    }
                )
            reference, binding = (run["outputs"][0] for run in runs)
            comparison = compare(
                binding,
                reference,
                f"SDK-hosted Methods vs {profile.reference}",
                0.0 if profile.output_kind == "ordinal_bin_indices" else 5e-7,
                record_failure=record_failure or profile.record_failure,
            )
            if comparison_note is not None:
                comparison["basis_note"] = comparison_note
                comparison["exploratory"] = True
            cases_by_method.setdefault(profile.method, []).append(
                {
                    "id": scenario_id,
                    "inputs": inputs,
                    "runs": runs,
                    "comparisons": [comparison],
                }
            )
    for method, cases in cases_by_method.items():
        collect(
            {"method_id": method, "cases": cases},
            "transform",
            output / method,
            core_sdk,
            node,
        )


def collect_scaling(output: Path, core_sdk: Path, node: str) -> None:
    """Run same-width scaling through actual Python SDK recipes."""
    methods = {
        "standard_scale": ("StandardScaler", {}, "StandardScale", {"ddof": 0}),
        "baseline": ("StandardScaler", {"with_std": False}, "BaselineCenter", {}),
        "normalize": (
            "MinMaxScaler",
            {"feature_range": (-1, 2)},
            "Normalize",
            {"feature_min": -1, "feature_max": 2},
        ),
        "row_l2_normalize": ("Normalizer", {"norm": "l2"}, "RowL2Normalize", {}),
    }
    profiles = [
        TransformProfile(
            f"preprocessing.scaling.{leaf}",
            f"sklearn.preprocessing.{ref_symbol}",
            ref_params,
            f"n4m.roles.{native_symbol}",
            native_params,
            {"scikit_learn": version("scikit-learn")},
        )
        for leaf, (
            ref_symbol,
            ref_params,
            native_symbol,
            native_params,
        ) in methods.items()
    ]
    profiles.append(TransformProfile(
        "preprocessing.scaling.normalize", "sklearn.preprocessing.normalize", {"axis": 0}, "n4m.roles.Normalize",
        {}, {"scikit_learn": version("scikit-learn")},
        variant="signed-calibration-l2",
    ))
    collect_same_width(profiles, output, core_sdk, node)


def spectral_profiles() -> list[TransformProfile]:
    """Smoothing and derivative profiles with independently matched boundary rules."""
    profiles = []
    scipy_version = {"scipy": version("scipy")}
    for sigma, order, mode, truncate in (
        (0.6, 0, "reflect", 4.0),
        (1.3, 1, "nearest", 2.5),
        (1.7, 2, "constant", 3.0),
        (2.1, 3, "mirror", 4.0),
        (0.9, 0, "wrap", 2.0),
    ):
        params = {
            "sigma": sigma,
            "order": order,
            "mode": mode,
            "truncate": truncate,
            "cval": -0.5,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.smoothing.gaussian",
                "scipy.ndimage.gaussian_filter1d",
                params,
                "n4m.roles.Gaussian",
                params,
                scipy_version,
                mode,
            )
        )
    for window, degree, order, delta, mode in (
        (5, 2, 0, 1.0, "mirror"),
        (7, 3, 2, 0.5, "interp"),
        (4, 2, 1, 1.7, "constant"),
        (5, 2, 1, 1.3, "nearest"),
        (6, 3, 0, 1.0, "wrap"),
    ):
        params = {
            "window_length": window,
            "polyorder": degree,
            "deriv": order,
            "delta": delta,
            "mode": mode,
            "cval": -0.25,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.derivatives.savitzky_golay",
                "scipy.signal.savgol_filter",
                params,
                "n4m.roles.SavitzkyGolay",
                params,
                scipy_version,
                mode,
            )
        )
    for order, leaf, role in (
        (1, "first_derivative", "FirstDerivative"),
        (2, "second_derivative", "SecondDerivative"),
    ):
        for edge_order, delta in ((1, 0.5), (2, 1.7)):
            params = {"delta": delta, "edge_order": edge_order}
            profiles.append(
                TransformProfile(
                    f"preprocessing.derivatives.{leaf}",
                    "numpy.gradient",
                    {"order": order, **params},
                    f"n4m.roles.{role}",
                    params,
                    {"numpy": version("numpy")},
                    f"edge-{edge_order}",
                )
            )
    for segment, gap, order, delta in ((1, 1, 1, 1.0), (3, 2, 1, 0.6), (5, 3, 2, 1.3)):
        params = {
            "segment": segment,
            "gap": gap,
            "derivative_order": order,
            "delta": delta,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.derivatives.norris_williams",
                "scipy.ndimage.uniform_filter1d+scipy.ndimage.convolve1d",
                params,
                "n4m.roles.NorrisWilliams",
                {**params, "formulation": "smooth_then_difference"},
                scipy_version,
                f"segment-{segment}",
            )
        )
    return profiles


def collect_spectral(output: Path, core_sdk: Path, node: str) -> None:
    """Exercise smoothing and derivative recipes with independently matched boundary rules."""
    collect_same_width(spectral_profiles(), output, core_sdk, node)


# Reference operators whose SDK run is attested: label -> the third-party callables the pipeline must call. Each one is
# the callable the claim table of the reference identity proof names for the same label.
CANONICAL_PILOT_CALLABLES = {
    "scipy.ndimage.gaussian_filter1d": ("scipy.ndimage.gaussian_filter1d",),
    "scipy.signal.savgol_filter": ("scipy.signal.savgol_filter",),
    "numpy.gradient": ("numpy.gradient",),
}
CANONICAL_PILOT_VARIANTS = {
    ("preprocessing.smoothing.gaussian", "nearest"),
    ("preprocessing.derivatives.savitzky_golay", "nearest"),
    ("preprocessing.derivatives.first_derivative", "edge-2"),
}


def collect_canonical_execution_pilot(output: Path, core_sdk: Path, node: str) -> None:
    """Re-run three bulk spectral profiles with the SDK run attesting the callables it invoked.

    The profiles, inputs, options and sealing are the ``spectral`` profile's. Run it in the interpreter whose package
    versions are the canonical reference's: the archived runtime then attests exactly those callables and versions.
    """
    profiles = [profile for profile in spectral_profiles() if (profile.method, profile.variant) in CANONICAL_PILOT_VARIANTS]
    if len(profiles) != len(CANONICAL_PILOT_VARIANTS):
        raise RuntimeError("the spectral profiles no longer contain the canonical execution pilot variants")
    with attesting(CANONICAL_PILOT_CALLABLES):
        collect_same_width(profiles, output, core_sdk, node)


def spectral_outlier(X):
    """Keep the input spectra and introduce an isolated high-amplitude feature."""
    output = X.copy()
    output[1, 3] += 25
    return output


def scatter_witness(X):
    """Retain a constant row and an isolated spectral outlier in each partition."""
    output = spectral_outlier(X)
    output[0, :] = 2
    return output


def percent_signal(X):
    return 100 * fraction_signal(X)


def collect_scatter_signal(output: Path, core_sdk: Path, node: str) -> None:
    """Compare fitted scaling, scatter correction and scoped signal conversions."""
    numpy_version = {"numpy": version("numpy")}
    scipy_version = {**numpy_version, "scipy": version("scipy")}
    astropy_version = {**numpy_version, "astropy": version("astropy")}
    scatter_domain = "finite spectra with a constant row and an isolated outlier"
    profiles = [
        TransformProfile(
            "preprocessing.scaling.simple_scale",
            "sklearn.preprocessing.MinMaxScaler",
            {"feature_range": (0, 1), "clip": False},
            "n4m.roles.SimpleScale",
            {},
            {"scikit_learn": version("scikit-learn")},
            input_domain="finite spectra with nonconstant calibration columns",
        )
    ]
    for with_mean, with_std, ddof in (
        (True, True, 0),
        (True, True, 1),
        (False, True, 1),
        (True, False, 0),
    ):
        params = {"with_mean": with_mean, "with_std": with_std, "ddof": ddof}
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.snv",
                "numpy.mean+numpy.std",
                params,
                "n4m.roles.SNV",
                params,
                numpy_version,
                f"center-{int(with_mean)}-scale-{int(with_std)}-ddof-{ddof}",
                scatter_domain,
                scatter_witness,
            )
        )
    sample_std = {"with_mean": True, "with_std": True, "ddof": 1}
    profiles.append(
        TransformProfile(
            "preprocessing.scatter.snv",
            "numpy.mean+numpy.std",
            sample_std,
            "n4m.roles.SNV",
            sample_std,
            numpy_version,
            "center-1-scale-1-ddof-1-nonconstant",
            "finite nonconstant spectra with an isolated outlier",
            spectral_outlier,
        )
    )
    for center, scale in product((False, True), repeat=2):
        params = {"with_center": center, "with_scale": scale, "k": 1.37}
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.robust_snv",
                "scipy.stats.median_abs_deviation+numpy.median",
                params,
                "n4m.roles.RNV",
                params,
                scipy_version,
                f"center-{int(center)}-scale-{int(scale)}",
                scatter_domain,
                scatter_witness,
            )
        )

    prefix = "preprocessing.signal_conversion"
    profiles.extend(
        [
            TransformProfile(
                f"{prefix}.fraction_to_percent",
                "astropy.units dimensionless to percent",
                {"multiplier": 100},
                "n4m.roles.FractionToPercent",
                {},
                astropy_version,
                input_domain="finite dimensionless fraction strictly between 0 and 1",
                prepare_input=fraction_signal,
            ),
            TransformProfile(
                f"{prefix}.percent_to_fraction",
                "astropy.units percent to dimensionless",
                {"multiplier": 0.01},
                "n4m.roles.PercentToFraction",
                {},
                astropy_version,
                input_domain="finite percentage strictly between 0 and 100",
                prepare_input=percent_signal,
            ),
        ]
    )
    for is_percent in (False, True):
        unit = "percentage in (0, 100)" if is_percent else "fraction in (0, 1)"
        variant = "percent" if is_percent else "fraction"
        prepare = percent_signal if is_percent else fraction_signal
        params = {"is_percent": is_percent}
        bound = 0.15 if is_percent else 1e-10
        profiles.extend(
            [
                TransformProfile(
                    f"{prefix}.from_absorbance",
                    "astropy.units dex to dimensionless",
                    params,
                    "n4m.roles.FromAbsorbance",
                    params,
                    astropy_version,
                    variant,
                    "finite nonnegative base-ten absorbance in (0, 2.5)",
                    lambda X: 2.5 * fraction_signal(X),
                ),
                TransformProfile(
                    f"{prefix}.kubelka_munk",
                    "Kubelka–Munk equation (NumPy)",
                    {**params, "epsilon": bound},
                    "n4m.roles.KubelkaMunk",
                    {**params, "epsilon": bound},
                    numpy_version,
                    variant,
                    f"positive reflectance {unit}",
                    prepare,
                ),
                TransformProfile(
                    f"{prefix}.from_kubelka_munk",
                    "Inverse Kubelka–Munk equation (NumPy)",
                    params,
                    "n4m.roles.FromKubelkaMunk",
                    params,
                    numpy_version,
                    variant,
                    "finite nonnegative Kubelka–Munk values in (0, 8)",
                    lambda X: 8 * fraction_signal(X),
                ),
            ]
        )
    collect_same_width(profiles, output, core_sdk, node)


    if _SELECTED_METHODS is None or ABSORBANCE in _SELECTED_METHODS:
        collect_absorbance(output / ABSORBANCE, core_sdk, node, astropy_version)


def collect_absorbance(output: Path, core_sdk: Path, node: str, astropy_version: dict) -> None:
    """Archive live Methods, floored Astropy, and stock Dex on the same fixtures."""
    native, sdk = runtime_versions(Path(library_path()).resolve())
    cases = []
    for name, percent, epsilon, _, fit, evaluate in absorbance_inputs():
        unit = "percent" if percent else "fraction"
        case_id = f"{name}-{unit}"
        axis = np.linspace(4100.0, 6200.0, fit.shape[1]).tolist()
        domain = "percentage in (0, 100)" if percent else "fraction in (0, 1)"
        inputs = {
            block: {
                "sample_ids": [f"{name}-{block}-{i + 1}" for i in range(len(values))],
                "x": values.tolist(),
                "x_dtype": "float32",
                "axis": axis,
                "axis_unit": UNIT,
                "signal_domain": f"positive transmittance {domain}",
            }
            for block, values in (("fit", fit), ("evaluate", fit if evaluate is None else evaluate))
        }
        params = {"is_percent": percent, "epsilon": epsilon}
        profile = TransformProfile(
            ABSORBANCE, ASTROPY_FLOORED_ABSORBANCE, params, "n4m.roles.ToAbsorbance",
            {**params, "clip_negative": True}, astropy_version,
        )
        recipes = profile.alternatives()
        recipes.extend(recipe_alternatives(recipes[0]["recipe"], "transform", [{
            "id": "astropy-raw-dex",
            "role": "third_party",
            "implementation": {"operator": ASTROPY_RAW_ABSORBANCE, "params": {"is_percent": percent}},
        }]))
        runs = []
        for recipe in recipes:
            result, route, elapsed = sdk_transform(case_id, inputs, recipe["recipe"])
            if (result["axis"] != axis or result["axis_unit"] != UNIT
                    or result["sample_ids"] != inputs["evaluate"]["sample_ids"]):
                raise ValueError(f"{case_id}: altered evaluation coordinates or identities")
            versions = native if recipe["role"] == "binding" else astropy_version
            runs.append({**recipe, "mode": "in-n4a", "outputs": [result],
                         "runtime": sdk_run_runtime({**sdk, **versions}, route, elapsed)})
        reference, binding, raw_dex = (run["outputs"][0] for run in runs)
        comparisons = [
            compare(binding, reference, f"SDK-hosted Methods vs {ASTROPY_FLOORED_ABSORBANCE}", 5e-7),
            compare(raw_dex, reference, f"Stock Dex vs {ASTROPY_FLOORED_ABSORBANCE}", 5e-7, record_failure=True),
        ]
        comparisons[0].update(left="python-binding", right="python-reference")
        comparisons[1].update(
            left="astropy-raw-dex",
            right="python-reference",
            external_note=(
                "Stock Astropy Dex uses the supplied transmittance directly. "
                "The adapted reference applies the declared epsilon floor."
            ),
        )
        cases.append({"id": case_id, "inputs": inputs, "runs": runs, "comparisons": comparisons})
    collect({"method_id": ABSORBANCE, "cases": cases}, "transform", output, core_sdk, node)


def collect_simple_scale_constant(output: Path, core_sdk: Path, node: str) -> None:
    """Compare fitted scaling with a constant calibration band and shifted evaluation."""

    def calibration(values: np.ndarray) -> np.ndarray:
        prepared = values.copy()
        prepared[:, 0] = 2.0
        return prepared

    def evaluation(values: np.ndarray) -> np.ndarray:
        prepared = values.copy()
        prepared[:, 0] = np.resize([1.5, 2.0, 3.0], len(prepared))
        return prepared

    profile = TransformProfile(
        "preprocessing.scaling.simple_scale",
        "sklearn.preprocessing.MinMaxScaler",
        {"feature_range": (0, 1), "clip": False},
        "n4m.roles.SimpleScale",
        {},
        {"scikit_learn": version("scikit-learn")},
        variant="constant-calibration-band",
        input_domain=(
            "first band equals 2 on calibration; evaluation cycles through "
            "1.5, 2, and 3; other bands have ordinary nonzero calibration ranges"
        ),
        prepare_input=calibration,
        prepare_evaluation=evaluation,
    )
    collect_same_width([profile], output, core_sdk, node)


def collect_baselines(output: Path, core_sdk: Path, node: str) -> None:
    """Compare baseline-corrected spectra with live pybaselines public functions."""
    iterative = {"max_iter": 50, "tol": 1e-3}
    polynomial = {"max_iter": 250, "tol": 1e-3}
    settings = (
        ("asls", "AsLS", {"lam": 50_000, "p": 0.02, **iterative}, {"diff_order": 2}),
        ("arpls", "ArPLS", {"lam": 7_000, **iterative}, {"diff_order": 2}),
        (
            "airpls",
            "AirPLS",
            {"lam": 4_000, **iterative},
            {"diff_order": 2, "normalize_weights": False},
        ),
        (
            "iasls",
            "IAsLS",
            {"lam": 5_000, "p": 0.02, "lam_1": 1e-4, "diff_order": 2, **iterative},
            {},
        ),
        (
            "modpoly",
            "ModPoly",
            polynomial,
            {"poly_order": 2, "mask_initial_peaks": False},
        ),
        (
            "imodpoly",
            "IModPoly",
            polynomial,
            {"poly_order": 2, "mask_initial_peaks": False, "num_std": 1.0},
        ),
    )
    versions = {name: version(name) for name in ("pybaselines", "numpy", "scipy")}
    collect_same_width(
        [
            TransformProfile(
                f"preprocessing.baselines.{method}",
                f"pybaselines.Baseline.{method}",
                {**params, **reference_extras},
                f"n4m.roles.{binding}",
                {
                    **params,
                    **({"polyorder": 2} if method.endswith("poly") else {}),
                    # pybaselines airPLS has no edge weights: the paper-rule option.
                    **(
                        {"edge_fraction": 0.0, "edge_weight": 0.0}
                        if method == "airpls"
                        else {}
                    ),
                    # The native defaults follow the papers; these options are the pybaselines rules.
                    **(
                        {"reference_spectrum": "previous", "stop_rule": "baseline_change"}
                        if method == "modpoly"
                        else {}
                    ),
                    **(
                        {"mask_initial_peaks": False, "deviation_points": "all"}
                        if method == "imodpoly"
                        else {}
                    ),
                },
                versions,
                input_domain=(
                    "finite same-width spectra on a regular grid; each row is corrected "
                    "independently by subtracting its estimated baseline"
                ),
            )
            for method, binding, params, reference_extras in settings
        ],
        output,
        core_sdk,
        node,
        record_failure=True,
    )


def collect_baseline_windows(output: Path, core_sdk: Path, node: str) -> None:
    """Qualify additional same-width baseline corrections across parameter settings."""
    scipy_versions = {name: version(name) for name in ("numpy", "scipy")}
    settings = [
        (
            "detrend",
            "scipy.signal.detrend",
            {"type": kind},
            "Detrend",
            {"polyorder": degree},
            scipy_versions,
            kind,
        )
        for degree, kind in enumerate(("constant", "linear"))
    ]
    for half_window, smooth_half_window in ((3, 2), (4, 2), (5, 3), (3, 3)):
        params = {"half_window": half_window, "smooth_half_window": smooth_half_window}
        settings.append(
            (
                "rolling_ball",
                "baseline::baseline.rollingBall",
                params,
                "RollingBall",
                params,
                {"baseline": "1.3-7"},
                f"window-{half_window}-smooth-{smooth_half_window}",
            )
        )
    snip_versions = {**scipy_versions, "pybaselines": version("pybaselines")}
    for width in (3, 8):
        settings.append(
            (
                "snip",
                "pybaselines.Baseline.snip",
                {
                    "max_half_window": width,
                    "decreasing": False,
                    "smooth_half_window": None,
                    "filter_order": 2,
                },
                "SNIP",
                {"max_half_window": width},
                snip_versions,
                f"window-{width}",
            )
        )
    collect_same_width(
        [
            TransformProfile(
                f"preprocessing.baselines.{method}",
                reference,
                reference_params,
                f"n4m.roles.{binding}",
                binding_params,
                versions,
                variant,
                input_domain="independent finite spectra on a regular grid, including both boundaries",
            )
            for method, reference, reference_params, binding, binding_params, versions, variant in settings
        ],
        output,
        core_sdk,
        node,
        record_failure=True,
    )


def collect_scatter_windows(output: Path, core_sdk: Path, node: str) -> None:
    """Compare local/segmented scatter correction and calibration-based MSC."""
    numpy_version = {"numpy": version("numpy")}
    scipy_version = {**numpy_version, "scipy": version("scipy")}
    profiles = []
    for window, mode in ((3, "reflect"), (7, "edge"), (5, "constant")):
        params = {"window": window, "pad_mode": mode, "constant_value": -0.75}
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.local_snv",
                "numpy.pad+numpy.lib.stride_tricks.sliding_window_view",
                params,
                "n4m.roles.LSNV",
                params,
                numpy_version,
                variant=f"window-{window}-{mode}",
                input_domain="finite spectra with nonconstant local windows",
            )
        )
    for window_size, ddof in ((4, 0), (5, 1)):
        params = {"window_size": window_size, "ddof": ddof, "eps": 1e-12}
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.piecewise_snv",
                "numpy.split+numpy.mean+numpy.std",
                params,
                "n4m.roles.PiecewiseSNV",
                params,
                numpy_version,
                variant=f"window-{window_size}-ddof-{ddof}",
                input_domain="finite spectra segmented into contiguous blocks, including the final partial block",
            )
        )

    def cancelling_rows(X):
        prepared = X.copy()
        prepared[:2] = 0
        prepared[1, 1:3] = [1, -1]
        return prepared

    area_symbols = {
        "sum": "numpy.sum",
        "abs_sum": "numpy.abs+numpy.sum",
        "trapz": "scipy.integrate.trapezoid",
    }
    for method, symbol in area_symbols.items():
        params = {"method": method}
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.area_normalization",
                symbol,
                params,
                "n4m.roles.AreaNormalization",
                params,
                scipy_version if method == "trapz" else numpy_version,
                variant=method,
                input_domain="finite signed spectra with zero and cancellation rows; unit channel spacing for integration",
                prepare_input=cancelling_rows,
            )
        )

    def msc_blends(X):
        wavelengths = np.linspace(0, 1, X.shape[1])
        common_spectrum = (
            0.7 + 0.25 * wavelengths + np.exp(-(((wavelengths - 0.45) / 0.15) ** 2))
        )
        offsets = np.linspace(-0.2, 0.3, len(X))
        slopes = np.resize([0.6, 1.25, 2.4, -0.8], len(X))
        return offsets[:, None] + slopes[:, None] * common_spectrum + 0.01 * np.tanh(X)

    profiles.append(
        TransformProfile(
            "preprocessing.scatter.msc",
            "scipy.linalg.lstsq (gelsd, MSC)",
            {},
            "n4m.roles.MSC",
            {},
            scipy_version,
            variant="fitted-reference",
            input_domain="finite blends of a shared spectrum with signed slopes, offsets and bounded perturbations",
            prepare_input=msc_blends,
        )
    )
    collect_same_width(profiles, output, core_sdk, node, record_failure=True)


def collect_wavelet_denoise(output: Path, core_sdk: Path, node: str) -> None:
    """Compare same-width reconstructed spectra using live PyWavelets."""
    versions = {"PyWavelets": version("PyWavelets"), "numpy": version("numpy")}
    profiles = []
    for family, mode in (
        ("haar", "periodization"),
        ("db4", "symmetric"),
        ("sym4", "zero"),
    ):
        params = {"family": family, "mode": mode, "level": 2}
        profiles.append(
            TransformProfile(
                "preprocessing.wavelets.wavelet_denoise",
                "pywt.wavedec+pywt.threshold+pywt.waverec",
                params,
                "n4m.roles.WaveletDenoise",
                {**params, "threshold_mode": "soft", "noise_estimator": "median"},
                versions,
                variant=f"{family}-{mode}-level-2",
                input_domain=(
                    "finite regular-grid spectra; requested level 2 capped to the "
                    "public wavelet/filter-length limit at the input width"
                ),
            )
        )
    collect_same_width(profiles, output, core_sdk, node, record_failure=True)


def collect_calibration_transforms(output: Path, core_sdk: Path, node: str) -> None:
    """Compare fitted and explicitly calibrated transforms on held-out SDK spectra."""
    numpy_version = {"numpy": version("numpy")}
    scipy_version = {"scipy": version("scipy")}
    profiles = [
        TransformProfile(
            "preprocessing.scaling.block_rms",
            "numpy.linalg.norm (block RMS)",
            {},
            "n4m.roles.BlockRms",
            {},
            numpy_version,
            prepare_evaluation=lambda X: 2 * X + 1,
        ),
        TransformProfile(
            "preprocessing.scatter.emsc",
            "scipy.linalg.lstsq (EMSC)",
            {"degree": 2},
            "n4m.roles.EMSC",
            {"degree": 2},
            scipy_version,
        ),
        TransformProfile(
            "preprocessing.scatter.correlation_weighted_snv",
            "numpy.corrcoef+numpy.average (correlation-weighted SNV)",
            {},
            "n4m.roles.CorrelationWeightedSNV",
            {},
            numpy_version,
        ),
    ]
    for base, offset, auto_offset in ((0, 0.3, True), (10, 0.8, False)):
        params = {
            "base": base,
            "offset": offset,
            "auto_offset": auto_offset,
            "min_value": 1e-5,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.scaling.log_transform",
                FITTED_LOG_REFERENCE,
                params,
                "n4m.roles.LogTransform",
                params,
                numpy_version,
                variant=f"log-base{base}-auto{int(auto_offset)}",
                prepare_evaluation=lambda X: X - 0.75,
            )
        )
    for leaf, symbol, window, localized in (
        ("piecewise_msc", "PiecewiseMSC", 11, False),
        ("localized_msc", "LocalizedMSC", 9, True),
    ):
        profiles.append(
            TransformProfile(
                f"preprocessing.scatter.{leaf}",
                "scipy.linalg.lstsq (windowed MSC)",
                {"window_size": window, "localized": localized},
                f"n4m.roles.{symbol}",
                {"window_size": window},
                scipy_version,
            )
        )
    for width in (24, 50, 220):
        weights = np.linspace(0.1, 1.0, width).tolist()
        params = {"weights": weights, "ddof": 1, "eps": 1e-12}
        profiles.append(
            TransformProfile(
                "preprocessing.scatter.weighted_snv",
                "numpy.average (weighted SNV)",
                params,
                "n4m.roles.WeightedSNV",
                params,
                numpy_version,
                feature_count=width,
            )
        )
        dark = np.linspace(0.03, 0.07, width)
        white = np.linspace(0.80, 0.95, width)
        params = {
            "white_reference": white.tolist(),
            "dark_reference": dark.tolist(),
            "as_percent": False,
        }
        profiles.append(
            TransformProfile(
                "preprocessing.signal_conversion.reflectance_from_references",
                "sklearn.preprocessing.MinMaxScaler (white and dark reference rows)",
                params,
                "n4m.roles.ReflectanceFromReferences",
                params,
                {**numpy_version, "scikit_learn": version("scikit-learn")},
                input_domain="detector_intensity",
                prepare_input=fraction_signal,
                feature_count=width,
            )
        )
    collect_same_width(profiles, output, core_sdk, node)


def collect_binning_alignment(output: Path, core_sdk: Path, node: str) -> None:
    """Compare ordinal binning and global/interval spectral alignment."""
    edges = [-1.25, 0.125, 0.75, 2.5]

    def range_edge_witness(X):
        probes = np.asarray(edges, dtype=np.float32)
        values = np.concatenate(
            (np.nextafter(probes, -np.inf), probes, np.nextafter(probes, np.inf))
        )
        output = X.copy()
        output[0, : values.size] = values
        return output

    profiles = [
        TransformProfile(
            "preprocessing.resampling.range_discretizer",
            "numpy.digitize",
            {"edges": edges},
            "n4m.roles.RangeDiscretizer",
            {"edges": edges},
            {"numpy": version("numpy")},
            prepare_evaluation=range_edge_witness,
            output_kind="ordinal_bin_indices",
        ),
    ]
    for strategy in ("uniform", "quantile"):
        params = {"n_bins": 5, "strategy": strategy}
        reference_params = {"encode": "ordinal", "subsample": None, **params}
        if strategy == "quantile":
            reference_params["quantile_method"] = "linear"
        profiles.append(
            TransformProfile(
                "preprocessing.resampling.kbins_discretizer",
                "sklearn.preprocessing.KBinsDiscretizer",
                reference_params,
                "n4m.roles.IntegerKBinsDiscretizer",
                params,
                {"scikit_learn": version("scikit-learn")},
                variant=strategy,
                output_kind="ordinal_bin_indices",
            )
        )
    for width in (24, 50, 220):
        reference = np.random.default_rng(width).laplace(size=width).tolist()
        for leaf, cls, extra in (
            ("xcorr_align", "CrossCorrelationAlignment", {}),
            (
                "icoshift_align",
                "IcoshiftAlignment",
                {"interval_size": {24: 8, 50: 10, 220: 11}[width]},
            ),
        ):
            params = {"reference": reference, "max_shift": 2, **extra}
            profiles.append(
                TransformProfile(
                    f"preprocessing.alignment.{leaf}",
                    "scipy.signal.correlate (icoshift 3.0 interval rule)" if leaf == "icoshift_align" else "scipy.signal.correlate",
                    params,
                    f"n4m.roles.{cls}",
                    params,
                    {"scipy": version("scipy")},
                    feature_count=width,
                )
            )
    collect_same_width(profiles, output, core_sdk, node)


def collect_icoshift_short_tail(output: Path, core_sdk: Path, node: str) -> None:
    """Compare a two-channel tail with matched and opposite tie policies."""
    params = {
        "reference": np.random.default_rng(50).laplace(size=50).tolist(),
        "max_shift": 2,
        "interval_size": 6,
    }
    profile = TransformProfile(
        "preprocessing.alignment.icoshift_align",
        "scipy.signal.correlate",
        params,
        "n4m.roles.IcoshiftAlignment",
        params,
        {"scipy": version("scipy")},
        variant="icoshift-short-tail-lag-tie",
        feature_count=50,
    )
    collect_same_width(
        [replace(profile, reference_params={**params, "tie_break": "last_lag"},
                 variant="icoshift-short-tail-matched-lag")],
        output / "matched",
        core_sdk,
        node,
    )
    collect_same_width(
        [profile],
        output / "exploratory",
        core_sdk,
        node,
        record_failure=True,
        comparison_note=(
            "The methods choose opposite maximizing lags in the final two-channel interval. "
            "Four nonzero lags tie at zero correlation while the unshifted score is negative. "
            "Methods selects the right-edge value and the SciPy recipe selects the left-edge value "
            "for 15 of 25 held-out spectra."
        ),
    )


def collect_supervised_osc(output: Path, core_sdk: Path, node: str) -> None:
    """Compare OSC fit with aligned calibration targets and held-out spectra."""
    profiles = [
        TransformProfile(
            "preprocessing.orthogonalization.osc",
            "sklearn.cross_decomposition.PLSRegression+LinearRegression (OSC)",
            {"n_components": count},
            "n4m.roles.OSC",
            {"n_components": count, "scale": True},
            {"scikit_learn": version("scikit-learn")},
            variant=f"{count}-orthogonal-components",
            supervised=True,
        )
        for count in (1, 2)
    ]
    collect_same_width(profiles, output, core_sdk, node)


def collect_live_spectral_witnesses(output: Path, core_sdk: Path, node: str) -> None:
    """Replay the published BEADS and exhaustive alignment references inside the SDK."""
    native, sdk = runtime_versions(Path(library_path()).resolve())
    output.mkdir(parents=True, exist_ok=False)
    classes = {
        "preprocessing.alignment.dtw_align": (
            "NumPy exhaustive monotone paths (DTW)",
            "DynamicTimeWarpingAlignment",
        ),
        "preprocessing.alignment.cow_align": (
            "NumPy exhaustive layouts (COW)",
            "CorrelationOptimizedWarping",
        ),
    }
    witnesses = []
    for case in alignment_cases(np.empty((8, 48))):
        if case.method not in classes:
            continue
        donor, role = classes[case.method]
        profile = TransformProfile(
            case.method,
            donor,
            case.params,
            f"n4m.roles.{role}",
            case.params,
            {"numpy": version("numpy")},
        )
        witnesses.append(
            (f"exhaustive-{case.variant}", profile, case.x, case.evaluation, 5e-7)
        )

    octave = subprocess.check_output(
        ["octave-cli", "--quiet", "--norc", "--eval", "disp(OCTAVE_VERSION)"], text=True
    ).strip()
    profile = TransformProfile(
        "preprocessing.baselines.beads",
        "BEADS toolbox.beads",
        {},
        "n4m.roles.BEADS",
        BEADS_PARAMS,
        {"octave": octave, "beads_toolbox": BEADS_TOOLBOX_VERSION},
    )
    external_versions = {name: version(name) for name in ("pybaselines", "numpy", "scipy")}
    for shape, X, _ in live_spectra():
        witnesses.append((f"authors-toolbox-{shape}", profile, X[::2], X[1::2], 1e-6))

    cases = {}
    for case_id, profile, fit, evaluation, atol in witnesses:
        axis = np.linspace(4100.0, 6200.0, fit.shape[1]).tolist()
        inputs = {
            block: {
                "sample_ids": [
                    f"{case_id}-{block}-{i + 1}" for i in range(len(values))
                ],
                "x": values.astype(np.float32).tolist(),
                "x_dtype": "float32",
                "axis": axis,
                "axis_unit": UNIT,
            }
            for block, values in (("fit", fit), ("evaluate", evaluation))
        }
        recipes = profile.alternatives()
        if profile.reference == "BEADS toolbox.beads":
            library_recipe = recipe_alternatives(recipes[0]["recipe"], "transform", [{
                "id": "pybaselines-beads",
                "role": "third_party",
                "implementation": {
                    "operator": "pybaselines.Baseline.beads",
                    "params": {**BEADS_PARAMS, "freq_cutoff": 0.005, "fit_parabola": True},
                },
            }])
            recipes.extend(library_recipe)
        runs = []
        for recipe in recipes:
            result, route, elapsed = sdk_transform(case_id, inputs, recipe["recipe"])
            if (
                result["axis"] != axis
                or result["sample_ids"] != inputs["evaluate"]["sample_ids"]
                or result["axis_unit"] != UNIT
            ):
                raise ValueError(
                    f"{case_id}: altered evaluation coordinates or identities"
                )
            versions = {
                "binding": native,
                "reference": profile.reference_versions,
                "third_party": external_versions,
            }[recipe["role"]]
            runs.append(
                {
                    **recipe,
                    "mode": "in-n4a",
                    "outputs": [result],
                    "runtime": sdk_run_runtime({**sdk, **versions}, route, elapsed),
                }
            )
        reference, binding = (run["outputs"][0] for run in runs[:2])
        comparison = compare(
            binding,
            reference,
            f"SDK-hosted Methods vs {profile.reference}",
            atol,
            record_failure=True,
        )
        if case_id == "authors-toolbox-uniform":
            comparison["basis_note"] = (
                "The high-amplitude uniform case exceeds the absolute tolerance against the "
                "authors' fixed-iteration Octave implementation. Both saved SDK routes replay exactly."
            )
        comparisons = [{**comparison, "left": "python-binding", "right": "python-reference"}]
        for run in runs[2:]:
            external = compare(run["outputs"][0], reference, "pybaselines vs the authors' toolbox",
                               atol, record_failure=True)
            comparisons.append({
                **external, "left": run["id"], "right": "python-reference",
                "external_note": "The authors' Octave solver and the pybaselines solver use different "
                                 "floating-point implementations of the weighted normal-equation solves.",
            })
        cases.setdefault(profile.method, []).append(
            {"id": case_id, "inputs": inputs, "runs": runs, "comparisons": comparisons}
        )
    for method, runs in cases.items():
        collect(
            {"method_id": method, "cases": runs},
            "transform",
            output / method,
            core_sdk,
            node,
        )


def collect_component_scores(output: Path, core_sdk: Path, node: str) -> None:
    """Compare fitted latent scores with their signs anchored on calibration rows."""
    sklearn = {"scikit_learn": version("scikit-learn")}
    profiles = [
        TransformProfile(
            "preprocessing.feature_selection.flexible_pca",
            "sklearn.decomposition.PCA",
            {"n_components": count, "svd_solver": "full"},
            "n4m.roles.FlexiblePCA",
            {"n_components": count},
            sklearn,
            variant=f"components-{count}",
            output_kind="component_scores",
        )
        for count in (3, 0.85)
    ]
    profiles.append(
        TransformProfile(
            "preprocessing.feature_selection.flexible_svd",
            "sklearn.decomposition.TruncatedSVD",
            {"n_components": 3, "algorithm": "arpack", "random_state": 20},
            "n4m.roles.FlexibleSVD",
            {"n_components": 3},
            sklearn,
            variant="components-3",
            output_kind="component_scores",
        )
    )
    collect_same_width(profiles, output, core_sdk, node)


def collect_wavelet_coefficients(output: Path, core_sdk: Path, node: str) -> None:
    """Compare coefficient order, statistics, and fitted wavelet projections."""
    packages = {"PyWavelets": version("PyWavelets")}
    profiles = [
        TransformProfile(
            "preprocessing.wavelets.haar",
            "pywt.dwt",
            {"family": "haar", "mode": "periodization"},
            "n4m.roles.Haar",
            {},
            packages,
            output_kind="wavelet_coefficients",
            input_unit="index",
        ),
    ]
    for family, mode in (("haar", "periodization"), ("db4", "symmetric")):
        settings = {"family": family, "mode": mode}
        profiles.extend(
            (
                TransformProfile(
                    "preprocessing.wavelets.wavelet",
                    "pywt.dwt",
                    settings,
                    "n4m.roles.Wavelet",
                    settings,
                    packages,
                    variant=f"{family}-{mode}",
                    output_kind="wavelet_coefficients",
                    input_unit="index",
                ),
                TransformProfile(
                    "preprocessing.wavelets.wavelet_features",
                    "pywt.wavedec+scipy.stats.entropy",
                    {**settings, "max_level": 2},
                    "n4m.roles.WaveletFeatures",
                    {**settings, "max_level": 2},
                    {**packages, "scipy": version("scipy")},
                    variant=f"{family}-{mode}",
                    output_kind="wavelet_features",
                    input_unit="index",
                ),
            )
        )
        for leaf, symbol, center in (
            ("wavelet_pca", "WaveletPCA", True),
            ("wavelet_svd", "WaveletSVD", False),
        ):
            params = {**settings, "max_level": 2, "n_components": 3}
            profiles.append(
                TransformProfile(
                    f"preprocessing.wavelets.{leaf}",
                    "pywt.wavedec+sklearn.decomposition",
                    {**params, "center": center},
                    f"n4m.roles.{symbol}",
                    params,
                    {**packages, "scikit_learn": version("scikit-learn")},
                    variant=f"{family}-{mode}",
                    output_kind="component_scores",
                )
            )
    collect_same_width(profiles, output, core_sdk, node)


def collect_splice_slope(output: Path, core_sdk: Path, node: str) -> None:
    """Compare axis-aware detector correction and supervised slope/bias calibration."""
    versions = specdal_jump([[0, 0, 0, 0]], [850, 851, 852, 853], [851], 0)
    reference_versions = {name: versions[name] for name in ("specdal", "pandas")}

    def detectors(X):
        channel = np.arange(X.shape[1])
        segment = np.digitize(channel, [X.shape[1] // 3, 2 * X.shape[1] // 3])
        return X + np.choose(segment, [0.85, 0.1, 0.55])

    # specdal's jump_correct is additive and has no window or taper; the Methods
    # recipe states the full invocation instead of relying on native defaults.
    # The axis it fits is the nm fixture (also the dataset header unit below).
    unit = "nm"
    splice_options = {
        "method": "additive",
        "window": 0.0,
        "taper": False,
        "axis_unit": unit,
    }
    profiles = [
        TransformProfile(
            "preprocessing.transfer.slope_bias",
            "sklearn.linear_model.LinearRegression (per channel)",
            {},
            "n4m.roles.SlopeBiasCorrection",
            {},
            {"scikit_learn": version("scikit-learn")},
            supervised=True,
        )
    ]
    for width in (24, 50, 220):
        axis = (850 + np.arange(width)).tolist()
        boundaries = (axis[width // 3], axis[2 * width // 3])
        for reference in (0, 1, 2):
            profiles.append(
                TransformProfile(
                    "preprocessing.signal_conversion.splice_correction",
                    "specdal.operator.jump_correct",
                    {
                        "axis_nm": axis,
                        "splices": [v - 1 for v in boundaries],
                        "reference_segment": reference,
                    },
                    "MethodsSdkSplice",
                    {
                        "splices": [v - 0.5 for v in boundaries],
                        "reference_segment": reference,
                        **splice_options,
                    },
                    reference_versions,
                    variant=f"reference-detector-{reference}",
                    prepare_input=detectors,
                    feature_count=width,
                    input_unit=unit,
                )
            )
    collect_same_width(profiles, output, core_sdk, node)


def collect_positional_features(output: Path, core_sdk: Path, node: str) -> None:
    """Compare shape-changing operators on explicitly indexed inputs."""
    numpy = {"numpy": version("numpy")}
    scipy = {"scipy": version("scipy")}
    profiles = []
    for order, delta in ((1, 1), (2, 0.5)):
        params = {"order": order, "delta": delta}
        profiles.append(
            TransformProfile(
                "preprocessing.derivatives.derivate",
                "numpy.diff",
                params,
                "n4m.roles.Derivate",
                params,
                numpy,
                variant=f"order-{order}",
                output_kind="positional_features",
                input_unit="index",
            )
        )
    for start, end in ((2, 17), (4, 27)):
        params = {"start": start, "end": end}
        profiles.append(
            TransformProfile(
                "preprocessing.resampling.crop",
                POSITIONAL_CROP_REFERENCE,
                params,
                "n4m.roles.CropTransformer",
                params,
                numpy,
                variant=f"columns-{start}-{end}",
                output_kind="positional_features",
                input_unit="index",
            )
        )
    for count in (15, 65):
        params = {"num_samples": count}
        profiles.append(
            TransformProfile(
                "preprocessing.resampling.resample_transformer",
                "scipy.interpolate.interp1d (normalized position)",
                params,
                "n4m.roles.ResampleTransformer",
                params,
                scipy,
                variant=f"columns-{count}",
                output_kind="positional_features",
                input_unit="index",
            )
        )
    params = {"kernel_size": 9, "alphas": [0.09, 0.1, 1.3], "sigmas": [0.4, 1.0]}
    profiles.append(
        TransformProfile(
            "preprocessing.specialized.fck_static",
            "scipy.ndimage.convolve1d (fractional filter bank)",
            params,
            "n4m.roles.FCKStaticTransformer",
            params,
            scipy,
            output_kind="filter_bank_features",
            input_unit="index",
        )
    )
    collect_same_width(profiles, output, core_sdk, node)


def collect_banks_intervals(output: Path, core_sdk: Path, node: str) -> None:
    """Compare two AOM gate rules and ordered interval flattening."""
    numpy = {"numpy": version("numpy")}
    profiles = [
        TransformProfile(
            "aom_pop.aom_preprocessing",
            "numpy.pad (hard/soft operator gate)",
            {"gating_mode": mode},
            "n4m.roles.AOMPreprocessing",
            {
                "op_kinds": [0, 15],
                "param_offsets": [0, 0, 1],
                "op_params": [1],
                "gating_mode": mode,
            },
            numpy,
            variant=mode,
        )
        for mode in ("hard", "soft")
    ]
    for interval, step in ((7, 0), (9, 5)):
        params = {"interval_size": interval, "step": step}
        profiles.append(
            TransformProfile(
                "selection.interval",
                "numpy.concatenate (ordered interval slices)",
                params,
                "n4m.roles.IntervalGenerator",
                params,
                numpy,
                variant=f"interval{interval}-step{step}",
                output_kind="positional_features",
                input_unit="index",
            )
        )
    collect_same_width(profiles, output, core_sdk, node)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        choices=[
            "resampler",
            "scaling",
            "spectral",
            "canonical-execution-pilot",
            "scatter-signal",
            "simple-scale-constant",
            "baselines",
            "baseline-windows",
            "scatter-windows",
            "wavelet-denoise",
            "calibration-transforms",
            "binning-alignment",
            "icoshift-short-tail",
            "supervised-osc",
            "live-spectral-witnesses",
            "component-scores",
            "wavelet-coefficients",
            "splice-slope",
            "positional-features",
            "banks-intervals",
        ],
        default="resampler",
    )
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--out", type=Path)
    operation.add_argument(
        "--replay",
        type=Path,
        action="append",
        help="Repeat to verify several archives.",
    )
    parser.add_argument(
        "--core-sdk", type=Path, required=True, help="Local Core JS SDK entry module"
    )
    parser.add_argument("--node", default="node", help="Node.js executable")
    parser.add_argument(
        "--attest-canonical",
        action="store_true",
        help="Record, while nirs4all.run executes, the call counts and package versions of every callable the reference "
        "identity proof claims for the reference label of a case (the labels and callables of its claim table).",
    )
    parser.add_argument(
        "--method",
        action="append",
        help="Record only this method id (repeat for several); the other methods of the profile are not run.",
    )
    args = parser.parse_args()
    if args.replay and (args.attest_canonical or args.method):
        parser.error("--replay verifies sealed archives; it takes neither --attest-canonical nor --method")
    if args.replay:
        replays = []
        for path in args.replay:
            evidence = read_archive(path, args.core_sdk, args.node)
            run = evidence["run"]
            fresh, _, _ = sdk_transform(
                run["scenario"], evidence["dataset"], evidence["recipe"]
            )
            (saved,) = evidence["result"]["outputs"]
            result = compare(fresh, saved, "Python SDK replay", 0)
            replays.append(
                {
                    "method": run["method"],
                    "scenario": run["scenario"],
                    "role": run["role"],
                    "archive_sha256": evidence["sha256"],
                    **result,
                }
            )
        print(json.dumps(replays, indent=2))
        return
    collect_profile = {
        "resampler": collect_resampler,
        "scaling": collect_scaling,
        "spectral": collect_spectral,
        "canonical-execution-pilot": collect_canonical_execution_pilot,
        "scatter-signal": collect_scatter_signal,
        "simple-scale-constant": collect_simple_scale_constant,
        "baselines": collect_baselines,
        "baseline-windows": collect_baseline_windows,
        "scatter-windows": collect_scatter_windows,
        "wavelet-denoise": collect_wavelet_denoise,
        "calibration-transforms": collect_calibration_transforms,
        "binning-alignment": collect_binning_alignment,
        "icoshift-short-tail": collect_icoshift_short_tail,
        "supervised-osc": collect_supervised_osc,
        "live-spectral-witnesses": collect_live_spectral_witnesses,
        "component-scores": collect_component_scores,
        "wavelet-coefficients": collect_wavelet_coefficients,
        "splice-slope": collect_splice_slope,
        "positional-features": collect_positional_features,
        "banks-intervals": collect_banks_intervals,
    }
    with selecting(args.method), attesting(canonical_declarations() if args.attest_canonical else {}):
        collect_profile[args.profile](args.out, args.core_sdk, args.node)
    if args.method:
        recorded = {path.parent.name for path in args.out.rglob("comparison-index.json")}
        if missing := sorted(set(args.method) - recorded):
            raise SystemExit(f"the profile {args.profile} recorded no case of {', '.join(missing)}")


if __name__ == "__main__":
    main()
