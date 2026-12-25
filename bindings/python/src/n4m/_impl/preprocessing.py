# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Stateless and stateful preprocessing wrappers."""

from __future__ import annotations

import ctypes

import numpy as np

from .._errors import NotFittedError, check
from .._ffi import lib
from .._matrix import as_f64_2d
from .._parameter_validation import _int32_parameter, _snv_parameters
from .estimator_base import StatefulOperator, StatelessOperator

# Boundary-mode lookups for the operators that accept a string mode.
_SAVGOL_MODES = {"mirror": 0, "constant": 1, "nearest": 2, "wrap": 3, "interp": 4}
_LSNV_PAD_MODES = {"reflect": 0, "edge": 1, "constant": 2}
_AREA_METHODS = {"sum": 0, "abs_sum": 1, "trapz": 2}
_GAUSSIAN_MODES = {"reflect": 0, "constant": 1, "nearest": 2, "mirror": 3, "wrap": 4}


class SNV(StatelessOperator):
    """Standard Normal Variate normalisation."""

    _C_PREFIX = "n4m_transform_snv"

    def __init__(self, with_mean: bool = True, with_std: bool = True, ddof: int = 0):
        super().__init__()
        _snv_parameters(with_mean, with_std, ddof)
        self.with_mean = with_mean
        self.with_std = with_std
        self.ddof = ddof
        self._handle_config = None

    def set_params(self, **params):
        names = ("with_mean", "with_std", "ddof")
        unknown = set(params) - set(names)
        if unknown:
            raise ValueError(f"Unknown SNV parameter(s): {sorted(unknown)}")
        merged = {name: params.get(name, getattr(self, name)) for name in names}
        config = _snv_parameters(**merged)
        for name, value in merged.items():
            setattr(self, name, value)
        if self._handle_config != config:
            self._invalidate_handle()
        return self

    def _invalidate_handle(self) -> None:
        # SNV has no learned state; a new configuration preserves an earlier fit.
        was_fitted: bool = self._fitted
        self._destroy()
        self._fitted: bool = was_fitted

    def _ensure_handle(self):
        config = _snv_parameters(self.with_mean, self.with_std, self.ddof)
        if self._handle_config != config:
            self._invalidate_handle()
        handle = super()._ensure_handle()
        self._handle_config = config
        return handle

    def _create_handle(self):
        with_mean, with_std, ddof = _snv_parameters(
            self.with_mean, self.with_std, self.ddof
        )
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_snv_create(
                ctypes.byref(h),
                ctypes.c_int(with_mean),
                ctypes.c_int(with_std),
                ctypes.c_int(ddof),
            ),
            "n4m_transform_snv_create",
        )
        return h


class LSNV(StatelessOperator):
    """Sliding-window (local) SNV."""

    _C_PREFIX = "n4m_transform_local_snv"

    def __init__(
        self, window: int = 11, pad_mode: str = "reflect", constant_value: float = 0.0
    ):
        super().__init__()
        self.window = int(window)
        self.pad_mode = str(pad_mode)
        self.constant_value = float(constant_value)

    def _create_handle(self):
        h = ctypes.c_void_p()
        try:
            mode = _LSNV_PAD_MODES[self.pad_mode]
        except KeyError as exc:
            raise ValueError(f"Unknown LSNV pad mode: {self.pad_mode}") from exc
        check(
            lib.n4m_transform_local_snv_create(
                ctypes.byref(h),
                ctypes.c_int32(self.window),
                ctypes.c_int32(mode),
                ctypes.c_double(self.constant_value),
            ),
            "n4m_transform_local_snv_create",
        )
        return h


class RNV(StatelessOperator):
    """Robust SNV using median + k * MAD."""

    _C_PREFIX = "n4m_transform_robust_snv"

    def __init__(
        self, with_center: bool = True, with_scale: bool = True, k: float = 1.4826
    ):
        super().__init__()
        self.with_center = bool(with_center)
        self.with_scale = bool(with_scale)
        self.k = float(k)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_robust_snv_create(
                ctypes.byref(h),
                ctypes.c_int(1 if self.with_center else 0),
                ctypes.c_int(1 if self.with_scale else 0),
                ctypes.c_double(self.k),
            ),
            "n4m_transform_robust_snv_create",
        )
        return h


class AreaNormalization(StatelessOperator):
    """Per-row area normalisation."""

    _C_PREFIX = "n4m_transform_area_normalization"

    def __init__(self, method: str = "sum"):
        super().__init__()
        self.method = str(method)

    def _create_handle(self):
        h = ctypes.c_void_p()
        try:
            method = _AREA_METHODS[self.method]
        except KeyError as exc:
            raise ValueError(
                f"Unknown AreaNormalization method: {self.method}"
            ) from exc
        check(
            lib.n4m_transform_area_normalization_create(
                ctypes.byref(h), ctypes.c_int32(method)
            ),
            "n4m_transform_area_normalization_create",
        )
        return h


class _TrainingRangeOperator(StatelessOperator):
    """Column scaler that keeps the statistics of the rows given to ``fit``."""

    _ROLE = ""

    def fit(self, X, y=None):  # noqa: D401 - sklearn protocol
        """Learn the column statistics of ``X``."""
        from .. import roles

        self._role = getattr(roles, self._ROLE)(**self.get_params()).fit(as_f64_2d(X))
        self._fitted = True
        return self

    def transform(self, X) -> np.ndarray:
        """Scale ``X``. Without ``fit``, the statistics come from ``X`` itself."""
        if not self._fitted:
            return super().transform(X)
        return self._role.transform(as_f64_2d(X))


class Normalize(_TrainingRangeOperator):
    """Column-wise normalisation with the statistics of the training rows."""

    _ROLE = "Normalize"
    _C_PREFIX = "n4m_transform_normalize"

    def __init__(self, feature_min: float = -1.0, feature_max: float = 1.0):
        super().__init__()
        self.feature_min = float(feature_min)
        self.feature_max = float(feature_max)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_normalize_create(
                ctypes.byref(h),
                ctypes.c_double(self.feature_min),
                ctypes.c_double(self.feature_max),
            ),
            "n4m_transform_normalize_create",
        )
        return h


class SimpleScale(_TrainingRangeOperator):
    """Column-wise scaling to ``[0, 1]`` over the training rows."""

    _ROLE = "SimpleScale"
    _C_PREFIX = "n4m_transform_simple_scale"

    def __init__(self):
        super().__init__()

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_simple_scale_create(ctypes.byref(h)),
            "n4m_transform_simple_scale_create",
        )
        return h


class LogTransform(StatefulOperator):
    """Element-wise logarithm with optional fit-time auto-offset."""

    _C_PREFIX = "n4m_transform_log_transform"

    def __init__(
        self,
        base: float = 0.0,
        offset: float = 0.0,
        auto_offset: bool = True,
        min_value: float = 1e-8,
    ):
        super().__init__()
        self.base = float(base)
        self.offset = float(offset)
        self.auto_offset = bool(auto_offset)
        self.min_value = float(min_value)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_log_transform_create(
                ctypes.byref(h),
                ctypes.c_double(self.base),
                ctypes.c_double(self.offset),
                ctypes.c_int(1 if self.auto_offset else 0),
                ctypes.c_double(self.min_value),
            ),
            "n4m_transform_log_transform_create",
        )
        return h


class MSC(StatefulOperator):
    """Multiplicative Scatter Correction.

    Fit learns the mean reference spectrum from the training matrix. Transform
    regresses each row against that reference and applies the conventional
    row-wise MSC correction used by prospectr and pls.
    """

    _C_PREFIX = "n4m_transform_msc"

    def __init__(self):
        super().__init__()

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(lib.n4m_transform_msc_create(ctypes.byref(h)), "n4m_transform_msc_create")
        return h

    @property
    def reference_(self) -> np.ndarray:
        """Copy the fitted reference spectrum for portable prediction later."""
        if not self._fitted:
            raise NotFittedError("MSC must be fitted before exporting its reference")
        cols = ctypes.c_int64()
        check(
            lib.n4m_transform_msc_reference_size(
                self._ensure_handle(), ctypes.byref(cols)
            ),
            "n4m_transform_msc_reference_size",
        )
        reference = np.empty(cols.value, dtype=np.float64)
        check(
            lib.n4m_transform_msc_get_reference(
                self._ensure_handle(),
                reference.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(cols.value),
            ),
            "n4m_transform_msc_get_reference",
        )
        return reference

    def restore_reference(self, reference) -> "MSC":
        """Restore a training reference without refitting on prediction data."""
        values = np.asarray(reference, dtype=np.float64)
        if values.ndim != 1 or values.size < 2 or not np.all(np.isfinite(values)):
            raise ValueError(
                "MSC reference must be a finite vector of at least two values"
            )
        values = np.ascontiguousarray(values)
        check(
            lib.n4m_transform_msc_set_reference(
                self._fit_handle(),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(values.size),
            ),
            "n4m_transform_msc_set_reference",
        )
        self.n_features_in_ = values.size
        self._fitted = True
        return self


class EMSC(StatefulOperator):
    """Extended Multiplicative Scatter Correction (polynomial)."""

    _C_PREFIX = "n4m_transform_emsc"

    def __init__(self, degree: int = 2):
        super().__init__()
        self.degree = int(degree)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_emsc_create(ctypes.byref(h), ctypes.c_int32(self.degree)),
            "n4m_transform_emsc_create",
        )
        return h

    @property
    def reference_(self) -> np.ndarray:
        """Copy the fitted training reference for a portable EMSC replay."""
        if not self._fitted:
            raise NotFittedError("EMSC must be fitted before exporting its reference")
        cols = ctypes.c_int64()
        check(
            lib.n4m_transform_emsc_reference_size(
                self._ensure_handle(), ctypes.byref(cols)
            ),
            "n4m_transform_emsc_reference_size",
        )
        reference = np.empty(cols.value, dtype=np.float64)
        check(
            lib.n4m_transform_emsc_get_reference(
                self._ensure_handle(),
                reference.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(cols.value),
            ),
            "n4m_transform_emsc_get_reference",
        )
        return reference

    def restore_reference(self, reference) -> "EMSC":
        """Restore a reference fitted with the same polynomial degree."""
        values = np.asarray(reference, dtype=np.float64)
        if (
            values.ndim != 1
            or values.size < self.degree + 2
            or not np.all(np.isfinite(values))
        ):
            raise ValueError("EMSC reference must be finite with degree + 2 values")
        values = np.ascontiguousarray(values)
        check(
            lib.n4m_transform_emsc_set_reference(
                self._fit_handle(),
                values.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(values.size),
            ),
            "n4m_transform_emsc_set_reference",
        )
        self.n_features_in_ = values.size
        self._fitted = True
        return self


class BaselineCenter(StatefulOperator):
    """Column-mean baseline centering."""

    _C_PREFIX = "n4m_transform_baseline_center"

    def __init__(self):
        super().__init__()

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_baseline_center_create(ctypes.byref(h)),
            "n4m_transform_baseline_center_create",
        )
        return h


class Derivate(StatefulOperator):
    """Finite-difference derivative along the wavelength axis."""

    _C_PREFIX = "n4m_transform_derivative"

    def __init__(self, order: int = 1, delta: float = 1.0):
        super().__init__()
        self.order = int(order)
        self.delta = float(delta)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_derivative_create(
                ctypes.byref(h),
                ctypes.c_int32(self.order),
                ctypes.c_double(self.delta),
            ),
            "n4m_transform_derivative_create",
        )
        return h

    def transform(self, X):
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted before transform")
        from .._matrix import as_f64_2d

        X = as_f64_2d(X)
        out_cols = int(
            lib.n4m_transform_derivative_output_cols(
                ctypes.c_int32(self.order), ctypes.c_int64(X.shape[1])
            )
        )
        if out_cols <= 0:
            raise ValueError(
                "Derivate output has no columns; order must be smaller than input width"
            )
        return self._call_transform(X, (X.shape[0], out_cols))


class SavitzkyGolay(StatelessOperator):
    """scipy.signal.savgol_filter parity."""

    _C_PREFIX = "n4m_transform_savitzky_golay"

    def __init__(
        self,
        window_length: int = 5,
        polyorder: int = 2,
        deriv: int = 0,
        delta: float = 1.0,
        mode: str = "mirror",
        cval: float = 0.0,
    ):
        super().__init__()
        self.window_length = _int32_parameter("window_length", window_length)
        self.polyorder = _int32_parameter("polyorder", polyorder)
        self.deriv = _int32_parameter("deriv", deriv)
        self.delta = float(delta)
        self.mode = str(mode)
        self.cval = float(cval)

    def _create_handle(self):
        h = ctypes.c_void_p()
        try:
            mode_int = _SAVGOL_MODES[self.mode]
        except KeyError as exc:
            raise ValueError(f"Unknown SavitzkyGolay mode: {self.mode}") from exc
        check(
            lib.n4m_transform_savitzky_golay_create(
                ctypes.byref(h),
                ctypes.c_int32(_int32_parameter("window_length", self.window_length)),
                ctypes.c_int32(_int32_parameter("polyorder", self.polyorder)),
                ctypes.c_int32(_int32_parameter("deriv", self.deriv)),
                ctypes.c_double(self.delta),
                ctypes.c_int(mode_int),
                ctypes.c_double(self.cval),
            ),
            "n4m_transform_savitzky_golay_create",
        )
        return h


class NorrisWilliams(StatelessOperator):
    """Segment smoothing followed by gap finite differences."""

    _C_PREFIX = "n4m_transform_norris_williams"

    def __init__(
        self,
        segment: int = 5,
        gap: int = 5,
        derivative_order: int = 1,
        delta: float = 1.0,
    ):
        super().__init__()
        self.segment = int(segment)
        self.gap = int(gap)
        self.derivative_order = int(derivative_order)
        self.delta = float(delta)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_norris_williams_create(
                ctypes.byref(h),
                ctypes.c_int32(self.segment),
                ctypes.c_int32(self.gap),
                ctypes.c_int32(self.derivative_order),
                ctypes.c_double(self.delta),
            ),
            "n4m_transform_norris_williams_create",
        )
        return h


class Gaussian(StatelessOperator):
    """SciPy-compatible 1-D Gaussian filter along the wavelength axis."""

    _C_PREFIX = "n4m_transform_gaussian"

    def __init__(
        self,
        sigma: float = 1.0,
        order: int = 0,
        mode: str = "reflect",
        cval: float = 0.0,
        truncate: float = 4.0,
    ):
        super().__init__()
        self.sigma = float(sigma)
        self.order = int(order)
        self.mode = str(mode)
        self.cval = float(cval)
        self.truncate = float(truncate)

    def _create_handle(self):
        h = ctypes.c_void_p()
        try:
            mode = _GAUSSIAN_MODES[self.mode]
        except KeyError as exc:
            raise ValueError(f"Unknown Gaussian mode: {self.mode}") from exc
        check(
            lib.n4m_transform_gaussian_create(
                ctypes.byref(h),
                ctypes.c_double(self.sigma),
                ctypes.c_int32(self.order),
                ctypes.c_int(mode),
                ctypes.c_double(self.cval),
                ctypes.c_double(self.truncate),
            ),
            "n4m_transform_gaussian_create",
        )
        return h


class FirstDerivative(StatelessOperator):
    """``np.gradient(X, delta, axis=1, edge_order=...)`` (shape-preserving)."""

    _C_PREFIX = "n4m_transform_first_derivative"

    def __init__(self, delta: float = 1.0, edge_order: int = 2):
        super().__init__()
        self.delta = float(delta)
        self.edge_order = int(edge_order)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_first_derivative_create(
                ctypes.byref(h),
                ctypes.c_double(self.delta),
                ctypes.c_int32(self.edge_order),
            ),
            "n4m_transform_first_derivative_create",
        )
        return h


class SecondDerivative(StatelessOperator):
    """Two passes of ``np.gradient`` (shape-preserving)."""

    _C_PREFIX = "n4m_transform_second_derivative"

    def __init__(self, delta: float = 1.0, edge_order: int = 2):
        super().__init__()
        self.delta = float(delta)
        self.edge_order = int(edge_order)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_second_derivative_create(
                ctypes.byref(h),
                ctypes.c_double(self.delta),
                ctypes.c_int32(self.edge_order),
            ),
            "n4m_transform_second_derivative_create",
        )
        return h


class ToAbsorbance(StatelessOperator):
    """A = -log10(max(R, epsilon)). Optional %-scaling."""

    _C_PREFIX = "n4m_transform_to_absorbance"

    def __init__(
        self,
        is_percent: bool = False,
        epsilon: float = 1e-10,
        clip_negative: bool = True,
    ):
        super().__init__()
        self.is_percent = bool(is_percent)
        self.epsilon = float(epsilon)
        self.clip_negative = bool(clip_negative)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_to_absorbance_create(
                ctypes.byref(h),
                ctypes.c_int(1 if self.is_percent else 0),
                ctypes.c_double(self.epsilon),
                ctypes.c_int(1 if self.clip_negative else 0),
            ),
            "n4m_transform_to_absorbance_create",
        )
        return h


class FromAbsorbance(StatelessOperator):
    """R = 10**(-A), optionally returned as percent."""

    _C_PREFIX = "n4m_transform_from_absorbance"

    def __init__(self, is_percent: bool = False):
        super().__init__()
        self.is_percent = bool(is_percent)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_from_absorbance_create(
                ctypes.byref(h), ctypes.c_int(1 if self.is_percent else 0)
            ),
            "n4m_transform_from_absorbance_create",
        )
        return h


class PercentToFraction(StatelessOperator):
    """Convert percent reflectance/transmittance to fraction."""

    _C_PREFIX = "n4m_transform_percent_to_fraction"

    def __init__(self):
        super().__init__()

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_percent_to_fraction_create(ctypes.byref(h)),
            "n4m_transform_percent_to_fraction_create",
        )
        return h


class FractionToPercent(StatelessOperator):
    """Convert fractional reflectance/transmittance to percent."""

    _C_PREFIX = "n4m_transform_fraction_to_percent"

    def __init__(self):
        super().__init__()

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_fraction_to_percent_create(ctypes.byref(h)),
            "n4m_transform_fraction_to_percent_create",
        )
        return h


class KubelkaMunk(StatelessOperator):
    """KM = (1 - R)^2 / (2 R), with R guarded by epsilon."""

    _C_PREFIX = "n4m_transform_kubelka_munk"

    def __init__(self, is_percent: bool = False, epsilon: float = 1e-10):
        super().__init__()
        self.is_percent = bool(is_percent)
        self.epsilon = float(epsilon)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_kubelka_munk_create(
                ctypes.byref(h),
                ctypes.c_int(1 if self.is_percent else 0),
                ctypes.c_double(self.epsilon),
            ),
            "n4m_transform_kubelka_munk_create",
        )
        return h


__all__ = [
    "AreaNormalization",
    "BaselineCenter",
    "Derivate",
    "EMSC",
    "FirstDerivative",
    "FractionToPercent",
    "FromAbsorbance",
    "Gaussian",
    "KubelkaMunk",
    "LSNV",
    "LogTransform",
    "MSC",
    "Normalize",
    "NorrisWilliams",
    "PercentToFraction",
    "RNV",
    "SNV",
    "SavitzkyGolay",
    "SecondDerivative",
    "SimpleScale",
    "ToAbsorbance",
]
