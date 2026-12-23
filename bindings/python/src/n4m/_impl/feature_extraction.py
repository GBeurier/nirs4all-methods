# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Orthogonalization and feature-extraction wrappers."""
from __future__ import annotations

import ctypes
from collections.abc import Sequence

import numpy as np

from .._errors import check
from .._ffi import lib
from .._matrix import as_f64_2d, numpy_to_view
from .estimator_base import StatefulOperator, StatelessOperator


def _as_f64_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = np.ascontiguousarray(arr)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


class OSC(StatefulOperator):
    """Orthogonal signal correction by the O-PLS orthogonal filter (Trygg and Wold, 2002).

    Removes ``n_components`` directions of ``X`` that are orthogonal to the univariate response ``y``
    (J. Chemometrics 16, 119-128, https://doi.org/10.1002/cem.695). With ``scale=True`` ``X`` and ``y``
    are centred and scaled by their column mean and sample standard deviation for the fit and the corrected
    spectra are returned on the input scale; with ``scale=False`` nothing is centred or scaled, so the filter
    acts on the raw matrix. A centred ``X`` of rank one is returned unchanged. The outputs equal
    ``pyopls.OPLS(scale=True)`` returned on the input scale.
    """

    _C_PREFIX = "n4m_transform_osc"

    def __init__(self, n_components: int = 1, scale: bool = True):
        super().__init__()
        self.n_components = int(n_components)
        self.scale = bool(scale)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_osc_create(
                ctypes.byref(h),
                ctypes.c_int32(self.n_components),
                ctypes.c_int(1 if self.scale else 0),
            ),
            "n4m_transform_osc_create",
        )
        return h

    def fit(self, X, y=None):  # noqa: D401
        if y is None:
            raise ValueError("OSC.fit requires y")
        X = as_f64_2d(X)
        y_arr = _as_f64_1d(y, "y")
        check(
            lib.n4m_transform_osc_fit(
                self._fit_handle(),
                numpy_to_view(X),
                y_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(y_arr.size),
            ),
            "n4m_transform_osc_fit",
        )
        self._fitted = True
        return self


class EPO(StatefulOperator):
    """External Parameter Orthogonalisation (Roger et al. 2003).

    ``transform`` removes the ``n_components`` leading principal directions of
    a difference matrix D from every row; new rows need no external parameter.
    ``fit(X, groups=...)`` builds D from rows of the same sample under several
    external conditions (X minus its group means), ``fit(X, differences=D)``
    takes D directly (rows of difference spectra); ``fit(X, d)`` uses the
    single regression direction of X on the measured parameter ``d``
    (``n_components`` must then be 1).
    """

    _C_PREFIX = "n4m_domain_adaptation_epo"

    def __init__(self, scale: bool = True, n_components: int = 1):
        super().__init__()
        self.scale = bool(scale)
        self.n_components = int(n_components)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_domain_adaptation_epo_create(ctypes.byref(h), ctypes.c_int(1 if self.scale else 0)),
            "n4m_domain_adaptation_epo_create",
        )
        return h

    def fit(self, X, d=None, *, groups=None, differences=None):  # noqa: D401
        X = as_f64_2d(X)
        if differences is not None:
            D = as_f64_2d(differences)
            check(
                lib.n4m_domain_adaptation_epo_fit_differences(
                    self._fit_handle(),
                    numpy_to_view(X),
                    numpy_to_view(D),
                    ctypes.c_int32(self.n_components),
                ),
                "n4m_domain_adaptation_epo_fit_differences",
            )
            self._fitted = True
            return self
        if groups is not None:
            g_arr = np.ascontiguousarray(np.asarray(groups, dtype=np.int64).ravel())
            check(
                lib.n4m_domain_adaptation_epo_fit_groups(
                    self._fit_handle(),
                    numpy_to_view(X),
                    g_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                    ctypes.c_int64(g_arr.size),
                    ctypes.c_int32(self.n_components),
                ),
                "n4m_domain_adaptation_epo_fit_groups",
            )
            self._fitted = True
            return self
        if d is None:
            raise ValueError("EPO.fit requires d, groups or differences")
        if self.n_components != 1:
            raise ValueError(
                "the regression difference of d has one direction: n_components must be 1"
            )
        d_arr = _as_f64_1d(d, "d")
        check(
            lib.n4m_domain_adaptation_epo_fit(
                self._fit_handle(),
                numpy_to_view(X),
                d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(d_arr.size),
            ),
            "n4m_domain_adaptation_epo_fit",
        )
        self._fitted = True
        return self

    def fit_transform(self, X, d=None, *, groups=None, differences=None) -> np.ndarray:
        """Fit, then apply the EPO projection to the same rows."""
        X_arr = as_f64_2d(X)
        fitted = self.fit(X_arr, d, groups=groups, differences=differences)
        return fitted.transform(X_arr)

    def transform_with_d(self, X, d) -> np.ndarray:
        """Apply the fitted regression projection, accepting one ``d`` per row."""
        if not self._fitted:
            raise RuntimeError("EPO must be fitted before transform_with_d")
        X_arr = as_f64_2d(X)
        d_arr = _as_f64_1d(d, "d")
        if d_arr.size != X_arr.shape[0]:
            raise ValueError("d length must match X rows")
        out = np.empty_like(X_arr)
        check(
            lib.n4m_domain_adaptation_epo_transform_with_d(
                self._ensure_handle(),
                numpy_to_view(X_arr),
                d_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int64(d_arr.size),
                numpy_to_view(out),
            ),
            "n4m_domain_adaptation_epo_transform_with_d",
        )
        return out


class _FlexibleProjection(StatefulOperator):
    """Shared output-width handling for FlexiblePCA/SVD."""

    def __init__(self, n_components: float = 5.0):
        super().__init__()
        self.n_components = float(n_components)

    def _create_handle(self):
        h = ctypes.c_void_p()
        create = getattr(lib, f"{self._C_PREFIX}_create")
        check(
            create(ctypes.byref(h), ctypes.c_double(self.n_components)),
            f"{self._C_PREFIX}_create",
        )
        return h

    def transform(self, X) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted before transform")
        X = as_f64_2d(X)
        out_cols = ctypes.c_int64()
        output_cols = getattr(lib, f"{self._C_PREFIX}_output_cols")
        check(output_cols(self._ensure_handle(), ctypes.byref(out_cols)),
              f"{self._C_PREFIX}_output_cols")
        return self._call_transform(X, (X.shape[0], int(out_cols.value)))


class FlexiblePCA(_FlexibleProjection):
    """PCA with integer or explained-variance component selection."""

    _C_PREFIX = "n4m_decomposition_flexible_pca"


class FlexibleSVD(_FlexibleProjection):
    """SVD with integer component selection."""

    _C_PREFIX = "n4m_decomposition_flexible_svd"


class FCKStaticTransformer(StatelessOperator):
    """Static fractional convolutional kernel bank transformer."""

    _C_PREFIX = "n4m_transform_fck_static"

    # Second names of ``alphas`` and ``sigmas``; reading them gives None.
    filter_orders = property(
        lambda self: None, lambda self, v: v is None or setattr(self, "alphas", v)
    )
    filter_scales = property(
        lambda self: None, lambda self, v: v is None or setattr(self, "sigmas", v)
    )

    def __init__(
        self,
        kernel_size: int,
        alphas: Sequence[float] | None = None,
        sigmas: Sequence[float] | None = None,
        *,
        filter_orders: Sequence[float] | None = None,
        filter_scales: Sequence[float] | None = None,
    ):
        super().__init__()
        if alphas is None:
            alphas = filter_orders
        if sigmas is None:
            sigmas = filter_scales
        if alphas is None or sigmas is None:
            raise ValueError("alphas/filter_orders and sigmas/filter_scales are required")
        self.kernel_size = int(kernel_size)
        self.alphas = np.ascontiguousarray(alphas, dtype=np.float64)
        self.sigmas = np.ascontiguousarray(sigmas, dtype=np.float64)

    def _create_handle(self):
        h = ctypes.c_void_p()
        check(
            lib.n4m_transform_fck_static_create(
                ctypes.byref(h),
                ctypes.c_int32(self.kernel_size),
                self.alphas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(self.alphas.size),
                self.sigmas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                ctypes.c_int32(self.sigmas.size),
            ),
            "n4m_transform_fck_static_create",
        )
        return h

    def transform(self, X) -> np.ndarray:
        X = as_f64_2d(X)
        self._ensure_handle()
        out_cols = ctypes.c_int32()
        check(
            lib.n4m_transform_fck_static_output_cols(
                ctypes.c_int32(self.alphas.size * self.sigmas.size),
                ctypes.c_int32(X.shape[1]),
                ctypes.byref(out_cols),
            ),
            "n4m_transform_fck_static_output_cols",
        )
        return self._call_transform(X, (X.shape[0], int(out_cols.value)))


__all__ = [
    "EPO",
    "FCKStaticTransformer",
    "FlexiblePCA",
    "FlexibleSVD",
    "OSC",
]
