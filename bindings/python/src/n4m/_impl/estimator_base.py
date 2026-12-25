# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Base classes for sklearn-style operator wrappers.

Each subclass declares a class-level ``_C_PREFIX`` constant (e.g. ``"n4m_transform_snv"``)
that the mixin uses to dispatch ``_create``, ``_transform``, ``_destroy``,
``_fit`` and ``_is_fitted`` calls on the FFI handle.
"""
from __future__ import annotations

import ctypes
import inspect
from typing import Any

import numpy as np

from .._context import OwnedHandle
from .._errors import check
from .._ffi import lib
from .._matrix import as_f64_2d, empty_like_f64, numpy_to_view
from .compat import BaseEstimator, TransformerMixin


class _NativeHandle(OwnedHandle, BaseEstimator):
    """Owner of one libn4m handle that follows the constructor parameters.

    Subclasses set ``_C_PREFIX`` and override :meth:`_create_handle` to invoke
    the corresponding ``n4m_*_create`` function with the constructor params.
    """

    _C_PREFIX: str = ""
    _handle: ctypes.c_void_p | None = None
    _fitted: bool = False
    _params_changed: bool = True

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if not name.startswith("_") and not name.endswith("_"):
            self.__dict__["_params_changed"] = True

    # -- subclass hooks -----------------------------------------------------

    def _create_handle(self) -> ctypes.c_void_p:
        raise NotImplementedError

    # -- lifecycle ---------------------------------------------------------

    def _ensure_handle(self) -> ctypes.c_void_p:
        if self._handle is None or not self._handle.value:
            return self._fit_handle()
        return self._handle

    def _fit_handle(self) -> ctypes.c_void_p:
        """Return the handle for a new fit.

        When a parameter changed since the handle was made, the object takes the
        state and the handle of a new object with the present parameters. They
        are the parameters of the class that makes the handle: a subclass may
        have any constructor, for example ``__init__(self, **kwargs)``.
        """
        if self._params_changed or self._handle is None or not self._handle.value:
            owner = next(c for c in type(self).__mro__ if "_create_handle" in vars(c))
            names = inspect.signature(owner).parameters
            fresh = object.__new__(type(self))
            owner.__init__(fresh, **{name: getattr(self, name) for name in names})
            handle = fresh._create_handle()
            self._destroy()
            self.__dict__.update(vars(fresh), _handle=handle, _params_changed=False)
        return self._handle

    def _destroy(self) -> None:
        if self._handle is not None and self._handle.value:
            destroy = getattr(lib, f"{self._C_PREFIX}_destroy")
            destroy(self._handle)
        self._handle = None
        self._fitted = False

    def __del__(self) -> None:
        try:
            self._destroy()
        except Exception:
            pass


class _HandleEstimator(_NativeHandle, TransformerMixin):
    """Lifecycle scaffolding for a transformer backed by a libn4m handle."""

    def __init__(self) -> None:
        self._handle = None
        self._fitted = False

    # -- sklearn-style helpers --------------------------------------------

    def __sklearn_is_fitted__(self) -> bool:  # noqa: D401 - sklearn protocol
        """Return ``True`` if the operator has been fitted."""
        return self._fitted

    def _call_transform(self, X: np.ndarray, out_shape=None) -> np.ndarray:
        """Run ``n4m_<prefix>_transform`` on a 2-D F64 array.

        ``out_shape`` defaults to ``X.shape`` for shape-preserving operators.
        """
        if out_shape is None:
            out_shape = X.shape
        handle = self._ensure_handle()
        out = empty_like_f64(out_shape)
        x_view = numpy_to_view(X)
        out_view = numpy_to_view(out)
        transform = getattr(lib, f"{self._C_PREFIX}_transform")
        status = transform(handle, x_view, out_view)
        check(status, f"{self._C_PREFIX}_transform")
        return out

    def _call_inverse_transform(self, X: np.ndarray, out_shape=None) -> np.ndarray:
        """Run ``n4m_<prefix>_inverse_transform`` when the ABI exposes it."""
        if out_shape is None:
            out_shape = X.shape
        symbol = f"{self._C_PREFIX}_inverse_transform"
        inverse = getattr(lib, symbol, None)
        if inverse is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not expose inverse_transform in libn4m"
            )
        handle = self._ensure_handle()
        out = empty_like_f64(out_shape)
        status = inverse(handle, numpy_to_view(X), numpy_to_view(out))
        check(status, symbol)
        return out


class StatelessOperator(_HandleEstimator):
    """Wrapper for stateless operators (no ``fit`` needed)."""

    def _ensure_handle(self) -> ctypes.c_void_p:
        # Nothing is learned, so a changed parameter acts without a new fit.
        was_fitted = self._fitted
        handle = self._fit_handle()
        self._fitted = was_fitted
        return handle

    def fit(self, X, y=None):  # noqa: D401 - sklearn protocol
        """No-op: stateless operators don't need fitting."""
        X = as_f64_2d(X)
        self._ensure_handle()
        self._fitted = True
        return self

    def transform(self, X) -> np.ndarray:
        X = as_f64_2d(X)
        return self._call_transform(X)

    def fit_transform(self, X, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class StatefulOperator(_HandleEstimator):
    """Wrapper for stateful operators with a ``n4m_*_fit`` entry point."""

    def fit(self, X, y=None):  # noqa: D401 - sklearn protocol
        X = as_f64_2d(X)
        handle = self._fit_handle()
        fit = getattr(lib, f"{self._C_PREFIX}_fit")
        x_view = numpy_to_view(X)
        status = fit(handle, x_view)
        check(status, f"{self._C_PREFIX}_fit")
        self._fitted = True
        return self

    def transform(self, X) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{type(self).__name__} must be fitted before transform")
        X = as_f64_2d(X)
        return self._call_transform(X)

    def inverse_transform(self, X) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(
                f"{type(self).__name__} must be fitted before inverse_transform"
            )
        X = as_f64_2d(X)
        return self._call_inverse_transform(X)

    def fit_transform(self, X, y=None) -> np.ndarray:
        return self.fit(X, y).transform(X)


__all__ = ["_HandleEstimator", "_NativeHandle", "StatefulOperator", "StatelessOperator"]
