# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Sparse regression estimators backed by the libn4m C ABI."""

from __future__ import annotations

import ctypes
from typing import Any

import numpy as np

from n4m._impl import native as _native
from n4m._impl.affine_result import AffineMethodResultRegressor


def _groups_i32(
    group_assignment: Any, n_features: int, *, name: str = "group_assignment"
) -> np.ndarray:
    groups = np.asarray(group_assignment, dtype=object)
    if groups.ndim != 1 or groups.size != n_features:
        raise ValueError("group_assignment must contain one ID per X feature")
    if any(
        isinstance(group, (bool, np.bool_))
        or not isinstance(group, (int, np.integer))
        or group < 0
        or group > np.iinfo(np.int32).max
        for group in groups
    ):
        raise ValueError(f"{name} must contain nonnegative int32 integers")
    return np.ascontiguousarray(groups, dtype=np.int32)


def _keep_groups_i32(keep_groups: Any) -> np.ndarray:
    values = np.asarray(keep_groups, dtype=object)
    if values.ndim > 1 or not values.size:
        raise ValueError("keep_groups must be an integer or a nonempty integer vector")
    return _groups_i32(values.reshape(-1), values.size, name="keep_groups")


def group_sparse_pls(
    X: Any,
    y: Any,
    *,
    n_components: int = 2,
    group_assignment: Any,
    keep_groups: Any = 0,
    mode: str = "regression",
    scale: bool = True,
    max_iter: int = 500,
    tol: float = 1e-6,
) -> dict[str, np.ndarray | float | bytes]:
    """Return native GroupSparsePLS coefficients and fit means."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or not all(X_arr.shape) or not np.isfinite(X_arr).all():
        raise ValueError("X must be a nonempty finite 2-D matrix")
    y_arr = np.asarray(y, dtype=np.float64)
    if y_arr.ndim not in (1, 2) or y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError("y must have one row per X sample")
    if y_arr.size == 0 or not np.isfinite(y_arr).all():
        raise ValueError("y must be nonempty and finite")
    if (
        isinstance(n_components, (bool, np.bool_))
        or not isinstance(n_components, (int, np.integer))
        or not 1 <= n_components <= np.iinfo(np.int32).max
    ):
        raise ValueError("n_components must be a positive int32 integer")
    groups = _groups_i32(group_assignment, X_arr.shape[1])
    keep = _keep_groups_i32(keep_groups)
    if mode not in ("regression", "canonical"):
        raise ValueError("mode must be regression or canonical")
    if not isinstance(scale, (bool, np.bool_)):
        raise TypeError("scale must be boolean")
    if (
        isinstance(max_iter, (bool, np.bool_))
        or not isinstance(max_iter, (int, np.integer))
        or not 1 <= max_iter <= np.iinfo(np.int32).max
    ):
        raise ValueError("max_iter must be a positive int32 integer")
    return _native._fit_method_result(
        "n4m_estimators_group_sparse_pls_fit_v2",
        X_arr,
        y_arr,
        groups.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(groups.size),
        keep.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int64(keep.size),
        ctypes.c_int32(mode == "canonical"),
        ctypes.c_int32(bool(scale)),
        ctypes.c_int32(max_iter),
        ctypes.c_double(tol),
        matrices=("coefficients", "x_mean", "y_mean", "predictions"),
        scalars=(),
        n_components=int(n_components),
        solver=1,  # N4M_SOLVER_SIMPLS
        center_x=True,
        scale_x=False,
        center_y=True,
        scale_y=False,
        as_model=True,
    )


class GroupSparsePLS(AffineMethodResultRegressor):
    """Group PLS (gPLS) with held-out prediction from native coefficients.

    ``group_assignment`` contains one nonnegative int32 ID per input feature.
    IDs may be nonconsecutive. ``keep_groups`` sets the number of retained
    groups per component. A value of zero retains all groups.
    """

    def __init__(
        self,
        n_components: int = 2,
        *,
        group_assignment: Any = None,
        keep_groups: Any = 0,
        mode: str = "regression",
        scale: bool = True,
        max_iter: int = 500,
        tol: float = 1e-6,
    ) -> None:
        self.n_components = n_components
        self.group_assignment = group_assignment
        self.keep_groups = keep_groups
        self.mode = mode
        self.scale = scale
        self.max_iter = max_iter
        self.tol = tol

    def _fit_native(self, X: Any, y: Any) -> dict[str, np.ndarray | float | bytes]:
        return group_sparse_pls(
            X,
            y,
            n_components=self.n_components,
            group_assignment=self.group_assignment,
            keep_groups=self.keep_groups,
            mode=self.mode,
            scale=self.scale,
            max_iter=self.max_iter,
            tol=self.tol,
        )


__all__ = ["GroupSparsePLS", "group_sparse_pls"]
