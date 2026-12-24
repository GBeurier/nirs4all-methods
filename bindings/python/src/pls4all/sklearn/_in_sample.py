"""Sklearn-compatible wrappers for additional native PLS methods.

Several C kernels capture only what was computed during the fit (often a
moving window, local refit, or non-linear basis without a global coefficient
matrix). Predict-on-arbitrary-new-X for those methods would require either:

* a coefficient export in the C ABI (planned follow-up), or
* re-fitting on (X_train, y_train) + X_new at predict time (which the
  user can do explicitly via tier 1).

Methods without coefficients remain **fit-only sklearn estimators**. Robust
PLS, Ridge-PLS, Continuum Regression, Group Sparse PLS, Fused Sparse PLS,
Bagging PLS, Boosting PLS, and Random Subspace PLS live here for compatibility and
use the shared coefficient-backed MethodResult predictor on held-out rows.

For fit-only estimators, ``fit(X, y)`` runs the C kernel and stores
``self.predictions_`` (1-D
  or 2-D, matching the y shape on the way in).
* ``predict(X)`` returns ``self.predictions_`` iff X has the same values as
  the training matrix. Otherwise it raises an
  informative :class:`NotImplementedError` explaining the limitation
  and pointing at the tier-1 entry point.

The fit-only contract makes these classes usable in:

* end-of-pipeline reporting (e.g. ``fit(X_train, y).predictions_``),
* exploration / training-set diagnostics,
* sklearn ``cross_val_score`` with ``cv="prefit"`` workflows that
  refit per fold via the wrapper itself.

Only the fit-only classes are unsuitable for ``Pipeline(... → predict(X_new))``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import r2_score
from sklearn.utils.validation import check_is_fitted

from .. import _methods
from .._context import Context
from .._types import Algorithm, Deflation, Solver
from ._base import _validate_X_y_no_mutate
from ._method_result import _MethodResultRegressor


class _InSampleOnlyRegressor(BaseEstimator, RegressorMixin):
    """Base for fit-only PLS-style regressors.

    Subclasses override :meth:`_run_fit` to call the tier-1 fit function
    and return a :class:`MethodResult` whose ``predictions`` matrix
    holds the in-sample fit.

    Predict-on-new-X is impossible for these methods because their C
    MethodResult does not export regression coefficients (no global
    coef matrix to multiply against). ``predict(X)`` therefore only
    works when ``X`` matches the training X by **array content** —
    not by Python object identity, which would reject copies/views and
    silently fail across processes.
    """

    predictions_: np.ndarray | None = None
    _X_train_: np.ndarray | None = None

    def _run_fit(self, ctx: Context, X: np.ndarray, y: np.ndarray) -> Any:
        raise NotImplementedError

    def fit(self, X, y):
        X_arr, y_arr, y_ndim_orig = _validate_X_y_no_mutate(X, y)
        ctx = Context()
        result = self._run_fit(ctx, X_arr, y_arr)
        # Standardise predictions to numpy (n, q) then optionally ravel.
        preds = np.asarray(result.matrix("predictions"), dtype=np.float64)
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        if y_ndim_orig == 1 and preds.shape[1] == 1:
            preds = preds.ravel()
        self.predictions_ = preds
        self.n_features_in_ = int(X_arr.shape[1])
        self._y_ndim_ = y_ndim_orig
        # Snapshot training X content so predict(X) can verify by value
        # rather than by id() (rejecting copies / views / pickled fits).
        self._X_train_ = X_arr.copy()
        return self

    def predict(self, X):
        check_is_fitted(self, ["predictions_", "_X_train_"])
        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        if X_arr.shape != self._X_train_.shape or not np.array_equal(
            X_arr, self._X_train_
        ):
            cls = type(self).__name__
            raise NotImplementedError(
                f"{cls} is an in-sample-only estimator: its C kernel "
                f"does not export regression coefficients, so predict-on-"
                f"new-X is not possible without refitting. Pass the same "
                f"X (by value, copies / views OK) used in fit() to "
                f"retrieve the stored predictions, or call "
                f"pls4all._methods directly to refit."
            )
        return self.predictions_


def _basic_cfg(n_components: int) -> Any:
    """Standard PLS regression Config used by every in-sample wrapper."""
    from .._config import Config

    cfg = Config()
    cfg.algorithm = Algorithm.PLS_REGRESSION
    cfg.solver = Solver.SIMPLS
    cfg.deflation = Deflation.REGRESSION
    cfg.n_components = int(n_components)
    cfg.center_x = True
    cfg.scale_x = False
    cfg.center_y = True
    cfg.scale_y = False
    return cfg


# ----------------------------------------------------------------------
# Regressors with extra fit-time parameters
# ----------------------------------------------------------------------


class WeightedPLSRegression(_InSampleOnlyRegressor):
    """Sample-weighted PLS (sqrt(w)-prescaled SIMPLS)."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def fit(self, X, y, sample_weight=None):
        if sample_weight is None:
            raise ValueError("WeightedPLSRegression.fit requires `sample_weight`")
        self._sample_weight = np.ascontiguousarray(
            sample_weight, dtype=np.float64
        ).ravel()
        return super().fit(X, y)

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.weighted_pls_fit(
                ctx, cfg, X, y, sample_weights=self._sample_weight
            )
        finally:
            cfg.close()


class RobustPLSRegression(_MethodResultRegressor):
    """Partial robust M-regression with L1-median centring and no scaling."""

    _native_affine_model = True

    def __init__(
        self, n_components: int = 2, *, huber_k: float = 1.345, max_irls_iter: int = 20
    ) -> None:
        self.n_components = n_components
        self.huber_k = huber_k
        self.max_irls_iter = max_irls_iter

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.robust_pls_fit(
                ctx,
                cfg,
                X,
                y,
                huber_k=float(self.huber_k),
                max_irls_iter=int(self.max_irls_iter),
            )
        finally:
            cfg.close()


class RidgePLSRegression(_MethodResultRegressor):
    """L2-augmented PLS regression with held-out prediction."""

    _native_affine_model = True

    def __init__(self, n_components: int = 2, *, ridge_lambda: float = 1.0) -> None:
        self.n_components = n_components
        self.ridge_lambda = ridge_lambda

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.ridge_pls_fit(
                ctx, cfg, X, y, ridge_lambda=float(self.ridge_lambda)
            )
        finally:
            cfg.close()


class ContinuumRegression(_MethodResultRegressor):
    """Stone-Brooks continuum regression with alpha in [0, 1) with held-out prediction."""

    _native_affine_model = True

    def __init__(self, n_components: int = 2, *, alpha: float = 0.5) -> None:
        self.n_components = n_components
        self.alpha = alpha

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.continuum_regression_fit(
                ctx, cfg, X, y, alpha=float(self.alpha)
            )
        finally:
            cfg.close()


class RecursivePLSRegression(_InSampleOnlyRegressor):
    """Moving-window recursive PLS.

    Row ``i`` is predicted by the model of the ``window_size`` rows before it.
    The first ``window_size`` rows have no such model: their ``predictions_``
    are NaN and ``score`` leaves them out.
    """

    def __init__(self, n_components: int = 2, *, window_size: int = 50) -> None:
        self.n_components = n_components
        self.window_size = window_size

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            result = _methods.recursive_pls_run(
                ctx, cfg, X, y, window_size=int(self.window_size)
            )
        finally:
            cfg.close()
        self._predicted_ = result.vector_int("in_window").astype(bool)
        return result

    def fit(self, X, y):
        super().fit(X, y)
        self.predictions_[~self._predicted_] = np.nan
        return self

    def __setstate__(self, state):
        # 1.10 stored 0 for the rows without a model, and did not mark them.
        if "predictions_" in state and "_predicted_" not in state:
            predictions = np.array(state["predictions_"])
            predicted = np.arange(len(predictions)) >= int(state["window_size"])
            predictions[~predicted] = np.nan
            state = dict(state, predictions_=predictions, _predicted_=predicted)
        super().__setstate__(state)

    def score(self, X, y, sample_weight=None):
        """R2 of the rows that have a prediction."""
        kept = self._predicted_
        predictions = self.predict(X)[kept]
        if sample_weight is not None:
            sample_weight = np.asarray(sample_weight)[kept]
        return r2_score(np.asarray(y)[kept], predictions, sample_weight=sample_weight)


class LWPLSRegression(_InSampleOnlyRegressor):
    """Local PLS: an ordinary PLS on the ``n_neighbors`` nearest training rows.

    These rows all have the same weight. For distance weights, use
    ``n4m.roles.LWPLS(mode="weighted")``.
    """

    def __init__(self, n_components: int = 2, *, n_neighbors: int = 30) -> None:
        self.n_components = n_components
        self.n_neighbors = n_neighbors

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.lw_pls_fit(
                ctx, cfg, X, y, n_neighbors=int(self.n_neighbors)
            )
        finally:
            cfg.close()


class MissingAwareNipalsRegression(_InSampleOnlyRegressor):
    """Nelson 1996 missing-aware NIPALS PLS."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.missing_aware_nipals_fit(ctx, cfg, X, y)
        finally:
            cfg.close()


class GroupSparsePLSRegression(_MethodResultRegressor):
    """Group PLS (gPLS) with held-out prediction from native coefficients."""

    _native_affine_model = True

    def __init__(
        self,
        n_components: int = 2,
        *,
        group_assignment=None,
        keep_groups=0,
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

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.group_sparse_pls_fit(
                ctx, cfg, X, y, group_assignment=self.group_assignment,
                keep_groups=self.keep_groups, mode=self.mode, scale=self.scale,
                max_iter=self.max_iter, tol=self.tol,
            )
        finally:
            cfg.close()


class FusedSparsePLSRegression(_MethodResultRegressor):
    """Fused-sparse PLS — L1 + adjacent-coef smoothing."""

    _native_affine_model = True

    def __init__(
        self,
        n_components: int = 2,
        *,
        l1_lambda: float = 0.05,
        fusion_lambda: float = 0.05,
    ) -> None:
        self.n_components = n_components
        self.l1_lambda = l1_lambda
        self.fusion_lambda = fusion_lambda

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.fused_sparse_pls_fit(
                ctx,
                cfg,
                X,
                y,
                l1_lambda=float(self.l1_lambda),
                fusion_lambda=float(self.fusion_lambda),
            )
        finally:
            cfg.close()


# ----------------------------------------------------------------------
# Ensemble regressors (need n_estimators)
# ----------------------------------------------------------------------


class BaggingPLSRegression(_MethodResultRegressor):
    """Bagged PLS (Breiman 1996)."""

    _native_affine_model = True

    def __init__(
        self, n_components: int = 2, *, n_estimators: int = 50, seed: int = 0
    ) -> None:
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.seed = seed

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.bagging_pls_fit(
                ctx, cfg, X, y, n_estimators=int(self.n_estimators), seed=int(self.seed)
            )
        finally:
            cfg.close()


class GPRPLSRegression(_InSampleOnlyRegressor):
    """Gaussian-process head on SIMPLS training scores."""

    def __init__(
        self,
        n_components: int = 2,
        *,
        length_scale: float = 1.0,
        noise_level: float = 1e-3,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.length_scale = length_scale
        self.noise_level = noise_level
        self.seed = seed

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.gpr_pls_fit(
                ctx,
                cfg,
                X,
                y,
                n_components=int(self.n_components),
                length_scale=float(self.length_scale),
                noise_level=float(self.noise_level),
                seed=int(self.seed),
            )
        finally:
            cfg.close()


class BoostingPLSRegression(_MethodResultRegressor):
    """Boosted PLS regression."""

    _native_affine_model = True

    def __init__(
        self,
        n_components: int = 2,
        *,
        n_estimators: int = 50,
        learning_rate: float = 0.1,
    ) -> None:
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def _fit_method_result(self, ctx, X, y):
        if not np.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.boosting_pls_fit(
                ctx,
                cfg,
                X,
                y,
                n_estimators=int(self.n_estimators),
                learning_rate=float(self.learning_rate),
            )
        finally:
            cfg.close()


class RandomSubspacePLSRegression(_MethodResultRegressor):
    """Random-subspace PLS — Ho 1998."""

    _native_affine_model = True

    def __init__(
        self,
        n_components: int = 2,
        *,
        n_estimators: int = 50,
        features_per_subspace: int = 10,
        seed: int = 0,
    ) -> None:
        self.n_components = n_components
        self.n_estimators = n_estimators
        self.features_per_subspace = features_per_subspace
        self.seed = seed

    def _fit_method_result(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            return _methods.random_subspace_pls_fit(
                ctx,
                cfg,
                X,
                y,
                n_estimators=int(self.n_estimators),
                features_per_subspace=int(self.features_per_subspace),
                seed=int(self.seed),
            )
        finally:
            cfg.close()


# ----------------------------------------------------------------------
# Multi-block regressors (need X_blocks; X is the concatenated matrix)
# ----------------------------------------------------------------------


class SOPLSRegression(_InSampleOnlyRegressor):
    """Sequential & Orthogonalised multi-block PLS (Næs et al. 2011)."""

    def __init__(self, *, n_components_per_block=None, block_sizes=None) -> None:
        self.n_components_per_block = n_components_per_block
        self.block_sizes = block_sizes

    @property
    def n_components(self) -> int:
        return int(sum(self.n_components_per_block or [2]))

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            blocks = _split_blocks(X, self.block_sizes)
            comps = np.ascontiguousarray(self.n_components_per_block, dtype=np.int32)
            return _methods.so_pls_fit(
                ctx, cfg, X_blocks=blocks, Y=y, n_components_per_block=comps
            )
        finally:
            cfg.close()


class ROSARegression(_InSampleOnlyRegressor):
    """Response-Oriented Sequential Alternation (Liland & Næs 2016)."""

    def __init__(self, n_components: int = 2, *, block_sizes=None) -> None:
        self.n_components = n_components
        self.block_sizes = block_sizes

    def _run_fit(self, ctx, X, y):
        cfg = _basic_cfg(self.n_components)
        try:
            blocks = _split_blocks(X, self.block_sizes)
            return _methods.rosa_fit(
                ctx, cfg, X_blocks=blocks, Y=y, n_components=int(self.n_components)
            )
        finally:
            cfg.close()


def _split_blocks(X, block_sizes):
    """Split a concatenated row-major (n, sum(block_sizes)) matrix into
    a list of (n, k_i) blocks, contiguous in memory."""
    if not block_sizes:
        raise ValueError("block_sizes must be provided (list of ints)")
    sizes = list(block_sizes)
    if int(sum(sizes)) != X.shape[1]:
        raise ValueError(
            f"sum(block_sizes)={sum(sizes)} must equal X.shape[1]={X.shape[1]}"
        )
    out = []
    cursor = 0
    for k in sizes:
        block = np.ascontiguousarray(X[:, cursor : cursor + int(k)], dtype=np.float64)
        out.append(block)
        cursor += int(k)
    return out


__all__ = [
    "BaggingPLSRegression",
    "BoostingPLSRegression",
    "ContinuumRegression",
    "FusedSparsePLSRegression",
    "GPRPLSRegression",
    "GroupSparsePLSRegression",
    "LWPLSRegression",
    "MissingAwareNipalsRegression",
    "ROSARegression",
    "RandomSubspacePLSRegression",
    "RecursivePLSRegression",
    "RidgePLSRegression",
    "RobustPLSRegression",
    "SOPLSRegression",
    "WeightedPLSRegression",
]
# NOTE: ONPLSRegression deliberately NOT exposed: the on_pls_fit
# MethodResult is decomposition-only (joint/unique loadings + scores)
# and carries no `predictions` matrix, so the in-sample-only contract
# cannot be honored. Tier-1 access via pls4all.on_pls_fit remains.
