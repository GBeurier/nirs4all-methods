"""MethodResult-based regressors: sparse SIMPLS, CPPLS, ECR, DI-PLS,
MIR-PLS, MB-PLS, N-PLS, and the sparse PLS-DA classifier.

These wrap C-side `*_fit` functions that return a :class:`MethodResult`
carrying the regression coefficients and X/Y preprocessing stats. The
common predict-on-new-X path is provided by
:class:`_MethodResultRegressor`; subclasses only declare which tier-1
function to call and (if non-default) which result keys to read.

Methods deliberately NOT wrapped here:

* ``weighted_pls_fit`` — its sklearn wrapper still uses the fit-only
  contract because sample weights require a separate fit interface.
  Robust PLS, Ridge-PLS, and Continuum Regression already expose the
  coefficient triple and use the shared predictor from ``_in_sample``.
* ``recursive_pls_run`` / ``so_pls_fit`` / ``rosa_fit`` / ``lw_pls_fit``
  — return predictions only; locally-fitted models with no global
  coefficient export.
* ``on_pls_fit`` — decomposition only; no global predict-on-new-X path yet.
  Fused Sparse PLS, Bagging PLS, Boosting PLS, and Random Subspace PLS
  expose aggregate affine coefficients and predict via wrappers in
  ``_in_sample``. Group Sparse PLS is also promoted through a native
  predict-only affine model.
* ``missing_aware_nipals_fit`` / ``kernel_pls_fit`` — special preds
  paths (kernel needs alpha + kernel matrix); deferred to dedicated
  wrappers.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from .. import _methods
from .._context import Context
from ._method_result import _MethodResultRegressor


class SparseSimplsRegression(_MethodResultRegressor):
    """Sparse SIMPLS with soft-thresholded weights (Chun & Keles 2010).

    Same numerical kernel as :class:`SparsePLSRegression`, but wraps the
    dedicated ``sparse_simpls_fit`` C entry-point, which exposes weights
    + predictions alongside coefficients for downstream inspection.
    """

    _native_affine_model = True
    # An object pickled by 1.10 has no such attribute and was fitted without this scaling.
    scale_x = scale_y = False

    def __init__(self, n_components: int = 2,
                  *, sparsity_lambda: float = 0.05,
                  scale_x: bool = True, scale_y: bool = True) -> None:
        self.n_components = n_components
        self.sparsity_lambda = sparsity_lambda
        self.scale_x = scale_x
        self.scale_y = scale_y

    def _fit_method_result(self, ctx: Context, X, y):
        with _ManagedConfig(int(self.n_components)) as cfg:
            cfg.scale_x = bool(self.scale_x)
            cfg.scale_y = bool(self.scale_y)
            return _methods.sparse_simpls_fit(
                ctx, cfg, X, y,
                sparsity_lambda=float(self.sparsity_lambda))


class CPPLSRegression(_MethodResultRegressor):
    """Canonical Powered PLS (Indahl, Liland & Næs 2009).

    Default convention matches R `pls::cppls` with `lower=upper=0.5`:
    NIPALS PLS1 with X-only deflation, no column rescaling. The
    `gamma` parameter is recorded for downstream inspection but has
    no effect in this canonical path. To opt into the legacy
    `column-σ^γ-rescaled SIMPLS` recipe, set
    ``solver=pls4all.Solver.SIMPLS``.
    """

    _native_affine_model = True

    def __init__(self, n_components: int = 2, *, gamma: float = 0.5,
                 solver=None) -> None:
        self.n_components = n_components
        self.gamma = gamma
        self.solver = solver

    def _fit_method_result(self, ctx, X, y):
        from .._types import Solver
        with _ManagedConfig(int(self.n_components)) as cfg:
            cfg.solver = self.solver if self.solver is not None else Solver.NIPALS
            return _methods.cppls_fit(
                ctx, cfg, X, y, gamma=float(self.gamma))


class ECRegression(_MethodResultRegressor):
    """Elastic Component Regression (Liu 2013) — interpolates PCR (α=0)
    and PLS (α=1)."""

    _native_affine_model = True

    def __init__(self, n_components: int = 2, *, alpha: float = 0.5) -> None:
        self.n_components = n_components
        self.alpha = alpha

    def _fit_method_result(self, ctx, X, y):
        with _ManagedConfig(int(self.n_components)) as cfg:
            return _methods.ecr_fit(
                ctx, cfg, X, y, alpha=float(self.alpha))


class DIPLSRegression(_MethodResultRegressor):
    """Domain-invariant PLS (Nikzad-Langerodi 2018).

    `fit` requires the target-domain X via the ``X_target`` keyword.
    Sklearn pattern: ``DIPLSRegression(...).fit(X_source, y_source,
    X_target=X_t)``.

    The unlabeled target cohort participates in fitting: in CV, pass a
    cohort chosen independently of the held-out source fold. It is not
    stored after fit; fitted coefficients support prediction on fresh X,
    but do not reproduce the target-dependent training recipe.
    """

    _native_affine_model = True

    def __init__(self, n_components: int = 2,
                  *, di_lambda: float = 1.0) -> None:
        self.n_components = n_components
        self.di_lambda = di_lambda

    def fit(self, X, y, X_target=None):
        if X_target is None:
            raise ValueError(
                "DIPLSRegression.fit requires a `X_target` keyword "
                "(target-domain feature matrix)"
            )
        from sklearn.utils.validation import check_array

        from ._base import _validate_X_y_no_mutate

        X_arr, y_arr, y_ndim = _validate_X_y_no_mutate(X, y)
        if y_arr.shape[1] != 1:
            raise ValueError("DI-PLS currently supports exactly one response")
        target = check_array(X_target, dtype=np.float64, ensure_2d=True)
        if target.shape[0] < 2 or target.shape[1] < 2:
            raise ValueError("X_target must have at least two rows and columns")
        if target.shape[1] != X_arr.shape[1]:
            raise ValueError("X_target feature count must match X_source")
        if hasattr(X, "columns") or hasattr(X_target, "columns"):
            source_names = getattr(X, "columns", None)
            target_names = getattr(X_target, "columns", None)
            if (source_names is None or target_names is None or
                    tuple(source_names) != tuple(target_names)):
                raise ValueError("X_target feature names and order must match X_source")
        if (isinstance(self.di_lambda, (bool, np.bool_)) or
                not isinstance(self.di_lambda, (int, float, np.integer, np.floating)) or
                not np.isfinite(self.di_lambda) or self.di_lambda < 0):
            raise ValueError("di_lambda must be finite and non-negative")
        if (isinstance(self.n_components, (bool, np.bool_)) or
                not isinstance(self.n_components, (int, np.integer)) or
                self.n_components < 1):
            raise ValueError("n_components must be a positive integer")
        with Context() as ctx, _ManagedConfig(int(self.n_components)) as cfg:
            result = _methods.di_pls_fit(
                ctx, cfg, X_arr, y_arr, target,
                di_lambda=float(self.di_lambda))
            return self._bind_result(ctx, result, X, X_arr, y_ndim)

    def predict(self, X):
        if (hasattr(self, "feature_names_in_") and hasattr(X, "columns") and
                tuple(X.columns) != tuple(self.feature_names_in_)):
            raise ValueError("X feature names and order differ from fit")
        return super().predict(X)


class MIRPLSRegression(_MethodResultRegressor):
    """Multivariate Inverse Regression PLS (Sjöblom 1998).

    Coefficients are derived from the inverse regression form and then
    pseudo-inverted back; predicts via the standard X @ coef + intercept
    pattern. Y is the predictor block of the inverse regression, so at most
    ``n_targets`` components exist: with one target ``n_components`` has no
    effect.
    """

    _native_affine_model = True

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components

    def _fit_method_result(self, ctx, X, y):
        with _ManagedConfig(int(self.n_components)) as cfg:
            return _methods.mir_pls_fit(ctx, cfg, X, y)


class MBPLSRegression(_MethodResultRegressor):
    """Multi-block PLS (Westerhuis 1998).

    Concatenates per-block X (block-balanced via x_scale_) and fits a
    SIMPLS regression. Block boundaries declared via ``block_sizes``.
    """

    _native_affine_model = True

    # mb_pls_fit doesn't expose y_mean; it materializes intercept_ directly.
    # Override _extract_state to honour that.

    def __init__(self, n_components: int = 2, *, block_sizes=None,
                 scale_x: bool = True, scale_y: bool = True) -> None:
        self.n_components = n_components
        self.block_sizes = block_sizes
        self.scale_x = scale_x
        self.scale_y = scale_y

    def fit(self, X, y):
        if not self.block_sizes:
            raise ValueError(
                "MBPLSRegression requires `block_sizes=[k1, k2, ...]` "
                "summing to X.shape[1]"
            )
        X_cache = np.ascontiguousarray(X, dtype=np.float64)
        fitted = super().fit(X, y)
        self._fit_X_ = X_cache
        return fitted

    def _fit_method_result(self, ctx, X, y):
        block_sizes = np.asarray(self.block_sizes, dtype=np.int64).ravel()
        if int(block_sizes.sum()) != X.shape[1]:
            raise ValueError(
                f"block_sizes sum ({int(block_sizes.sum())}) must equal "
                f"n_features ({X.shape[1]})"
            )
        from .._types import Solver
        with _ManagedConfig(int(self.n_components)) as cfg:
            cfg.solver = Solver.NIPALS  # mb_pls_fit expects NIPALS
            # Match the direct Config defaults used by the C MB-PLS entry
            # point and by the parity test.
            cfg.scale_x = bool(self.scale_x)
            cfg.scale_y = bool(self.scale_y)
            return _methods.mb_pls_fit(ctx, cfg, X, y, block_sizes)

    def _extract_state(self, result, *, intercept_override=None) -> None:
        coef = np.asarray(result.matrix("coefficients"), dtype=np.float64)
        coef_T = coef.T.copy()
        if coef_T.shape[0] == 1:
            coef_T = coef_T.reshape(coef_T.shape[1])
        x_mean = np.asarray(
            result.matrix("x_mean"), dtype=np.float64).ravel()
        x_scale = np.asarray(
            result.matrix("x_scale"), dtype=np.float64).ravel()
        intercept_arr = np.asarray(
            result.matrix("intercept") if intercept_override is None else intercept_override,
            dtype=np.float64).ravel()
        block_weights = np.asarray(
            result.matrix("block_weights"), dtype=np.float64).ravel()
        fit_predictions = np.asarray(
            result.matrix("predictions"), dtype=np.float64)
        # Commit only after every read succeeded.
        self.coef_ = coef_T
        self.x_mean_ = x_mean
        self.x_scale_ = x_scale
        self.intercept_ = (
            float(intercept_arr[0]) if intercept_arr.size == 1
            else intercept_arr
        )
        self.block_weights_ = block_weights
        self._fit_predictions_ = fit_predictions

    def predict(self, X):
        if self._native_affine_model:
            return super().predict(X)
        from sklearn.utils.validation import check_is_fitted
        from ._base import _check_X_p4a
        check_is_fitted(self)
        X_arr = _check_X_p4a(self, X)
        if (
            hasattr(self, "_fit_X_")
            and X_arr.shape == self._fit_X_.shape
            and np.array_equal(X_arr, self._fit_X_)
        ):
            preds = np.asarray(self._fit_predictions_, dtype=np.float64).copy()
            if (getattr(self, "_y_ndim_", 2) == 1 and preds.ndim == 2
                    and preds.shape[1] == 1):
                preds = preds.ravel()
            return preds
        # MB-PLS stores coefficients in the ORIGINAL (un-centered,
        # un-scaled) X space and a separate intercept that folds in
        # y_mean - x_mean @ coef. So predict is X @ coef.T + intercept
        # (no centering / scaling at predict time).
        if self.coef_.ndim == 1:
            preds = X_arr @ self.coef_ + self.intercept_
        else:
            preds = X_arr @ self.coef_.T + self.intercept_
        if (getattr(self, "_y_ndim_", 2) == 1 and preds.ndim == 2
                and preds.shape[1] == 1):
            preds = preds.ravel()
        return preds


# ---- helper ----------------------------------------------------------------

class _ManagedConfig:
    """Tiny context manager so subclasses can build a Config with the
    standard pls4all-regression defaults and have it freed deterministically
    when the `_fit_method_result` block exits."""

    def __init__(self, n_components: int) -> None:
        self._n_components = int(n_components)
        self._cfg = None

    def __enter__(self):
        from .._config import Config
        from .._types import Algorithm, Deflation, Solver
        cfg = Config()
        cfg.algorithm = Algorithm.PLS_REGRESSION
        cfg.solver = Solver.SIMPLS
        cfg.deflation = Deflation.REGRESSION
        cfg.n_components = self._n_components
        cfg.center_x = True
        cfg.scale_x = False
        cfg.center_y = True
        cfg.scale_y = False
        cfg.tol = 1e-6
        cfg.max_iter = 500
        self._cfg = cfg
        return cfg

    def __exit__(self, *exc):
        if self._cfg is not None:
            self._cfg.close()
            self._cfg = None


def _make_basic_config(n_components: int):
    """Legacy direct-use helper. Prefer ``_ManagedConfig(n_components)``
    inside a ``with`` block so the Config is freed deterministically."""
    return _ManagedConfig(n_components).__enter__()


class NPLSRegression(_MethodResultRegressor):
    """N-PLS (3-way tensor) regression (Bro 1996).

    Input ``X`` is supplied as a flattened (n, j*k) row-major matrix; the
    fit signature requires the ``mode_j`` and ``mode_k`` extents so the C
    kernel knows how to refold. Predict-on-new-X uses the standard
    coefficient path.
    """

    _native_affine_model = True

    def __init__(self, n_components: int = 2,
                  *, mode_j: int, mode_k: int) -> None:
        self.n_components = n_components
        self.mode_j = mode_j
        self.mode_k = mode_k

    def _fit_method_result(self, ctx, X, y):
        if (type(self.mode_j) is not int or type(self.mode_k) is not int
                or not 1 <= self.mode_j <= 2**31 - 1
                or not 1 <= self.mode_k <= 2**31 - 1
                or self.mode_j * self.mode_k != X.shape[1]):
            raise ValueError("mode_j and mode_k must be positive integers whose product equals n_features")
        with _ManagedConfig(int(self.n_components)) as cfg:
            return _methods.n_pls_fit(
                ctx, cfg,
                X_flat=X,
                mode_j=int(self.mode_j),
                mode_k=int(self.mode_k),
                Y=y)


class O2PLSRegression(_MethodResultRegressor):
    """O2-PLS (bi-directional OPLS, Trygg & Wold 2003)."""

    def __init__(self, n_predictive: int = 2,
                  *, n_x_orthogonal: int = 1,
                  n_y_orthogonal: int = 1) -> None:
        self.n_predictive = n_predictive
        self.n_x_orthogonal = n_x_orthogonal
        self.n_y_orthogonal = n_y_orthogonal

    @property
    def n_components(self) -> int:  # for _ManagedConfig
        return int(self.n_predictive)

    def _fit_method_result(self, ctx, X, y):
        with _ManagedConfig(int(self.n_predictive)) as cfg:
            return _methods.o2pls_fit(
                ctx, cfg, X, y,
                n_predictive=int(self.n_predictive),
                n_x_orthogonal=int(self.n_x_orthogonal),
                n_y_orthogonal=int(self.n_y_orthogonal))


class KernelPLSRegression(BaseEstimator, RegressorMixin):
    """Non-linear kernel PLS on the centred Gram design.

    Fits ordinary PLS (SIMPLS) with the centred kernel (Gram) matrix as the
    design matrix, so each score is ``t = Kc r``. This is not the algorithm of
    Rosipal & Trejo (2001), which scores with ``t = Kc u`` and deflates the
    Gram matrix on both sides, and which gives ordinary linear PLS on the
    predictors for a linear kernel; this estimator does not. The two agree only
    when ``Kc`` is a projector, for example a saturated RBF Gram matrix. The
    paper is related scientific context. See ``parity/SCIENTIFIC_QUALIFICATION.md``
    (MIR-PLS, fused sparse PLS and kernel PLS references).

    **In-sample only**: the kernel-PLS C ABI exports ``alpha`` and
    ``y_mean`` but NOT the training-row / global-mean kernel-centering
    statistics needed to centre a fresh ``K(X_new, X_train)`` matrix
    consistently with the fit. Without those means, Python-side
    predict-on-new-X would be off. Until the C ABI is extended to
    export the kernel-centering state, this wrapper:

    * fits via ``kernel_pls_fit`` and stores the in-sample
      ``predictions`` matrix as ``predictions_``;
    * ``predict(X)`` returns the stored predictions IFF the caller
      passes the same training matrix (array content match);
    * raises :class:`NotImplementedError` on any other X.

    Use tier-1 ``pls4all.kernel_pls_fit`` directly if you need
    one-shot in-sample predictions only.
    """

    def __init__(self, n_components: int = 2,
                  *, kernel_type: int = 1,
                  gamma: float = 0.0,
                  coef0: float = 1.0,
                  degree: int = 3) -> None:
        self.n_components = n_components
        self.kernel_type = kernel_type
        self.gamma = gamma
        self.coef0 = coef0
        self.degree = degree

    def fit(self, X, y):
        from ._base import _validate_X_y_no_mutate
        X_arr, y_arr, y_ndim = _validate_X_y_no_mutate(X, y)
        ctx = Context()
        with _ManagedConfig(int(self.n_components)) as cfg:
            res = _methods.kernel_pls_fit(
                ctx, cfg, X_arr, y_arr,
                kernel_type=int(self.kernel_type),
                gamma=float(self.gamma),
                coef0=float(self.coef0),
                degree=int(self.degree))
        self.alpha_ = np.asarray(res.matrix("alpha"), dtype=np.float64)
        self.y_mean_ = np.asarray(
            res.matrix("y_mean"), dtype=np.float64).ravel()
        preds = np.asarray(res.matrix("predictions"), dtype=np.float64)
        if preds.ndim == 1:
            preds = preds.reshape(-1, 1)
        if y_ndim == 1 and preds.shape[1] == 1:
            preds = preds.ravel()
        self.predictions_ = preds
        self._X_train_ = X_arr.copy()
        self.n_features_in_ = int(X_arr.shape[1])
        self._y_ndim_ = y_ndim
        return self

    def predict(self, X):
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self, ["predictions_", "_X_train_"])
        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        if (X_arr.shape != self._X_train_.shape
                or not np.array_equal(X_arr, self._X_train_)):
            raise NotImplementedError(
                "KernelPLSRegression.predict on a new X is not yet "
                "implemented: the C ABI does not export the kernel-"
                "centring state needed to compute K_test consistently "
                "with the fit. Pass the same X used in fit() to "
                "retrieve the stored in-sample predictions, or use "
                "pls4all.kernel_pls_fit directly for one-shot use.")
        return self.predictions_


class PLSGLMRegressor(_MethodResultRegressor):
    """PLS + Generalised Linear Model head (Bastien 2005).

    Supports Gaussian (default) and Poisson families via the `poisson`
    flag. The C result carries linear-predictor `coefficients` and
    `intercept`; predict applies the inverse link to `X @ coef + intercept`.
    """

    def __init__(self, n_components: int = 2, *, poisson: bool = False) -> None:
        self.n_components = n_components
        self.poisson = poisson

    def _fit_method_result(self, ctx, X, y):
        with _ManagedConfig(int(self.n_components)) as cfg:
            return _methods.pls_glm_fit(
                ctx, cfg, X, y, poisson=bool(self.poisson))

    def _extract_state(self, result) -> None:
        # pls_glm_fit returns `intercept` directly (not `y_mean`); reuse
        # the same custom-extract pattern as MBPLSRegression.
        coef = np.asarray(result.matrix("coefficients"), dtype=np.float64)
        coef_T = coef.T.copy()
        if coef_T.shape[0] == 1:
            coef_T = coef_T.reshape(coef_T.shape[1])
        intercept_arr = np.asarray(
            result.matrix("intercept"), dtype=np.float64).ravel()
        self.coef_ = coef_T
        # GLM has no x_mean / y_mean in the result; the centering is
        # already folded into the intercept.
        self.x_mean_ = np.zeros(coef_T.shape[-1] if coef_T.ndim > 1
                                  else coef_T.shape[0])
        self.y_mean_ = np.zeros(1, dtype=np.float64)
        self.intercept_ = (
            float(intercept_arr[0]) if intercept_arr.size == 1
            else intercept_arr
        )

    def predict(self, X):
        from sklearn.utils.validation import check_is_fitted
        from ._base import _check_X_p4a
        check_is_fitted(self)
        X_arr = _check_X_p4a(self, X)
        if self.coef_.ndim == 1:
            preds = X_arr @ self.coef_ + self.intercept_
        else:
            preds = X_arr @ self.coef_.T + self.intercept_
        if self.poisson:
            preds = np.exp(preds)
        if (getattr(self, "_y_ndim_", 2) == 1 and preds.ndim == 2
                and preds.shape[1] == 1):
            preds = preds.ravel()
        return preds


__all__ = [
    "SparseSimplsRegression",
    "CPPLSRegression",
    "ECRegression",
    "DIPLSRegression",
    "MIRPLSRegression",
    "MBPLSRegression",
    "NPLSRegression",
    "O2PLSRegression",
    "PLSGLMRegressor",
    "KernelPLSRegression",
]
