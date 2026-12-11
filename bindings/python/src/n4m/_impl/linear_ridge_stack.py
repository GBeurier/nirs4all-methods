# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Ridge stacking orchestration over the native sweep and affine compression ABI."""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass

import numpy as np

from .._errors import check
from .._ffi import lib
from .._matrix import as_f64_2d, numpy_to_view
from .._types import MatrixView
from .._validation import _selector_fold_ids
from .compat import BaseEstimator, RegressorMixin
from .native import _flatten_aom_chains, aom_chain_sweep_run


@dataclass
class AffinePredictor:
    """Deployment-only coefficients and intercept; no base models or fit data."""

    coef_: np.ndarray
    intercept_: np.ndarray

    def predict(self, X):
        X = as_f64_2d(X)
        if X.shape[1] != self.coef_.shape[0]:
            raise ValueError("X feature count differs from coefficients")
        result = X @ self.coef_ + self.intercept_
        return result[:, 0] if result.shape[1] == 1 else result

    @property
    def numeric_bytes(self):
        return self.coef_.nbytes + self.intercept_.nbytes


def compress_linear_stack(
    base_coefficients, base_intercepts, meta_weights, meta_intercept
):
    """Compress a fully affine stack, including arbitrary base/meta intercepts.

    Base columns and meta-weight rows must be in the same order. Coefficients
    must already include all fixed linear/affine preprocessing. Never pass a
    SNV/MSC predictor as an affine function of raw spectra.
    """
    base = as_f64_2d(base_coefficients)
    bias = np.ascontiguousarray(base_intercepts, dtype=np.float64).reshape(1, -1)
    weights = np.asarray(meta_weights, dtype=np.float64)
    if weights.ndim == 1:
        weights = weights[:, None]
    weights = as_f64_2d(weights)
    meta = np.ascontiguousarray(meta_intercept, dtype=np.float64).reshape(1, -1)
    coef = np.empty((base.shape[0], weights.shape[1]))
    intercept = np.empty((1, weights.shape[1]))
    arrays = [base, bias, weights, meta, coef, intercept]
    views = [numpy_to_view(a) for a in arrays]
    fn = lib.n4m_ensemble_linear_stack_compress
    fn.restype = ct.c_int
    fn.argtypes = [ct.POINTER(MatrixView)] * 6
    check(fn(*(ct.byref(v) for v in views)), "linear_stack_compress")
    return AffinePredictor(coef, intercept[0])


def _view_ridge_steps(operator, alpha):
    """Owner role recipe of one strict-linear view refitted at a selected strength."""
    _, kinds, offsets, params = _flatten_aom_chains([operator])
    return [
        (
            "aom_pop.aom_chain_fixed_fit",
            {
                "head": "ridge",
                "op_kinds": kinds.tolist(),
                "param_offsets": offsets.tolist(),
                "chain_params": params.tolist(),
                "center_x": True,
                "center_y": True,
                "scale_x": False,
                "scale_y": False,
                "param": float(alpha),
            },
        )
    ]


def _meta_ridge_steps(alpha):
    return [("models.regularized.ridge", {"alpha": float(alpha), "scale_x": False})]


def _fit_role(steps, X, y):
    from ..roles import RolePipeline

    return RolePipeline.from_steps(steps).fit(X, y)


class LinearRidgeStackRegressor(RegressorMixin, BaseEstimator):
    """One native Ridge per strict-linear view, OOF Ridge meta-head, affine export.

    Each OOF base prediction comes from an independent inner-CV selection on
    its outer training rows. Meta alpha is selected on the OOF design; its CV
    score is a tuning criterion, not an independent performance estimate.
    Evaluate accuracy on an untouched external test set. Compression changes
    deployment only: all base/OOF/meta training is still performed.

    The native calibration sweep selects each strength. Default grids, the
    selected-strength refits and every prediction use the same Methods roles
    as the portable DAG-ML composition: ``aom_pop.linear_ridge_grid``,
    ``aom_pop.aom_chain_fixed_fit`` per view and ``models.regularized.ridge``
    for the meta-head. :meth:`predict` applies the retained base and meta
    roles; :meth:`export_affine` is the compressed deployment.
    """

    def __init__(
        self,
        *,
        operators=None,
        alphas=None,
        meta_alphas=None,
        cv=3,
        fold_ids=None,
        inner_cv=3,
    ):
        self.operators = operators
        self.alphas = alphas
        self.meta_alphas = meta_alphas
        self.cv = cv
        self.fold_ids = fold_ids
        self.inner_cv = inner_cv

    def fit(self, X, y):
        X = as_f64_2d(X)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if len(y) != len(X):
            raise ValueError("X and y have incompatible lengths")
        from ..model_selection.aom_calibration import BANK
        from ..roles import LinearRidgeGrid

        operators = (
            [descriptor for _, descriptor in BANK]
            if self.operators is None
            else list(self.operators)
        )
        if not operators:
            raise ValueError("operators must be nonempty")

        def grid(value):
            return LinearRidgeGrid().run(np.ascontiguousarray(value))["alphas"].ravel()

        alphas = grid(X) if self.alphas is None else self.alphas
        folds = _selector_fold_ids(len(X), self.cv, self.fold_ids)
        oof = np.empty((len(X), len(operators)))
        base_models = []
        selected = []
        inner_choices = []

        def select(x, y, op, grid, cv, fold_ids=None):
            # Near-square/wide folds benefit from factoring min(n_train, p).
            # Tall data retain the existing sufficient-statistics sweep.
            # This choice uses dimensions only, never validation/test outcomes.
            if x.shape[1] > len(x) // 2:
                from ..model_selection.aom_calibration import _fit_single_view_ridge

                fitted = _fit_single_view_ridge(x, y, op, grid, cv, fold_ids)
            else:
                fitted = aom_chain_sweep_run(
                    x,
                    y,
                    [[op]],
                    heads=("ridge",),
                    ridge_lambdas=grid,
                    cv=cv,
                    fold_ids=fold_ids,
                    center_x=True,
                    scale_x=False,
                    center_y=True,
                    scale_y=False,
                )
            return float(fitted["selected_param"])

        # Grid construction is configuration preparation, shared across views.
        fold_grids = [
            grid(X[folds != f]) if self.alphas is None else self.alphas
            for f in range(self.cv)
        ]
        for j, operator in enumerate(operators):
            choices = []
            for fold in range(self.cv):
                train, valid = folds != fold, folds == fold
                if not np.any(valid) or train.sum() < self.inner_cv:
                    raise ValueError(
                        "each fold needs validation rows and enough rows for inner CV"
                    )
                alpha = select(
                    X[train], y[train], operator, fold_grids[fold], self.inner_cv
                )
                model = _fit_role(
                    _view_ridge_steps(operator, alpha), X[train], y[train]
                )
                try:
                    oof[valid, j] = model.predict(X[valid])
                finally:
                    model.close()
                choices.append(alpha)
            alpha = select(X, y, operator, alphas, self.cv, folds)
            base_models.append(_fit_role(_view_ridge_steps(operator, alpha), X, y))
            selected.append(alpha)
            inner_choices.append(choices)
        meta_alphas = grid(oof) if self.meta_alphas is None else self.meta_alphas
        meta_alpha = select(oof, y, "identity", meta_alphas, self.cv, folds)
        meta = _fit_role(_meta_ridge_steps(meta_alpha), oof, y)
        affine = [model.input_affine_coefficients() for model in base_models]
        weights, meta_intercept = meta.input_affine_coefficients()
        self.base_models_ = base_models
        self.meta_model_ = meta
        self.base_coefficients_ = np.column_stack([c[:, 0] for c, _ in affine])
        self.base_intercepts_ = np.array([b[0] for _, b in affine])
        self.meta_weights_ = weights[:, 0].copy()
        self.meta_intercept_ = float(meta_intercept[0])
        self.compressed_ = compress_linear_stack(
            self.base_coefficients_,
            self.base_intercepts_,
            self.meta_weights_,
            [self.meta_intercept_],
        )
        self.coef_ = self.compressed_.coef_[:, 0].copy()
        self.intercept_ = float(self.compressed_.intercept_[0])
        self.n_features_in_ = X.shape[1]
        self.selected_base_alphas_ = selected
        self.selected_meta_alpha_ = meta_alpha
        self.inner_base_alphas_ = inner_choices
        self.oof_predictions_ = oof
        return self

    def predict(self, X):
        """Predict with the retained base roles feeding the meta-head role."""
        if not hasattr(self, "compressed_"):
            raise RuntimeError("predict called before fit")
        X = as_f64_2d(X)
        views = np.column_stack([model.predict(X) for model in self.base_models_])
        return self.meta_model_.predict(views)

    def predict_uncompressed(self, X):
        """Audit the retained base models plus meta-model without compression."""
        return self.predict(X)

    def export_affine(self):
        """Independent deployment object holding only one coefficient vector and bias."""
        if not hasattr(self, "compressed_"):
            raise RuntimeError("export called before fit")
        return AffinePredictor(
            self.compressed_.coef_.copy(), self.compressed_.intercept_.copy()
        )
