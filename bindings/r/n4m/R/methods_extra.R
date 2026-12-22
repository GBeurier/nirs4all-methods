# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# Tier-1 R wrappers for the remaining MethodResult fits, selectors and
# diagnostics exposed by the unified dispatcher (r_dispatch.c). The
# 6 fits in methods.R remain as convenience aliases — these add the
# rest.

# ---- MethodResult fits ----------------------------------------------

#' Elastic Component Regression (Liu 2009/2010).
#' @param n_components Integer. Number of latent components.
#' @param alpha Numeric in [0, 1]. Elastic-net / penalty mixing parameter.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
ecr_fit <- function(X, Y, n_components, alpha = NULL) {
    n4m_method("ecr", X, Y, n_components, params = list(alpha = alpha))
}

#' Domain-Invariant PLS (Nikzad-Langerodi 2018).
#' @param X_source Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param Y_source Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param n_components Integer. Number of latent components.
#' @param X_target Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param di_lambda Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @export
di_pls_fit <- function(X_source, Y_source, n_components, X_target, di_lambda = NULL) {
    n4m_method("di_pls", X_source, Y_source, n_components,
                   params = list(X_target = as.matrix(X_target),
                                  di_lambda = di_lambda))
}

#' Robust PLS via Huber IRLS.
#' @param n_components Integer. Number of latent components.
#' @param huber_k Numeric >= 0. Huber loss tuning constant.
#'   `NULL` uses the native default.
#' @param max_irls_iter Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
robust_pls_fit <- function(X, Y, n_components,
                            huber_k = NULL, max_irls_iter = NULL) {
    n4m_method("robust_pls", X, Y, n_components,
                   params = list(huber_k = huber_k,
                                  max_irls_iter = as.integer(max_irls_iter)))
}

#' L2-augmented PLS regression.
#' @param n_components Integer. Number of latent components.
#' @param ridge_lambda Numeric >= 0. Ridge regularisation strength.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
ridge_pls_fit <- function(X, Y, n_components, ridge_lambda = NULL) {
    n4m_method("ridge_pls", X, Y, n_components,
                   params = list(ridge_lambda = ridge_lambda))
}

#' Direct (closed-form) multi-output Ridge regression.
#'
#' Solves \code{beta = (Xc'Xc + lambda I)^-1 Xc'Yc} on column-centered X/Y
#' (distinct from the ridge-augmented SIMPLS of \code{\link{ridge_pls_fit}}).
#' \code{ridge_lambda} is the sklearn \code{alpha} (the L2 penalty).
#' @param n_components Integer. Unused by the closed-form solver; accepted for a
#'   uniform method signature.
#' @param ridge_lambda Numeric >= 0. L2 penalty (sklearn \code{alpha}).
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
ridge_fit <- function(X, Y, n_components = 1L, ridge_lambda = NULL) {
    n4m_method("ridge", X, Y, n_components,
                   params = list(ridge_lambda = ridge_lambda))
}

#' Stone-Brooks continuum regression (alpha in [0, 1)).
#' @param n_components Integer. Number of latent components.
#' @param alpha Continuum parameter in [0, 1), with 0 for OLS and 0.5 for PLS.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
continuum_regression_fit <- function(X, Y, n_components, alpha = NULL) {
    n4m_method("continuum_regression", X, Y, n_components,
                   params = list(alpha = alpha))
}

#' Moving-window recursive PLS.
#' @param n_components Integer. Number of latent components.
#' @param window_size Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
recursive_pls_fit <- function(X, Y, n_components, window_size) {
    n4m_method("recursive_pls", X, Y, n_components,
                   params = list(window_size = as.integer(window_size)))
}

#' N-PLS (3-way tensor) regression. `X_flat` is the flattened (n, mode_j*mode_k) matrix.
#' @param X_flat Numeric matrix. The flattened 3-way design tensor
#'   (rows = samples, cols = mode_j * mode_k).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @param n_components Integer. Number of latent components.
#' @param mode_j Integer. Size of the first non-sample tensor mode.
#' @param mode_k Integer. Size of the second non-sample tensor mode.
#' @export
n_pls_fit <- function(X_flat, Y, n_components, mode_j, mode_k) {
    n4m_method("n_pls", X_flat, Y, n_components,
                   params = list(mode_j = as.integer(mode_j),
                                  mode_k = as.integer(mode_k)))
}

#' Non-linear kernel PLS on the centred Gram design.
#'
#' Fits ordinary PLS (SIMPLS) with the centred kernel (Gram) matrix as the
#' design matrix: the score is \code{t = Kc r} and the response is regressed on
#' \code{Kc}.
#'
#' This is not the algorithm of Rosipal and Trejo (2001), which is related
#' scientific context. That algorithm scores with \code{t = Kc u} and deflates
#' the Gram matrix on both sides, so it gives ordinary linear PLS on the
#' predictors for a linear kernel; this function does not. The two estimators
#' can agree when \code{Kc} is a projector, for example a saturated RBF Gram
#' matrix. See \code{parity/SCIENTIFIC_QUALIFICATION.md} in the source
#' repository (MIR-PLS, fused sparse PLS and kernel PLS references).
#' @param n_components Integer. Number of latent components.
#' @param kernel_type Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param gamma Numeric. CPPLS / kernel band parameter.
#'   `NULL` uses the native default.
#' @param coef0 Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param degree Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
kernel_pls_fit <- function(X, Y, n_components,
                            kernel_type = NULL, gamma = NULL,
                            coef0 = NULL, degree = NULL) {
    n4m_method("kernel_pls", X, Y, n_components,
                   params = list(kernel_type = as.integer(kernel_type),
                                  gamma = gamma, coef0 = coef0,
                                  degree = as.integer(degree)))
}

#' O2-PLS (bi-directional OPLS).
#' @param n_predictive Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param n_x_orthogonal Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param n_y_orthogonal Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
o2pls_fit <- function(X, Y, n_predictive = NULL,
                       n_x_orthogonal = NULL, n_y_orthogonal = NULL) {
    n4m_method("o2pls", X, Y, 1L,
                   params = list(n_predictive = as.integer(n_predictive),
                                  n_x_orthogonal = as.integer(n_x_orthogonal),
                                  n_y_orthogonal = as.integer(n_y_orthogonal)))
}

#' Sparse PLS-DA classifier (`y_labels` is an integer vector of class IDs).
#' @param y_labels Integer vector. Class labels.
#' @param n_components Integer. Number of latent components.
#' @param sparsity_lambda Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @export
sparse_pls_da_fit <- function(X, y_labels, n_components, sparsity_lambda = NULL) {
    n4m_method("sparse_pls_da", X, rep(0, nrow(X)), n_components,
                   params = list(y_labels = as.integer(y_labels),
                                  sparsity_lambda = sparsity_lambda))
}

#' Group PLS (gPLS).
#' @param n_components Integer. Number of latent components.
#' @param group_assignment One nonnegative group ID per feature.
#' @param keep_groups Groups retained per component. Use one integer for all
#'   components or a vector of counts. Zero retains all groups.
#'   `NULL` uses the native default.
#' @param mode Deflation mode, either "regression" or "canonical".
#'   `NULL` uses the native default.
#' @param scale Whether to standardize predictors and responses.
#'   `NULL` uses the native default.
#' @param max_iter Maximum weight iterations per component.
#'   `NULL` uses the native default.
#' @param tol Weight convergence tolerance.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
group_sparse_pls_fit <- function(X, Y, n_components, group_assignment,
                                 keep_groups = NULL, mode = NULL,
                                 scale = NULL, max_iter = NULL, tol = NULL) {
    n4m_method("group_sparse_pls", X, Y, n_components,
               params = list(group_assignment = group_assignment,
                             keep_groups = keep_groups, mode = mode, scale = scale,
                             max_iter = max_iter, tol = tol))
}

#' Fused-sparse PLS (L1 + adjacent-coef smoothing).
#' @param n_components Integer. Number of latent components.
#' @param l1_lambda Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param fusion_lambda Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
fused_sparse_pls_fit <- function(X, Y, n_components,
                                  l1_lambda = NULL, fusion_lambda = NULL) {
    n4m_method("fused_sparse_pls", X, Y, n_components,
                   params = list(l1_lambda = l1_lambda,
                                  fusion_lambda = fusion_lambda))
}

#' Sequential & Orthogonalised multi-block PLS (Næs et al. 2011).
#' `block_sizes` integer vector summing to ncol(X);
#' `n_components_per_block` integer vector of same length.
#' @param block_sizes Integer vector. Per-block feature counts for multi-block PLS.
#' @param n_components_per_block Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
so_pls_fit <- function(X, Y, block_sizes, n_components_per_block) {
    n_total <- sum(n_components_per_block)
    n4m_method("so_pls", X, Y, as.integer(n_total),
                   params = list(block_sizes = as.integer(block_sizes),
                                  n_components_per_block =
                                      as.integer(n_components_per_block)))
}

#' OnPLS — Orthogonal multi-block PLS (joint + unique loadings).
#' @param n_joint Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param n_unique_per_block Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param block_sizes Integer vector. Per-block feature counts for multi-block PLS.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
on_pls_fit <- function(X, Y, n_joint, n_unique_per_block, block_sizes) {
    n4m_method("on_pls", X, Y, as.integer(n_joint),
                   params = list(block_sizes = as.integer(block_sizes),
                                  n_joint = as.integer(n_joint),
                                  n_unique_per_block =
                                      as.integer(n_unique_per_block)))
}

#' ROSA — Response-Oriented Sequential Alternation.
#' @param n_components Integer. Number of latent components.
#' @param block_sizes Integer vector. Per-block feature counts for multi-block PLS.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
rosa_fit <- function(X, Y, n_components, block_sizes) {
    n4m_method("rosa", X, Y, n_components,
                   params = list(block_sizes = as.integer(block_sizes)))
}

#' Bagging PLS (bootstrap aggregation of PLS regressors).
#' @param n_components Integer. Number of latent components.
#' @param n_estimators Integer >= 1. Number of bootstrap / boosting / random-subspace estimators.
#'   `NULL` uses the native default.
#' @param seed Integer. Random seed for reproducibility.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
bagging_pls_fit <- function(X, Y, n_components,
                             n_estimators = NULL, seed = 0L) {
    n4m_method("bagging_pls", X, Y, n_components,
                   params = list(n_estimators = as.integer(n_estimators),
                                  seed = as.integer(seed)))
}

#' Boosting PLS (stage-wise refit with learning_rate).
#' @param n_components Integer. Number of latent components.
#' @param n_estimators Integer >= 1. Number of bootstrap / boosting / random-subspace estimators.
#'   `NULL` uses the native default.
#' @param learning_rate Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
boosting_pls_fit <- function(X, Y, n_components,
                              n_estimators = NULL, learning_rate = NULL) {
    n4m_method("boosting_pls", X, Y, n_components,
                   params = list(n_estimators = as.integer(n_estimators),
                                  learning_rate = learning_rate))
}

#' Random-subspace PLS (Ho 1998).
#' @param n_components Integer. Number of latent components.
#' @param n_estimators Integer >= 1. Number of bootstrap / boosting / random-subspace estimators.
#'   `NULL` uses the native default.
#' @param features_per_subspace Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param seed Integer. Random seed for reproducibility.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
random_subspace_pls_fit <- function(X, Y, n_components,
                                     n_estimators = NULL,
                                     features_per_subspace = NULL,
                                     seed = 0L) {
    n4m_method("random_subspace_pls", X, Y, n_components,
                   params = list(n_estimators = as.integer(n_estimators),
                                  features_per_subspace =
                                      as.integer(features_per_subspace),
                                  seed = as.integer(seed)))
}

#' Gaussian Process Regression on PLS scores (single-target Y).
#' @param n_components Integer. Number of latent components.
#' @param length_scale Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param noise_level Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @param seed Integer. Random seed for reproducibility.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
gpr_pls_fit <- function(X, Y, n_components,
                         length_scale = NULL, noise_level = NULL, seed = 0L) {
    n4m_method("gpr_pls", X, Y, n_components,
                   params = list(length_scale = length_scale,
                                  noise_level = noise_level,
                                  seed = as.integer(seed)))
}

#' PLS-QDA (Quadratic Discriminant Analysis on PLS scores).
#' @param y_labels Integer vector. Class labels.
#' @param n_components Integer. Number of latent components.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @export
pls_qda_fit <- function(X, y_labels, n_components) {
    n4m_method("pls_qda", X, rep(0, nrow(X)), n_components,
                   params = list(y_labels = as.integer(y_labels)))
}

#' PLS-Cox proportional hazards.
#' @param n_components Integer. Number of latent components.
#' @param survival_times Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param event_indicators Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @export
pls_cox_fit <- function(X, n_components, survival_times, event_indicators) {
    n4m_method("pls_cox", X, rep(0, nrow(X)), n_components,
                   params = list(survival_times = as.numeric(survival_times),
                                  event_indicators =
                                      as.integer(event_indicators)))
}

#' Piecewise Direct Standardization (calibration transfer).
#' @param X_source Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X_target Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param window_half_width Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#'   `NULL` uses the native default.
#' @export
pds_fit <- function(X_source, X_target, window_half_width = NULL) {
    n4m_method("pds", X_source, rep(0, nrow(X_source)), 1L,
                   params = list(X_target = as.matrix(X_target),
                                  window_half_width =
                                      as.integer(window_half_width)))
}

#' Direct Standardization (calibration transfer).
#' @param X_source Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X_target Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @export
ds_fit <- function(X_source, X_target) {
    n4m_method("ds", X_source, rep(0, nrow(X_source)), 1L,
                   params = list(X_target = as.matrix(X_target)))
}

#' Missing-aware NIPALS PLS (Nelson 1996).
#' @param n_components Integer. Number of latent components.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
missing_aware_nipals_fit <- function(X, Y, n_components) {
    n4m_method("missing_aware_nipals", X, Y, n_components)
}

#' Locally-weighted PLS (Næs & Centner 1998).
#' @param n_components Integer. Number of latent components.
#' @param n_neighbors Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
lw_pls_fit <- function(X, Y, n_components, n_neighbors) {
    n4m_method("lw_pls", X, Y, n_components,
                   params = list(n_neighbors = as.integer(n_neighbors)))
}

#' PLS-LDA — Linear Discriminant Analysis on PLS scores.
#' @param y_labels Integer vector. Class labels.
#' @param n_components Integer. Number of latent components.
#' @param n_classes Integer >= 2. Number of class labels.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @export
pls_lda_fit <- function(X, y_labels, n_components, n_classes = NULL) {
    if (is.null(n_classes)) n_classes <- max(as.integer(y_labels)) + 1L
    n4m_method("pls_lda", X, rep(0, nrow(X)), n_components,
                   params = list(y_labels = as.integer(y_labels),
                                  n_classes = as.integer(n_classes)))
}

#' Multinomial logistic regression on PLS scores.
#' @param y_labels Integer vector. Class labels.
#' @param n_components Integer. Number of latent components.
#' @param n_classes Integer >= 2. Number of class labels.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @export
pls_logistic_fit <- function(X, y_labels, n_components, n_classes = NULL) {
    if (is.null(n_classes)) n_classes <- max(as.integer(y_labels)) + 1L
    n4m_method("pls_logistic", X, rep(0, nrow(X)), n_components,
                   params = list(y_labels = as.integer(y_labels),
                                  n_classes = as.integer(n_classes)))
}

#' Adaptive Operator-Mixture preprocessing fit/transform.
#'
#' Fits the AOM preprocessing pipeline (operator bank + gating) over
#' `X` and returns a `n4m_method_fit` object carrying the selected
#' operators, the per-component gating weights, and the transformed
#' spectra ready to feed into a downstream regression solver.
#'
#' @param X numeric matrix of spectra (rows = samples, cols = wavelengths).
#' @param Y optional numeric vector of supervisory targets. When `NULL`,
#'   the unsupervised gating path is used (a zero target vector is
#'   substituted internally).
#' @param n_operators number of operators in the AOM bank (default `1L`).
#' @param gating_mode integer code selecting the gating strategy:
#'   `0L` = hard-select per component, `1L` = soft-mixture (default `0L`).
#'
#' @return A `n4m_method_fit` object. Use `predict()` for
#'   inference on new spectra and `coef()` to extract the gating
#'   coefficients.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(40 * 10), nrow = 40)
#' Y <- as.numeric(X[, 1] + rnorm(40, sd = 0.1))
#' fit <- aom_preprocess(X, Y)
#' class(fit)
#'
#' @export
aom_preprocess <- function(X, Y = NULL, n_operators = 1L, gating_mode = 0L) {
    # NOTE: n_operators > 1 currently errors ("unsupported strict-linear AOM
    # operator") — the native count-based auto-bank emits an unsupported
    # operator kind at index >= 1. Default limited to a single adaptive operator
    # pending the C-core auto-bank fix; for multi-operator banks use the richer
    # operator-bank API (exposed in the Python binding).
    X <- as.matrix(X)
    if (is.null(Y)) Y <- rep(0, nrow(X))
    n4m_method("aom_preprocess", X, Y, 1L,
                   params = list(n_operators = as.integer(n_operators),
                                  gating_mode = as.integer(gating_mode)))
}

#' AOM-PLS with global operator selection.
#'
#' Runs the compact `nirs4all` AOM bank through the n4m native AOM
#' selector. The selected preprocessing operator and number of latent
#' components are chosen by cross-validated RMSE.
#'
#' @param X numeric matrix of spectra (rows = samples, cols = wavelengths).
#' @param Y numeric vector or matrix of responses.
#' @param max_components maximum number of latent PLS components.
#' @param n_operators number of compact AOM bank operators to expose.
#' @param cv number of contiguous cross-validation folds.
#'
#' @return A named list containing `predictions`, operator diagnostics,
#'   CV scores, and selected component/operator metadata.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(40 * 20), nrow = 40)
#' Y <- as.numeric(X[, 1] + rnorm(40, sd = 0.1))
#' fit <- aom_pls(X, Y, max_components = 2L)
#' dim(fit$predictions)
#'
#' @export
aom_pls <- function(X, Y, max_components = 3L, n_operators = 9L, cv = 3L) {
    n4m_method("aom_pls", X, Y, as.integer(max_components),
                   params = list(max_components = as.integer(max_components),
                                  n_operators = as.integer(n_operators),
                                  cv = as.integer(cv)))
}

#' @rdname aom_pls
#' @export
aompls <- aom_pls

#' POP-PLS with per-component operator selection.
#'
#' Runs the compact `nirs4all` AOM bank with per-component operator
#' selection. Each retained PLS component may use a different preprocessing
#' operator.
#'
#' @inheritParams aom_pls
#'
#' @return A named list containing `predictions`, per-component selected
#'   operators, CV scores, and selected component metadata.
#'
#' @examples
#' set.seed(1)
#' X <- matrix(rnorm(40 * 20), nrow = 40)
#' Y <- as.numeric(X[, 1] + rnorm(40, sd = 0.1))
#' fit <- pop_pls(X, Y, max_components = 2L)
#' dim(fit$predictions)
#'
#' @export
pop_pls <- function(X, Y, max_components = 3L, n_operators = 9L, cv = 3L) {
    n4m_method("pop_pls", X, Y, as.integer(max_components),
                   params = list(max_components = as.integer(max_components),
                                  n_operators = as.integer(n_operators),
                                  cv = as.integer(cv)))
}

#' @rdname aom_pls
#' @export
poppls <- pop_pls

# The portable *_select selectors are generated in legacy_selectors_generated.R.

# ---- Diagnostics ----------------------------------------------------

#' One-SE rule from a (max_components × n_folds) fold RMSE matrix.
#' @param fold_rmse_matrix Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @export
one_se_rule <- function(fold_rmse_matrix) {
    fr <- as.matrix(fold_rmse_matrix)
    storage.mode(fr) <- "double"
    n4m_method("one_se_rule_compute", matrix(0, 2, 1), matrix(0, 2, 1),
                   nrow(fr), params = list(fold_rmse_matrix = fr))
}
