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

# ---- Selectors (no ValidationPlan or with default plan inside C) ----

#' MC-UVE stability selector (Cai et al. 2008; libPLS 1.95 mcuvepls).
#' @param n_components Integer. Number of PLS components.
#' @param top_k Number of variables selected, by decreasing absolute
#'   reliability |mean / sd| of the regression coefficients (required).
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X (y is centred).
#' @param n_runs Integer >= 2. Number of Monte Carlo PLS fits.
#' @param ratio Fraction of the rows (floor) in each calibration subset.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric vector of one response, with one value per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
stability_select <- function(X, Y, n_components = 2L, top_k,
                             pretreatment = c("center", "autoscaling"),
                             n_runs = 1000L, ratio = 0.75, seed = 0L) {
    n4m_method("stability_select", X, Y, n_components,
                   params = list(pretreatment = .n4m_select_code(
                                     pretreatment, c("center", "autoscaling")),
                                  n_runs = as.integer(n_runs),
                                  ratio = as.numeric(ratio),
                                  top_k = as.integer(top_k),
                                  seed = as.numeric(seed)))
}

#' UVE — Uninformative Variable Elimination.
#' @param n_components Integer. Number of latent components.
#' @param noise_features Number of artificial noise variables (0: as many as
#'   the columns of X).
#' @param noise_scale Scale of the uniform noise variables.
#' @param noise_seed Non-negative integer seed of the noise variables.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
uve_select <- function(X, Y, n_components = 2L, noise_features = 0L,
                       noise_scale = 1e-10, noise_seed = 0L) {
    n4m_method("uve_select", X, Y, n_components,
                   params = list(noise_features = as.integer(noise_features),
                                  noise_scale = as.numeric(noise_scale),
                                  noise_seed = as.numeric(noise_seed)))
}

#' Interval selector (iPLS).
#' @param n_components Integer. Number of latent components.
#' @param interval_width Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param step Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
interval_select <- function(X, Y, n_components, interval_width = 10L, step = 1L) {
    n4m_method("interval_select", X, Y, n_components,
                   params = list(interval_width = as.integer(interval_width),
                                  step = as.integer(step)))
}

#' Random Frog (libPLS 1.95 randomfrog_pls).
#' @param n_components Integer. Maximum number of PLS components.
#' @param top_k Number of variables selected, by decreasing selection
#'   probability (required).
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X and y.
#' @param n_iterations Integer >= 1. Number of reversible-jump iterations.
#' @param initial_size Integer >= 2. Size of the initial variable subset.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
random_frog_select <- function(X, Y, n_components = 10L, top_k,
                                pretreatment = c("center", "autoscaling"),
                                n_iterations = 10000L, initial_size = 2L, seed = 0L) {
    n4m_method("random_frog_select", X, Y, n_components,
                   params = list(pretreatment = .n4m_select_code(
                                     pretreatment, c("center", "autoscaling")),
                                  n_iterations = as.integer(n_iterations),
                                  initial_size = as.integer(initial_size),
                                  top_k = as.integer(top_k),
                                  seed = as.numeric(seed)))
}

#' SCARS — stability competitive adaptive reweighted sampling.
#' @param n_components Integer. Maximum number of PLS components.
#' @param n_folds Integer >= 2. Number of cross-validation folds.
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X and y.
#' @param n_loops Integer >= 2. Number of SCARS loops.
#' @param n_monte_carlo Integer >= 2. PLS fits per loop for the stability.
#' @param sample_ratio Fraction of the rows of each Monte Carlo fit.
#' @param lv_rule Number of components of each subset's RMSECV:
#'   \code{"one_sd"} (the smallest within one standard deviation of the
#'   minimum) or \code{"minimum"}.
#' @param cv_order Row order of the cross-validation folds: \code{"sorted"}
#'   (by y), \code{"random"} or \code{"original"}.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
scars_select <- function(X, Y, n_components = 2L, n_folds = 5L,
                          pretreatment = c("center", "autoscaling"),
                          n_loops = 50L, n_monte_carlo = 100L, sample_ratio = 0.7,
                          lv_rule = c("one_sd", "minimum"),
                          cv_order = c("sorted", "random", "original"), seed = 0L) {
    n4m_method("scars_select", X, Y, n_components,
                   params = list(n_folds = as.integer(n_folds),
                                  pretreatment = .n4m_select_code(
                                      pretreatment, c("center", "autoscaling")),
                                  n_loops = as.integer(n_loops),
                                  n_monte_carlo = as.integer(n_monte_carlo),
                                  sample_ratio = as.numeric(sample_ratio),
                                  lv_rule = .n4m_select_code(lv_rule, c("one_sd", "minimum")),
                                  cv_order = .n4m_select_code(
                                      cv_order, c("sorted", "random", "original")),
                                  seed = as.numeric(seed)))
}

#' GA-PLS (Leardi 2000, the authors' gapls.m algorithm).
#' @param autoscaling Pretreatment of X and y: \code{"raw"}, \code{"center"}
#'   or \code{"autoscaling"}.
#' @param n_deletion_groups Integer. Number of CV deletion groups.
#' @param population_size Integer. Chromosomes per population.
#' @param initial_variables_mean Mean number of variables of an initial
#'   chromosome.
#' @param max_variables Integer. Maximum number of variables of a chromosome.
#' @param mutation_probability Numeric. Mutation probability.
#' @param crossover_probability Numeric. Crossover probability.
#' @param backward_frequency Integer. Evaluations between backward stepwise
#'   eliminations.
#' @param n_runs Integer. Number of independent GA runs.
#' @param max_components Integer. Maximum number of PLS components.
#' @param n_evaluations Integer. Evaluations per run.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
ga_select <- function(X, Y, autoscaling = c("autoscaling", "raw", "center"),
                       n_deletion_groups = 5L, population_size = 30L,
                       initial_variables_mean = 5.0, max_variables = 30L,
                       mutation_probability = 0.01, crossover_probability = 0.5,
                       backward_frequency = 100L, n_runs = 100L,
                       max_components = 15L, n_evaluations = 200L, seed = 0L) {
    # GA-PLS takes no n_components: max_components bounds the PLS models.
    n4m_method("ga_select", X, Y, max(1L, as.integer(max_components)),
                   params = list(autoscaling = .n4m_select_code(
                                     autoscaling, c("raw", "center", "autoscaling")),
                                  n_deletion_groups = as.integer(n_deletion_groups),
                                  population_size = as.integer(population_size),
                                  initial_variables_mean = as.numeric(initial_variables_mean),
                                  max_variables = as.integer(max_variables),
                                  mutation_probability = as.numeric(mutation_probability),
                                  crossover_probability = as.numeric(crossover_probability),
                                  backward_frequency = as.integer(backward_frequency),
                                  n_runs = as.integer(n_runs),
                                  max_components = as.integer(max_components),
                                  n_evaluations = as.integer(n_evaluations),
                                  seed = as.numeric(seed)))
}

#' PSO-PLS (Binary Particle Swarm Optimization).
#' @param n_components Integer. Number of latent components.
#' @param n_swarm Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param n_iterations Integer >= 1. Number of outer-loop iterations.
#' @param w Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param c1 Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param c2 Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param v_max Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param seed Integer. Random seed for reproducibility.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
pso_select <- function(X, Y, n_components,
                        n_swarm = 30L, n_iterations = 50L,
                        w = 0.729, c1 = 1.494, c2 = 1.494, v_max = 4.0,
                        seed = 0L) {
    n4m_method("pso_select", X, Y, n_components,
                   params = list(n_swarm = as.integer(n_swarm),
                                  n_iterations = as.integer(n_iterations),
                                  w = w, c1 = c1, c2 = c2, v_max = v_max,
                                  seed = as.integer(seed)))
}

#' VISSA — Variable Iterative Space Shrinkage Approach (Deng et al. 2014).
#' @param n_components Integer. Maximum number of PLS components.
#' @param n_folds Integer >= 2. Number of cross-validation folds.
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X and y.
#' @param n_submodels Integer. Weighted binary matrix sampling submodels per round.
#' @param ratio Numeric in (0, 1). Fraction of best submodels kept per round.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
vissa_select <- function(X, Y, n_components = 10L, n_folds = 5L,
                          pretreatment = c("center", "autoscaling"),
                          n_submodels = 5000L, ratio = 0.05, seed = 0L) {
    n4m_method("vissa_select", X, Y, n_components,
                   params = list(n_folds = as.integer(n_folds),
                                  pretreatment = .n4m_select_code(
                                      pretreatment, c("center", "autoscaling")),
                                  n_submodels = as.integer(n_submodels),
                                  ratio = as.numeric(ratio),
                                  seed = as.numeric(seed)))
}

#' Shaving - repeated shaving of variables (R plsVarSel shaving).
#' @param n_components Integer. Maximum number of PLS components.
#' @param method Filter code: 0 SR, 1 VIP, 3 LW, 4 RC (2, sMC, is refused).
#' @param prop Numeric in (0, 1). Fraction of the remaining variables removed per step.
#' @param min_left Numeric. Variables left at the end; below 1, a fraction of the columns.
#' @param comp_type Integer. 0 chooses the components by CV, 1 uses the maximum.
#' @param n_segments Integer. Number of random cross-validation segments.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
shaving_select <- function(X, Y, n_components = 10L, method = 0L, prop = 0.2,
                            min_left = 2.0, comp_type = 0L, n_segments = 10L,
                            seed = 0L) {
    n4m_method("shaving_select", X, Y, n_components,
                   params = list(method = as.integer(method),
                                  prop = as.numeric(prop),
                                  min_left = as.numeric(min_left),
                                  comp_type = as.integer(comp_type),
                                  n_segments = as.integer(n_segments),
                                  seed = as.numeric(seed)))
}

#' BVE-PLS — backward variable elimination on VIP (R plsVarSel bve_pls).
#' @param n_components Integer. Maximum number of PLS components.
#' @param ratio Numeric in (0, 1). Fraction of rows in the calibration split.
#' @param vip_threshold Numeric. VIP threshold of the elimination.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
bve_select <- function(X, Y, n_components = 10L, ratio = 0.75, vip_threshold = 1.0,
                        seed = 0L) {
    n4m_method("bve_select", X, Y, n_components,
                   params = list(ratio = as.numeric(ratio),
                                  vip_threshold = as.numeric(vip_threshold),
                                  seed = as.numeric(seed)))
}

#' T2-PLS - Hotelling T2-based selection (R plsVarSel T2_pls).
#' @param n_components Integer. Maximum number of PLS components.
#' @param alpha_thresholds Numeric vector in (0, 1). Significance levels of the T2 limit.
#' @param ratio Numeric in (0, 1). Fraction of rows in the calibration split.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
t2_select <- function(X, Y, n_components = 10L,
                       alpha_thresholds = c(0.2, 0.15, 0.1, 0.05, 0.01),
                       ratio = 0.75, seed = 0L) {
    n4m_method("t2_select", X, Y, n_components,
                   params = list(alpha_thresholds = as.numeric(alpha_thresholds),
                                  ratio = as.numeric(ratio),
                                  seed = as.numeric(seed)))
}

#' WVC-PLS — weighted vector correlation top-k selector.
#' @param n_components Integer. Number of latent components.
#' @param top_k Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param normalize Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A list with one final cumulative score per predictor in scores and the selected indices in selected_indices.
#' @export
wvc_select <- function(X, Y, n_components, top_k = 10L, normalize = TRUE) {
    n4m_method("wvc_select", X, Y, n_components,
                   params = list(top_k = as.integer(top_k),
                                  normalize = as.integer(normalize)))
}

#' WVC-threshold - thresholded WVC-PLS (R plsVarSel WVC_pls with threshold).
#' @param n_components Integer. Number of latent components.
#' @param normalize Logical. Divide each WVC column by its maximum.
#' @param threshold Numeric. Loading weights whose WVC is below it are set to zero.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
wvc_threshold_select <- function(X, Y, n_components = 2L, normalize = TRUE,
                                  threshold = 0.5) {
    n4m_method("wvc_threshold_select", X, Y, n_components,
                   params = list(normalize = as.integer(normalize),
                                  threshold = as.numeric(threshold)))
}

#' EMCUVE — ensemble Monte Carlo UVE.
#' @param n_components Integer. Number of latent components.
#' @param noise_features Number of artificial noise variables (0: as many as
#'   the columns of X).
#' @param noise_scale Scale of the uniform noise variables.
#' @param noise_seed Non-negative integer seed of the noise variables.
#' @param n_ensembles Integer. Number of UVE ensemble members.
#' @param vote_threshold Numeric in (0, 1]. Vote fraction a variable needs.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @param sample_size Number of calibration rows per Monte Carlo fit (0 uses the
#'   larger of three quarters of the rows, rounded down, and n_components + 1).
#' @param n_runs Number of Monte Carlo fits per ensemble member.
#' @param threshold_mode Whether to take the absolute value of the largest
#'   signed noise score or the largest absolute noise score.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
emcuve_select <- function(X, Y, n_components = 2L,
                           noise_features = 0L, noise_scale = 1e-10, noise_seed = 0L,
                           n_ensembles = 10L, vote_threshold = 0.5,
                           sample_size = 0L, n_runs = 100L,
                           threshold_mode = c("abs_max", "max_abs")) {
    threshold_mode <- match.arg(threshold_mode)
    n4m_method("emcuve_select", X, Y, n_components,
                   params = list(noise_features = as.integer(noise_features),
                                  noise_scale = as.numeric(noise_scale),
                                  noise_seed = as.numeric(noise_seed),
                                  n_ensembles = as.integer(n_ensembles),
                                  vote_threshold = as.numeric(vote_threshold),
                                  sample_size = as.integer(sample_size),
                                  n_runs = as.integer(n_runs),
                                  threshold_mode = match(threshold_mode, c("abs_max", "max_abs")) - 1L))
}

#' Randomization test selector.
#' @param n_components Integer. Number of latent components.
#' @param n_permutations Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param randomization_seed Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param alpha Numeric in [0, 1]. Elastic-net / penalty mixing parameter.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
randomization_select <- function(X, Y, n_components,
                                  n_permutations = 100L,
                                  randomization_seed = 0L, alpha = 0.05) {
    n4m_method("randomization_select", X, Y, n_components,
                   params = list(n_permutations = as.integer(n_permutations),
                                  randomization_seed =
                                      as.integer(randomization_seed),
                                  alpha = alpha))
}

#' biPLS — backward interval PLS (Leardi & Norgaard 2004, iToolbox bipls).
#' @param n_components Integer. Largest number of latent components; each
#'   model uses the first local minimum of its RMSECV.
#' @param n_intervals Integer. Number of equidistant intervals (the first
#'   `ncol(X) %% n_intervals` are one column longer).
#' @param min_intervals Integer. Number of intervals left at the end of the
#'   elimination path (1, the default, is the full bipls path).
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
bipls_select <- function(X, Y, n_components,
                          n_intervals = 10L, min_intervals = 1L) {
    n4m_method("bipls_select", X, Y, n_components,
                   params = list(n_intervals = as.integer(n_intervals),
                                  min_intervals = as.integer(min_intervals)))
}

#' siPLS — synergistic interval PLS.
#' @param n_components Integer. Number of latent components.
#' @param interval_width Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param combination_size Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @export
sipls_select <- function(X, Y, n_components,
                          interval_width = 10L, combination_size = 2L) {
    n4m_method("sipls_select", X, Y, n_components,
                   params = list(interval_width = as.integer(interval_width),
                                  combination_size = as.integer(combination_size)))
}

#' REP-PLS — regularized elimination procedure (R plsVarSel rep_pls).
#' @param n_components Integer. Maximum number of PLS components.
#' @param ratio Numeric in (0, 1). Fraction of rows in each calibration split.
#' @param vip_threshold Numeric. VIP threshold of the elimination.
#' @param n_repeats Integer >= 1. Number of repeated splits.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
rep_select <- function(X, Y, n_components = 10L, ratio = 0.75, vip_threshold = 1.0,
                        n_repeats = 3L, seed = 0L) {
    n4m_method("rep_select", X, Y, n_components,
                   params = list(ratio = as.numeric(ratio),
                                  vip_threshold = as.numeric(vip_threshold),
                                  n_repeats = as.integer(n_repeats),
                                  seed = as.numeric(seed)))
}

#' IPW-PLS — iterative predictor weighting (R plsVarSel ipw_pls).
#' @param n_components Integer. Maximum number of PLS components.
#' @param n_iterations Integer >= 1. Number of weighting iterations.
#' @param threshold Numeric in [0, 1]. Importance threshold of the filter.
#' @param scale Logical. Standardize X and y.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
ipw_select <- function(X, Y, n_components = 10L, n_iterations = 10L,
                        threshold = 0.01, scale = TRUE, seed = 0L) {
    n4m_method("ipw_select", X, Y, n_components,
                   params = list(n_iterations = as.integer(n_iterations),
                                  threshold = as.numeric(threshold),
                                  scale = as.integer(isTRUE(as.logical(scale))),
                                  seed = as.numeric(seed)))
}

#' ST-PLS — soft-threshold PLS (R plsVarSel stpls).
#' @param n_components Integer. Maximum number of PLS components.
#' @param shrink Numeric vector of shrinkage values in [0, 1).
#' @param n_segments Integer >= 2. Number of cross-validation segments.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
st_select <- function(X, Y, n_components = 5L,
                       shrink = c(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                       n_segments = 10L, seed = 0L) {
    n4m_method("st_select", X, Y, n_components,
                   params = list(shrink = as.numeric(shrink),
                                  n_segments = as.integer(n_segments),
                                  seed = as.numeric(seed)))
}

#' IRIV — Iteratively Retaining Informative Variables (libPLS 1.95 iriv).
#' @param n_components Integer. Maximum number of PLS components (A_max); the
#'   number used is the plscv RMSECV minimum.
#' @param n_folds Integer >= 2. Number of cross-validation folds.
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X for the
#'   initial and backward-elimination cross-validation (the round models are
#'   centred, as in iriv.m).
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection.
#' @export
iriv_select <- function(X, Y, n_components = 10L, n_folds = 5L,
                        pretreatment = c("center", "autoscaling"), seed = 0L) {
    n4m_method("iriv_select", X, Y, n_components,
                   params = list(n_folds = as.integer(n_folds),
                                  pretreatment = .n4m_select_code(
                                      pretreatment, c("center", "autoscaling")),
                                  seed = as.numeric(seed)))
}

#' IRF — Interval Random Frog (libPLS 1.95 irf).
#' @param n_components Integer. Maximum number of PLS components.
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X during the
#'   chain (the final RMSECV curve always centres X, as irf.m).
#' @param n_iterations Integer >= 1. Number of Random Frog iterations.
#' @param window_size Integer >= 1. Width of the sliding windows.
#' @param initial_intervals Integer >= 1. Size of the initial window subset.
#' @param seed Non-negative integer seed of the SplitMix64 draws.
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric matrix or vector of responses, with one row per sample.
#' @return A named list of the native result entries; \code{selected_indices}
#'   (1-based) is the selection, the union of the leading ranked windows with
#'   the lowest RMSECV.
#' @export
irf_select <- function(X, Y, n_components = 10L,
                       pretreatment = c("center", "autoscaling"),
                       n_iterations = 1000L, window_size = 10L,
                       initial_intervals = 20L, seed = 0L) {
    n4m_method("irf_select", X, Y, n_components,
                   params = list(pretreatment = .n4m_select_code(
                                     pretreatment, c("center", "autoscaling")),
                                  n_iterations = as.integer(n_iterations),
                                  window_size = as.integer(window_size),
                                  initial_intervals =
                                      as.integer(initial_intervals),
                                  seed = as.numeric(seed)))
}

#' VIP-SPA hybrid selector.
#'
#' VIP of a PLS fit on the calibration rows (Wold et al. 2001), then the SPA
#' of [spa_select()] (the authors' `spa.m`, with leave-one-out
#' cross-validation) on the columns with VIP above `vip_threshold`.
#'
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric vector or one-column matrix of responses.
#' @param n_components Integer. Number of PLS components of the VIP.
#' @param vip_threshold Numeric >= 0. VIP cut-off (1 by default).
#' @param m_min,m_max,autoscaling,elimination SPA parameters, see [spa_select()].
#' @export
vip_spa_select <- function(X, Y, n_components, vip_threshold = 1.0, m_min = 1L,
                           m_max = 0L, autoscaling = FALSE, elimination = TRUE) {
    n4m_method("vip_spa_select", X, Y, n_components,
               params = list(vip_threshold = vip_threshold,
                             m_min = as.integer(m_min),
                             m_max = as.integer(m_max),
                             autoscaling = as.logical(autoscaling),
                             elimination = as.logical(elimination)))
}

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
