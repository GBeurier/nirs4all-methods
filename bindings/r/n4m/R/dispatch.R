# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# Unified low-level dispatcher wrapper. Calls the r_n4m_dispatch_fit C
# entry point which handles 37 named fit/producer branches + 2 diagnostics by
# algorithm name + a named params list. Not every branch is a reusable X-to-y
# predictor. The portable *_select names fit their catalog selector role
# (legacy_selectors_generated.R).
#
# Most users should reach for the dedicated tier-2 wrappers (sparse_pls,
# cppls, mb_pls, …); n4m_method is the escape hatch for new
# algorithms not yet wrapped or for advanced usage.

# Keys read by r_n4m_dispatch_fit. The dispatcher takes scale_x separately.
.n4m_dispatch_parameters <- function(algo) {
    if (algo %in% names(.n4m_affine_methods))
        return(setdiff(.n4m_affine_methods[[algo]], "scale_x"))
    switch(algo,
        weighted_pls = "sample_weights",
        recursive_pls = "window_size",
        kernel_pls = c("kernel_type", "gamma", "coef0", "degree"),
        o2pls = c("n_predictive", "n_x_orthogonal", "n_y_orthogonal"),
        sparse_pls_da = c("y_labels", "sparsity_lambda"),
        so_pls = c("block_sizes", "n_components_per_block"),
        rosa = "block_sizes",
        on_pls = c("block_sizes", "n_joint", "n_unique_per_block"),
        gpr_pls = c("length_scale", "noise_level", "seed"),
        pls_glm = "poisson",
        pls_qda = "y_labels",
        pls_cox = c("survival_times", "event_indicators"),
        pds = c("X_target", "window_half_width"),
        ds = "X_target",
        lw_pls = "n_neighbors",
        pls_lda = , pls_logistic = c("y_labels", "n_classes"),
        aom_preprocess = c("n_operators", "gating_mode"),
        aom_pls = , pop_pls = c("n_operators", "cv", "max_components"),
        one_se_rule_compute = "fold_rmse_matrix",
        character())
}

#' Low-level n4m method dispatcher.
#'
#' @param algo Character; algorithm name (see Details).
#' @param X Numeric matrix or NULL (for one_se_rule_compute).
#' @param Y Numeric matrix or vector. Pass an n x 1 placeholder for
#'   classifier-style fits where labels go in `params$y_labels`.
#' @param n_components Positive integer.
#' @param params Named list of algorithm-specific parameters
#'   (sparsity_lambda, sample_weights, block_sizes, X_target,
#'   y_labels, alpha_thresholds, ...).
#' @param center_x,scale_x,center_y,scale_y Boolean preprocessing flags
#'   (default centering, no scaling — matches the Python tier-1 defaults).
#' @return A named list with the MethodResult arrays + scalars. Index
#'   fields (`selected_indices`, `selected_intervals`, ...) are 1-based. A
#'   `*_select` name returns the value of its portable selector.
#'
#' @details Supported algorithm names:
#'
#' Fit/producer branches (37; not all support out-of-sample prediction):
#'   "sparse_simpls" "cppls" "ecr" "di_pls"
#'   "weighted_pls" "robust_pls" "ridge_pls" "continuum_regression"
#'   "recursive_pls" "n_pls" "kernel_pls" "o2pls" "sparse_pls_da"
#'   "group_sparse_pls" "fused_sparse_pls" "so_pls" "on_pls" "rosa"
#'   "bagging_pls" "boosting_pls" "random_subspace_pls" "gpr_pls"
#'   "pls_glm" "pls_qda" "pls_cox" "pds" "ds" "mir_pls"
#'   "missing_aware_nipals" "mb_pls" "lw_pls" "pls_lda" "pls_logistic"
#'   "ridge" "aom_preprocess" "aom_pls" "pop_pls"
#'
#' Selectors: every portable "*_select" name of
#'   \code{\link{n4m_legacy_selectors}} (for example "cars_select") fits its catalog
#'   selector role through the generic estimator roles. \code{params} holds the
#'   arguments of that function and \code{n_components} its component count; the
#'   preprocessing flags must keep their defaults (the role defines its own
#'   pretreatment).
#'
#' Diagnostics (2 via dispatcher):
#'   "approximate_press_compute" "one_se_rule_compute"
#'
#' @export
n4m_method <- function(algo, X, Y, n_components, params = list(),
                            center_x = TRUE, scale_x = FALSE,
                            center_y = TRUE, scale_y = FALSE) {
    spec <- .n4m_legacy_selectors[[algo]]
    if (!is.null(spec)) {
        if (!identical(c(center_x, scale_x, center_y, scale_y), c(TRUE, FALSE, TRUE, FALSE))) {
            stop(algo, " takes no preprocessing flags; its role defines the pretreatment",
                 call. = FALSE)
        }
        unknown <- setdiff(names(params), names(spec$arguments))
        if (length(unknown)) {
            stop("unsupported ", algo, " parameters: ", paste(unknown, collapse = ", "),
                 call. = FALSE)
        }
        if ("n_components" %in% names(spec$arguments)) params$n_components <- n_components
        return(.n4m_legacy_select(algo, X, Y, params))
    }
    if (length(params)) {
        if (is.null(names(params))) stop("params must be named", call. = FALSE)
        .n4m_check_keys(names(params), .n4m_dispatch_parameters(algo), "unknown parameter")
    }
    if (!is.matrix(X)) X <- as.matrix(X)
    if (is.null(dim(Y))) Y <- matrix(as.numeric(Y), ncol = 1L)
    storage.mode(X) <- "double"
    storage.mode(Y) <- "double"
    .Call("r_n4m_dispatch_fit",
          as.character(algo), X, Y, as.integer(n_components), params,
          as.integer(as.logical(center_x)),
          as.integer(as.logical(scale_x)),
          as.integer(as.logical(center_y)),
          as.integer(as.logical(scale_y)),
          PACKAGE = "n4m")
}
