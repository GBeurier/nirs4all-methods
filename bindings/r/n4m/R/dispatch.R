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

#' Low-level n4m method dispatcher.
#'
#' @param algo Character; algorithm name (see Details).
#' @param X Numeric matrix or NULL (for one_se_rule_compute).
#' @param Y Numeric matrix or vector. Pass an n x 1 placeholder for
#'   classifier-style fits where labels go in `params$y_labels`.
#' @param n_components Positive integer.
#' @param params Named list of algorithm-specific parameters
#'   (sparsity_lambda, sample_weights, block_sizes, X_target,
#'   y_labels, alpha_thresholds, ...). An omitted parameter takes the default
#'   that the native method declares; one without a default is required.
#' @param center_x,scale_x,center_y,scale_y Boolean preprocessing flags. `NULL`
#'   uses the default that the native method declares; a method that declares
#'   none centers and does not scale.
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
#'   preprocessing flags must be omitted (the role defines its own
#'   pretreatment).
#'
#' Diagnostics (2 via dispatcher):
#'   "approximate_press_compute" "one_se_rule_compute"
#'
#' @export
n4m_method <- function(algo, X, Y, n_components, params = list(),
                            center_x = NULL, scale_x = NULL,
                            center_y = NULL, scale_y = NULL) {
    spec <- .n4m_legacy_selectors[[algo]]
    if (!is.null(spec)) {
        if (length(c(center_x, scale_x, center_y, scale_y))) {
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
    if (!is.matrix(X)) X <- as.matrix(X)
    if (is.null(dim(Y))) Y <- matrix(as.numeric(Y), ncol = 1L)
    storage.mode(X) <- "double"
    storage.mode(Y) <- "double"
    flag <- function(value) if (is.null(value)) NA_integer_ else as.integer(as.logical(value))
    .Call("r_n4m_dispatch_fit",
          as.character(algo), X, Y, as.integer(n_components), params,
          flag(center_x),
          flag(scale_x),
          flag(center_y),
          flag(scale_y),
          PACKAGE = "n4m")
}
