# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# Variable selection wrappers (tier 1). All selectors return either:
#   - a list with `selected_indices` (1-based after the C-side conversion
#     done here), `scores` (when applicable), `best_rmse` (when applicable)

#' VIP (Variable Importance in Projection) ranker.
#'
#' Operates on an already-fitted n4m model handle (from
#' `n4m_fit`). Returns the top-`top_k` features by VIP score.
#'
#' @param model External pointer from `n4m_fit()`.
#' @param X Numeric matrix used for the fit (re-passed for diagnostics).
#' @param top_k Integer; number of features to return.
#' @return A list with `scores` (length p VIP scores) and
#'   `selected_indices` (1-based, length top_k).
#' @export
vip_select <- function(model, X, top_k) {
  if (!is.matrix(X)) X <- as.matrix(X)
  storage.mode(X) <- "double"
  res <- .Call("r_n4m_variable_select_rank",
                model, X, 0L, as.integer(top_k),
                PACKAGE = "pls4all")
  # C side returns 0-based indices; expose 1-based to R idiom.
  if (!is.null(res$selected_indices))
    res$selected_indices <- as.integer(res$selected_indices) + 1L
  res
}

#' Coefficient-magnitude ranker.
#' @inheritParams vip_select
#' @return A list with `scores` (|coef| sums) and `selected_indices`.
#' @param model Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param top_k Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @export
coefficient_select <- function(model, X, top_k) {
  if (!is.matrix(X)) X <- as.matrix(X)
  storage.mode(X) <- "double"
  res <- .Call("r_n4m_variable_select_rank",
                model, X, 1L, as.integer(top_k),
                PACKAGE = "pls4all")
  if (!is.null(res$selected_indices))
    res$selected_indices <- as.integer(res$selected_indices) + 1L
  res
}

#' Selectivity-ratio ranker.
#' @inheritParams vip_select
#' @return A list with `scores` and `selected_indices`.
#' @param model Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @param top_k Method-specific parameter. See the underlying `*_fit()` function for the exact semantics.
#' @export
selectivity_ratio_select <- function(model, X, top_k) {
  if (!is.matrix(X)) X <- as.matrix(X)
  storage.mode(X) <- "double"
  res <- .Call("r_n4m_variable_select_rank",
                model, X, 2L, as.integer(top_k),
                PACKAGE = "pls4all")
  if (!is.null(res$selected_indices))
    res$selected_indices <- as.integer(res$selected_indices) + 1L
  res
}

#' SPA — Successive Projections Algorithm.
#'
#' The algorithm of the authors' `spa.m` (Araujo et al. 2001, with the
#' variable elimination of Galvao et al. 2008): projection chains from every
#' start variable, chain prefix and start chosen by the leave-one-out PRESS of
#' an MLR, then elimination of the least relevant variables while the PRESS
#' stays below the F-test bound (alpha = 0.25).
#'
#' @param X Numeric matrix of predictors (rows = samples, cols = features).
#' @param Y Numeric vector or one-column matrix of responses.
#' @param m_min Integer >= 1. Smallest number of variables.
#' @param m_max Integer >= 0. Largest number of variables; 0 selects
#'   `min(nrow(X) - 2, ncol(X))`.
#' @param autoscaling Logical. Divide each column by its standard deviation
#'   before the projections (the columns are always centred).
#' @param elimination Logical. Apply the elimination phase.
#' @return A list with `press_scree`, `press_critical`, `n_selected` and
#'   `selected_indices` (1-based, ascending).
#' @export
spa_select <- function(X, Y, m_min = 1L, m_max = 0L, autoscaling = FALSE,
                       elimination = TRUE) {
  xy <- .coerce_xy(X, Y)
  res <- .Call("r_n4m_spa_select",
                xy$X, xy$Y,
                as.integer(m_min), as.integer(m_max),
                as.logical(autoscaling), as.logical(elimination),
                PACKAGE = "pls4all")
  if (!is.null(res$selected_indices))
    res$selected_indices <- as.integer(res$selected_indices) + 1L
  res
}

#' CARS — Competitive Adaptive Reweighted Sampling (libPLS 1.95 carspls).
#'
#' @param n_components Integer. Maximum number of PLS components.
#' @param n_folds Integer >= 2. Number of cross-validation folds.
#' @param pretreatment \code{"center"} or \code{"autoscaling"} of X and y.
#' @param n_runs Integer >= 2. Number of sampling runs.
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
cars_select <- function(X, Y, n_components = 2L, n_folds = 5L,
                         pretreatment = c("center", "autoscaling"), n_runs = 50L,
                         lv_rule = c("one_sd", "minimum"),
                         cv_order = c("sorted", "random", "original"), seed = 0L) {
    n4m_method("cars_select", X, Y, n_components,
                   params = list(n_folds = as.integer(n_folds),
                                  pretreatment = .n4m_select_code(
                                      pretreatment, c("center", "autoscaling")),
                                  n_runs = as.integer(n_runs),
                                  lv_rule = .n4m_select_code(lv_rule, c("one_sd", "minimum")),
                                  cv_order = .n4m_select_code(
                                      cv_order, c("sorted", "random", "original")),
                                  seed = as.numeric(seed)))
}

# Integer code (0-based position in `choices`) of an enumerated selector
# parameter given by name; the first element of a default vector is used.
.n4m_select_code <- function(value, choices) {
    name <- deparse(substitute(value))
    if (is.numeric(value) && length(value) == 1L && value %in% (seq_along(choices) - 1L)) {
        return(as.integer(value))
    }
    if (!is.character(value) || length(value) < 1L || !(value[[1L]] %in% choices)) {
        stop(sprintf("%s must be one of %s", name,
                     paste0('"', choices, '"', collapse = ", ")), call. = FALSE)
    }
    as.integer(match(value[[1L]], choices) - 1L)
}
