# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# Variable selection. The rankers below score an already-fitted model handle.
# The portable *_select names (legacy_selectors_generated.R) fit their catalog
# selector role through the generic estimator roles (.n4m_legacy_select).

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
                PACKAGE = "n4m")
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
                PACKAGE = "n4m")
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
                PACKAGE = "n4m")
  if (!is.null(res$selected_indices))
    res$selected_indices <- as.integer(res$selected_indices) + 1L
  res
}

# Fits the catalog selector role of a portable *_select name. `values` holds
# the entry point's arguments; NULL ones take the role default. Enumerated
# arguments take a choice label or its integer code (zero-based position in
# the role's choices). Returns the role fit result with 1-based
# selected_indices.
.n4m_legacy_select <- function(name, X, Y, values) {
  spec <- .n4m_legacy_selectors[[name]]
  values <- values[!vapply(values, is.null, logical(1))]
  missing_required <- setdiff(spec$required, names(values))
  if (length(missing_required)) {
    stop(name, " requires explicit ", paste(missing_required, collapse = ", "), call. = FALSE)
  }
  X <- .n4m_as_matrix(X)
  params <- list()
  for (arg in names(values)) {
    param <- spec$arguments[[arg]]
    choices <- spec$choices[[param]]
    params[[param]] <- if (is.null(choices)) values[[arg]] else
      .n4m_select_label(arg, values[[arg]], choices)
  }
  if (spec$plan) {
    if (nrow(X) < 4L) stop("selector validation plan requires at least 4 samples", call. = FALSE)
    params$cv <- min(3L, nrow(X) %/% 2L)
  }
  fitted <- n4m_estimator_fit(
    .n4m_estimator(spec$method_id, .n4m_method_roles[[spec$method_id]], params), X, Y)
  out <- n4m_fit_result(fitted)
  if (is.null(out)) out <- list()
  for (entry in intersect(setdiff(.n4m_legacy_index_entries, "selected_indices"), names(out))) {
    out[[entry]] <- out[[entry]] + 1L
  }
  out$selected_indices <- n4m_selected_indices(fitted)
  out
}

# A choice label, or the label at an integer code (zero-based position).
.n4m_select_label <- function(name, value, choices) {
  if (is.numeric(value) && length(value) == 1L && !is.na(value) &&
      value %in% (seq_along(choices) - 1L)) {
    return(choices[[value + 1L]])
  }
  if (is.character(value) && length(value) == 1L && value %in% choices) return(value)
  stop(sprintf("%s must be one of %s or its integer code", name,
               paste0('"', choices, '"', collapse = ", ")), call. = FALSE)
}
