# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

mixed_effects <- function(x, y, groups, reml = NULL, max_evaluations = NULL,
                          tolerance = NULL, rank_tolerance = NULL, boundary_tolerance = NULL) {
  x <- preflight_matrix(x)
  y <- diagnostic_numeric_vector(y)
  if (is.null(dim(groups))) groups <- matrix(groups, ncol = 1L)
  if (!is.matrix(groups) || !(is.character(groups) || (is.numeric(groups) && !is.complex(groups)))) {
    stop("Expected numeric or decimal integer group codes", call. = FALSE)
  }
  if (is.numeric(groups)) storage.mode(groups) <- "double"
  if (!is.null(reml) && (!is.logical(reml) || length(reml) != 1L || is.na(reml))) {
    stop("Expected one logical REML flag", call. = FALSE)
  }
  if (!is.null(max_evaluations)) max_evaluations <- preflight_count(max_evaluations, 1L)
  real_option <- function(value) {
    if (is.null(value)) return(NULL)
    if (!is.numeric(value) || is.complex(value) || length(value) != 1L || !is.finite(value)) {
      stop("Expected a finite real tolerance", call. = FALSE)
    }
    as.double(value)
  }
  result <- .Call(r_n4m_mixed_effects, x, y, groups,
    list(reml, max_evaluations, real_option(tolerance), real_option(rank_tolerance),
         real_option(boundary_tolerance)))
  if (is.null(result)) {
    return(list(state = "unavailable", reason = "mixed_effects_backend_not_compiled"))
  }
  result$covariance <- t(result$covariance)
  result$diagnostics <- as.list(stats::setNames(result$diagnostics, c(
    "fit_state", "reason", "converged", "singular", "boundary", "optimizer_status",
    "observations", "fixed_effects", "group_terms", "design_rank", "total_group_levels",
    "evaluations", "objective", "log_likelihood", "residual_df", "condition_number"
  )))
  result$state <- if (result$diagnostics$fit_state <= 1) "ready" else "unavailable"
  result$uncertainty_kind <- "conditional_plugin_standard_error"
  result
}
