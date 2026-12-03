# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

fanova <- function(x, y, feature_types, bounds, x_validation = NULL, y_validation = NULL,
                   num_trees = NULL, max_depth = NULL, min_samples_leaf = NULL,
                   max_features = NULL, seed = NULL, max_order = NULL,
                   max_marginal_evaluations = NULL) {
  x <- preflight_matrix(x)
  y <- diagnostic_numeric_vector(y)
  feature_types <- diagnostic_numeric_vector(feature_types)
  bounds <- preflight_matrix(bounds)
  if (xor(is.null(x_validation), is.null(y_validation))) {
    stop("Supply both validation matrices or neither", call. = FALSE)
  }
  if (!is.null(x_validation)) {
    x_validation <- preflight_matrix(x_validation)
    y_validation <- diagnostic_numeric_vector(y_validation)
  }
  counts <- lapply(list(num_trees, max_depth, min_samples_leaf, max_features, max_order,
                        max_marginal_evaluations), function(value) {
    if (!is.null(value)) preflight_count(value)
  })
  result <- .Call(r_n4m_fanova, x, y, feature_types, bounds, x_validation, y_validation,
                  counts, seed)
  if (is.null(result)) return(list(state = "unavailable", reason = "fanova_backend_not_compiled"))
  result$main_effects <- t(result$main_effects)
  result$pair_effects <- aperm(result$pair_effects, c(3, 2, 1))
  result$diagnostics <- as.list(stats::setNames(result$diagnostics, c(
    "fit_state", "observations", "features", "trees", "informative_trees",
    "marginal_evaluations", "mean_tree_variance", "remainder_fraction",
    "train_rmse", "validation_rmse", "validation_r2"
  )))
  result$state <- if (result$diagnostics$fit_state == 0) "ready" else "unavailable"
  result$domain_measure <- "uniform_product"
  result$uncertainty_kind <- "tree_dispersion_not_confidence"
  result
}
