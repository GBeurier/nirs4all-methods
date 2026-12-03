# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

tree_shap <- function(x, ensemble, feature_group = NULL,
                      n_groups = if (is.null(feature_group)) ncol(x) else max(feature_group) + 1) {
  x <- preflight_matrix(x)
  if (!is.list(ensemble)) stop("Expected a flat tree ensemble list", call. = FALSE)
  get <- function(name) ensemble[[name]]
  value <- preflight_matrix(get("value"))
  default_left <- get("default_left")
  if (!is.null(default_left)) {
    if (!is.logical(default_left) || !is.null(dim(default_left)) || anyNA(default_left)) {
      stop("Expected one logical default branch per node", call. = FALSE)
    }
    default_left <- as.raw(default_left)
  }
  bias <- get("base_offset")
  if (!is.null(bias)) bias <- diagnostic_numeric_vector(bias)
  decision <- get("decision_type")
  if (is.null(decision)) decision <- 0L
  scale <- get("tree_scale")
  if (is.null(scale)) scale <- 1
  if (!is.numeric(scale) || is.complex(scale) || length(scale) != 1L || !is.finite(scale)) {
    stop("Expected a finite real tree scale", call. = FALSE)
  }
  tree <- list(diagnostic_numeric_vector(get("tree_offsets")),
    diagnostic_numeric_vector(get("feature")), diagnostic_numeric_vector(get("threshold")),
    diagnostic_numeric_vector(get("left")), diagnostic_numeric_vector(get("right")),
    diagnostic_numeric_vector(get("cover")), t(value), default_left, bias,
    preflight_count(decision, 0L, 1L), as.double(scale))
  if (!is.null(feature_group)) feature_group <- diagnostic_numeric_vector(feature_group)
  result <- .Call(r_n4m_tree_shap, x, tree, feature_group, preflight_count(n_groups, 1L, ncol(x)))
  result$attributions <- aperm(result$attributions, c(3, 2, 1))
  result$expected <- t(result$expected)
  result$predictions <- t(result$predictions)
  result
}
