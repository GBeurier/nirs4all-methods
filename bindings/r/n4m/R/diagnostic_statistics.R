# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

diagnostic_numeric_vector <- function(x) {
  if (!is.numeric(x) || !is.null(dim(x)) || is.object(x)) {
    stop("Expected a numeric vector", call. = FALSE)
  }
  as.double(x)
}

holm_adjust <- function(p_values) {
  .Call(r_n4m_holm_adjust, diagnostic_numeric_vector(p_values))
}

bh_adjust <- function(p_values) {
  .Call(r_n4m_bh_adjust, diagnostic_numeric_vector(p_values))
}

adjusted_rand_index <- function(labels_a, labels_b) {
  .Call(r_n4m_adjusted_rand_index, diagnostic_numeric_vector(labels_a),
        diagnostic_numeric_vector(labels_b))
}

cluster_jaccard_matrix <- function(labels_a, labels_b, n_clusters_a, n_clusters_b) {
  count <- function(x) {
    if (!is.numeric(x) || is.complex(x) || length(x) != 1L || !is.finite(x) ||
        x < 0 || x > .Machine$integer.max || x != floor(x)) {
      stop("Cluster counts must be nonnegative integers", call. = FALSE)
    }
    as.integer(x)
  }
  .Call(r_n4m_cluster_jaccard_matrix, diagnostic_numeric_vector(labels_a),
        diagnostic_numeric_vector(labels_b), count(n_clusters_a), count(n_clusters_b))
}

linear_sum_assignment <- function(cost, maximize = FALSE) {
  if (!is.matrix(cost) || !is.numeric(cost) || is.complex(cost) || !is.logical(maximize) ||
      length(maximize) != 1L || is.na(maximize)) {
    stop("Expected a numeric cost matrix and a logical maximize flag", call. = FALSE)
  }
  storage.mode(cost) <- "double"
  .Call(r_n4m_linear_sum_assignment, cost, maximize)
}

group_means <- function(x, groups, n_groups) {
  if (!is.matrix(x) || !is.numeric(x) || is.complex(x) ||
      !is.numeric(n_groups) || is.complex(n_groups) || length(n_groups) != 1L ||
      !is.finite(n_groups) || n_groups < 1 || n_groups > nrow(x) ||
      n_groups != floor(n_groups)) {
    stop("Expected a numeric matrix and a valid group count", call. = FALSE)
  }
  storage.mode(x) <- "double"
  .Call(r_n4m_group_means, x, diagnostic_numeric_vector(groups), as.integer(n_groups))
}

regression_scores <- function(actual, forecast) {
  .Call(r_n4m_regression_scores, diagnostic_numeric_vector(actual),
        diagnostic_numeric_vector(forecast))
}

correlation_test <- function(x, y, method = "pearson", permutations = 0L, seed = 0L) {
  method_id <- match(method, c("pearson", "spearman"))
  if (length(method_id) != 1L || is.na(method_id) ||
      !is.numeric(permutations) || is.complex(permutations) || length(permutations) != 1L ||
      !is.finite(permutations) || permutations < 0 || permutations > 1000000 ||
      permutations != floor(permutations)) {
    stop("Expected pearson or spearman and an integral permutation count", call. = FALSE)
  }
  if (is.object(seed)) stop("Expected a numeric seed or decimal string", call. = FALSE)
  .Call(r_n4m_correlation_test, diagnostic_numeric_vector(x), diagnostic_numeric_vector(y),
        method_id - 1L, as.integer(permutations), seed)
}

factor_association_exact <- function(factor_codes, target, categorical = FALSE,
                                     max_arrangements = 10000000L) {
  if (!is.logical(categorical) || length(categorical) != 1L || is.na(categorical) ||
      !is.numeric(max_arrangements) || is.complex(max_arrangements) ||
      length(max_arrangements) != 1L || !is.finite(max_arrangements) ||
      max_arrangements < 1 || max_arrangements > 10000000 ||
      max_arrangements != trunc(max_arrangements)) {
    stop("Expected a logical categorical flag and an integral arrangement limit", call. = FALSE)
  }
  .Call(r_n4m_factor_association_exact, diagnostic_numeric_vector(factor_codes),
        diagnostic_numeric_vector(target), categorical, as.integer(max_arrangements))
}

normalize_loss <- function(values, baselines) {
  .Call(r_n4m_normalize_loss, diagnostic_numeric_vector(values),
        diagnostic_numeric_vector(baselines))
}

energy_distance <- function(x, groups, n_groups, permutations = 0L, seed = 0L) {
  if (!is.matrix(x) || !is.numeric(x) ||
      !is.numeric(n_groups) || length(n_groups) != 1L || !is.finite(n_groups) ||
      n_groups < 2 || n_groups > nrow(x) || n_groups != trunc(n_groups) ||
      !is.numeric(permutations) || length(permutations) != 1L || !is.finite(permutations) ||
      permutations < 0 || permutations > 1000000 || permutations != trunc(permutations)) {
    stop("Expected a numeric matrix, integral group count and permutation count", call. = FALSE)
  }
  if (is.object(seed)) stop("Expected a numeric seed or decimal string", call. = FALSE)
  storage.mode(x) <- "double"
  .Call(r_n4m_energy_distance, x, diagnostic_numeric_vector(groups),
        as.integer(n_groups), as.integer(permutations), seed)
}

linear_shap <- function(x, coefficients, reference, intercept = NULL,
                        feature_group = NULL,
                        n_groups = if (is.null(feature_group)) ncol(x) else max(feature_group) + 1) {
  if (!is.matrix(x) || !is.numeric(x) || !is.matrix(coefficients) || !is.numeric(coefficients) ||
      !is.numeric(n_groups) || length(n_groups) != 1L || !is.finite(n_groups) ||
      n_groups < 1 || n_groups > ncol(x) || n_groups != trunc(n_groups)) {
    stop("Expected numeric input and coefficient matrices and a valid group count", call. = FALSE)
  }
  storage.mode(x) <- "double"
  storage.mode(coefficients) <- "double"
  result <- .Call(r_n4m_linear_shap, x, coefficients, diagnostic_numeric_vector(reference),
                  if (is.null(intercept)) NULL else diagnostic_numeric_vector(intercept),
                  if (is.null(feature_group)) NULL else diagnostic_numeric_vector(feature_group),
                  as.integer(n_groups))
  result$attributions <- aperm(result$attributions, c(3, 2, 1))
  result$expected <- t(result$expected)
  result$predictions <- t(result$predictions)
  result
}

pca_monitor <- function(reference, monitored, max_components, n_folds, alpha = 0.05) {
  count <- function(value) {
    is.numeric(value) && length(value) == 1L && is.finite(value) &&
      value >= 1 && value <= .Machine$integer.max && value == trunc(value)
  }
  if (!is.matrix(reference) || !is.numeric(reference) ||
      !is.matrix(monitored) || !is.numeric(monitored) ||
      !count(max_components) || !count(n_folds) ||
      !is.numeric(alpha) || length(alpha) != 1L || !is.finite(alpha)) {
    stop("Expected numeric matrices, component and fold counts and an alpha level", call. = FALSE)
  }
  storage.mode(reference) <- "double"
  storage.mode(monitored) <- "double"
  .Call(r_n4m_pca_monitor, reference, monitored, as.integer(max_components), as.integer(n_folds),
        as.double(alpha))
}

permdisp <- function(x, groups, permutations = 0L, seed = 0L) {
  if (!is.matrix(x) || !is.numeric(x) ||
      !is.numeric(permutations) || length(permutations) != 1L || !is.finite(permutations) ||
      permutations < 0 || permutations > 1000000 || permutations != trunc(permutations)) {
    stop("Expected a numeric matrix and an integral permutation count", call. = FALSE)
  }
  if (is.object(seed)) stop("Expected a numeric seed or decimal string", call. = FALSE)
  storage.mode(x) <- "double"
  .Call(r_n4m_permdisp, x, diagnostic_numeric_vector(groups), as.integer(permutations), seed)
}

permanova <- function(x, groups, strata = NULL, conditions = NULL,
                      permutations = 0L, seed = 0L) {
  if (!is.matrix(x) || !is.numeric(x) ||
      !is.numeric(permutations) || length(permutations) != 1L || !is.finite(permutations) ||
      permutations < 0 || permutations > 1000000 || permutations != trunc(permutations)) {
    stop("Expected a numeric matrix and an integral permutation count", call. = FALSE)
  }
  if (is.object(seed)) stop("Expected a numeric seed or decimal string", call. = FALSE)
  if (!is.null(conditions)) {
    if (!is.null(strata) || !is.matrix(conditions) || !is.numeric(conditions) ||
        nrow(conditions) != nrow(x)) {
      stop("Supply either strata or a numeric condition matrix with one row per observation", call. = FALSE)
    }
    extra <- as.double(t(conditions))
    factors <- ncol(conditions)
    dimensions <- "reduced_rank"
  } else {
    extra <- if (is.null(strata)) NULL else diagnostic_numeric_vector(strata)
    factors <- -1L
    dimensions <- c("n_term_levels", "n_strata")
  }
  storage.mode(x) <- "double"
  values <- .Call(r_n4m_permanova, x, diagnostic_numeric_vector(groups), extra, factors,
                  as.integer(permutations), seed)
  fields <- c("ss_total", "ss_covariates", "ss_term", "ss_residual", "r_squared",
              "partial_r_squared", "pseudo_f", "df_term", "df_residual", dimensions,
              "log10_permutation_bound", "p_value", "resolution_ratio", "numerically_unresolved",
              "exceedances", "permutations_executed", "ss_exponent")
  result <- as.list(setNames(values, fields))
  result$numerically_unresolved <- as.logical(result$numerically_unresolved)
  result
}

hdbscan <- function(x, min_cluster_size, min_samples, selection = c("eom", "leaf"),
                    allow_single_cluster = FALSE) {
  count <- function(value, minimum) {
    is.numeric(value) && !is.complex(value) && length(value) == 1L &&
      is.finite(value) && value >= minimum && value <= 2^53 && value == floor(value)
  }
  if (!is.matrix(x) || !is.numeric(x) || is.complex(x) ||
      !count(min_cluster_size, 2) || !count(min_samples, 1) || min_samples > nrow(x) ||
      !is.logical(allow_single_cluster) || length(allow_single_cluster) != 1L || is.na(allow_single_cluster)) {
    stop("Expected a real observation matrix and valid HDBSCAN options", call. = FALSE)
  }
  selection <- match.arg(selection)
  storage.mode(x) <- "double"
  result <- .Call(r_n4m_hdbscan, x, as.double(min_cluster_size), as.double(min_samples),
                  selection == "leaf", allow_single_cluster)
  clusters <- seq_len(result$counts[1L])
  nodes <- seq_len(result$counts[2L])
  tree <- lapply(result[5:10], function(field) field[nodes])
  names(tree) <- sub("^tree_", "", names(tree))
  list(labels = result$labels, membership = result$membership,
       outlier_scores = result$outlier_scores, persistence = result$persistence[clusters],
       tree = tree)
}

variance_components <- function(x, groups, clusters = NULL, valid_mask = NULL,
                                confidence = 0.95, bootstrap_draws = 0L, seed = 0) {
  if (!is.matrix(x) || !is.numeric(x) || is.complex(x) ||
      !is.numeric(confidence) || is.complex(confidence) || length(confidence) != 1L ||
      !is.numeric(bootstrap_draws) || is.complex(bootstrap_draws) || length(bootstrap_draws) != 1L ||
      !is.finite(bootstrap_draws) || bootstrap_draws < 0 ||
      bootstrap_draws > .Machine$integer.max || bootstrap_draws != floor(bootstrap_draws)) {
    stop("Expected a real observation matrix, confidence level and integral draw count", call. = FALSE)
  }
  if (!is.null(valid_mask)) {
    if (!is.logical(valid_mask) || !identical(dim(valid_mask), dim(x)) || anyNA(valid_mask)) {
      stop("Expected a logical validity mask with the same shape as x", call. = FALSE)
    }
    valid_mask <- as.raw(t(valid_mask))
  }
  storage.mode(x) <- "double"
  result <- .Call(r_n4m_variance_components, x, diagnostic_numeric_vector(groups),
                  if (is.null(clusters)) NULL else diagnostic_numeric_vector(clusters),
                  valid_mask, as.double(confidence), as.integer(bootstrap_draws), seed)
  result$estimates <- t(result$estimates)
  result$bounds <- t(result$bounds)
  result
}
