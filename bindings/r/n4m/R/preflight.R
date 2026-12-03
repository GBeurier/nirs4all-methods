# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

preflight_pca <- function(x, components) {
  if (!is.matrix(x) || !is.numeric(x) || is.complex(x) ||
      !is.numeric(components) || is.complex(components) || length(components) != 1L ||
      !is.finite(components) || components != trunc(components) ||
      components < 1L || components > min(dim(x))) {
    stop("Expected a numeric matrix and a valid PCA component count", call. = FALSE)
  }
  storage.mode(x) <- "double"
  .Call(r_n4m_preflight_pca, x, as.integer(components))
}

preflight_summary <- function(values, valid_mask = NULL) {
  values <- diagnostic_numeric_vector(values)
  if (!is.null(valid_mask)) {
    if (!is.logical(valid_mask) || !is.null(dim(valid_mask)) ||
        length(valid_mask) != length(values) || anyNA(valid_mask)) {
      stop("Expected a logical mask matching the values", call. = FALSE)
    }
    valid_mask <- as.raw(valid_mask)
  }
  native <- .Call(r_n4m_preflight_summary, values, valid_mask)
  stats::setNames(native, c("count", "min", "max", "mean", "sd", "q25", "median", "q75"))
}

preflight_matrix <- function(x) {
  if (!is.matrix(x) || !is.numeric(x) || is.complex(x)) {
    stop("Expected a numeric observation matrix", call. = FALSE)
  }
  storage.mode(x) <- "double"
  x
}

preflight_mask <- function(mask, x) {
  if (is.null(mask)) return(NULL)
  if (!is.logical(mask) || !identical(dim(mask), dim(x)) || anyNA(mask)) {
    stop("Expected a logical mask matching the matrix", call. = FALSE)
  }
  as.raw(t(mask))
}

preflight_count <- function(value, min = 0L, max = .Machine$integer.max) {
  if (!is.numeric(value) || is.complex(value) || length(value) != 1L ||
      !is.finite(value) || value != trunc(value) || value < min || value > max) {
    stop("Expected an integer within the supported range", call. = FALSE)
  }
  as.integer(value)
}

preflight_repeatability <- function(x, groups, valid_mask = NULL) {
  x <- preflight_matrix(x)
  .Call(r_n4m_preflight_repeatability, x, diagnostic_numeric_vector(groups),
        preflight_mask(valid_mask, x))
}

preflight_noise_proxy <- function(x, window_length, polyorder, valid_mask = NULL) {
  x <- preflight_matrix(x)
  .Call(r_n4m_preflight_noise_proxy, x, preflight_mask(valid_mask, x),
        preflight_count(window_length), preflight_count(polyorder))
}

preflight_snv <- function(x, groups = NULL, n_groups = nrow(x)) {
  x <- preflight_matrix(x)
  if (!is.null(groups)) groups <- diagnostic_numeric_vector(groups)
  .Call(r_n4m_preflight_snv, x, groups, preflight_count(n_groups, 1L, nrow(x)))
}

preflight_nearest_neighbors <- function(query, reference, k, query_groups = NULL,
                                        reference_groups = NULL) {
  groups <- lapply(list(query_groups, reference_groups), function(value) {
    if (!is.null(value)) diagnostic_numeric_vector(value)
  })
  result <- .Call(r_n4m_preflight_neighbors, preflight_matrix(query),
                  preflight_matrix(reference), groups[[1L]], groups[[2L]], preflight_count(k, 1L))
  lapply(result, t)
}

preflight_local_contrast <- function(targets, neighbors, groups = NULL, categorical = FALSE) {
  neighbors <- preflight_matrix(neighbors)
  if (!is.logical(categorical) || length(categorical) != 1L || is.na(categorical)) {
    stop("Expected a single categorical flag", call. = FALSE)
  }
  if (!is.null(groups)) groups <- diagnostic_numeric_vector(groups)
  result <- .Call(r_n4m_preflight_contrast, diagnostic_numeric_vector(targets),
                  t(neighbors), groups, categorical)
  stats::setNames(result, c("contrast", "fraction_rows_with_neighbors",
                             "observed_same_class_fraction", "expected_same_class_fraction"))
}

preflight_tolerance_pairs <- function(query, tolerance, reference = NULL, max_pairs = 0L,
                                      query_groups = NULL, reference_groups = NULL) {
  if (!is.null(reference)) reference <- preflight_matrix(reference)
  if (!is.numeric(tolerance) || is.complex(tolerance) || length(tolerance) != 1L) {
    stop("Expected one real tolerance", call. = FALSE)
  }
  if (!is.null(query_groups)) query_groups <- diagnostic_numeric_vector(query_groups)
  if (!is.null(reference_groups)) reference_groups <- diagnostic_numeric_vector(reference_groups)
  result <- .Call(r_n4m_preflight_pairs, preflight_matrix(query), reference, query_groups,
                  reference_groups, as.double(tolerance), preflight_count(max_pairs))
  stored <- seq_len(min(max_pairs, result$total_pairs))
  result$pairs <- t(result$pairs[, stored, drop = FALSE])
  result$distances <- result$distances[stored]
  result
}

preflight_factor_association <- function(codes, targets, categorical = FALSE,
                                          permutations = 0L, seed = 0) {
  if (!is.logical(categorical) || length(categorical) != 1L || is.na(categorical)) {
    stop("Expected a single categorical flag", call. = FALSE)
  }
  result <- .Call(r_n4m_preflight_factor, diagnostic_numeric_vector(codes),
                  diagnostic_numeric_vector(targets), categorical,
                  preflight_count(permutations), seed)
  as.list(stats::setNames(result, c("effect_size", "statistic", "df1", "df2", "n_levels",
    "n_target_values", "log10_distinct_permutations", "p_value",
    "n_at_least_observed", "n_permutations_executed")))
}
