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
