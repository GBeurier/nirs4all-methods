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
