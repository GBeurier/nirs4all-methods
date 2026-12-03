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
