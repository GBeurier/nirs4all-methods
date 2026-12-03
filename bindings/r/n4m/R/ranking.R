# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

paired_relative_gain <- function(baseline, candidate, present, variances = NULL) {
  check_vector <- function(value, name) {
    if (!is.numeric(value) || is.complex(value) || !is.null(dim(value))) {
      stop(name, " must be a numeric vector", call. = FALSE)
    }
    as.double(value)
  }
  if (!(is.logical(present) || is.numeric(present)) || is.complex(present) ||
      !is.null(dim(present)) || !all(present %in% c(0, 1))) {
    stop("present must be a vector of zeroes and ones", call. = FALSE)
  }
  values <- .Call(
    r_n4m_paired_relative_gain,
    check_vector(baseline, "baseline"),
    check_vector(candidate, "candidate"),
    as.raw(present),
    if (is.null(variances)) NULL else check_vector(variances, "variances")
  )
  names(values) <- c(
    "n", "mean_gain", "sample_sd", "pooled_gain", "standard_error",
    "tau_squared", "q", "i_squared"
  )
  as.list(values)
}
