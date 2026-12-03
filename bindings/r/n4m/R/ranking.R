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

rank_scores <- function(scores, present, method = 0L, higher_is_better = FALSE) {
  if (!is.matrix(scores) || !is.numeric(scores) || is.complex(scores) || !length(scores)) {
    stop("scores must be a nonempty real numeric matrix", call. = FALSE)
  }
  if (!identical(dim(present), dim(scores)) || !(is.logical(present) || is.numeric(present)) ||
      is.complex(present) || !all(present %in% c(0, 1))) {
    stop("present must be a matching zero-or-one matrix", call. = FALSE)
  }
  if (!is.numeric(method) || is.complex(method) || length(method) != 1L ||
      !method %in% 0:4 || !is.logical(higher_is_better) ||
      length(higher_is_better) != 1L || is.na(higher_is_better)) {
    stop("Invalid ranking method or score direction", call. = FALSE)
  }
  storage.mode(scores) <- "double"
  result <- .Call(r_n4m_rank_scores, scores, as.raw(t(present)), as.integer(method), higher_is_better)
  candidates <- matrix(result[[1L]], ncol = 10L, byrow = TRUE)
  colnames(candidates) <- c(
    "score", "posterior_sd", "mean_rank", "observations", "matches", "connected_component",
    "wins", "ties", "losses", "global_rank"
  )
  summary <- result[[2L]]
  names(summary) <- c(
    "blocks", "complete_blocks", "pair_count", "components", "friedman_statistic",
    "friedman_degrees_of_freedom", "converged", "iterations", "friedman_p_value"
  )
  list(candidates = candidates, summary = summary)
}
