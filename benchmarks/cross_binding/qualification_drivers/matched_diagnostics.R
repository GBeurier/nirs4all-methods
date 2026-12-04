# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Matched diagnostic host route through the public n4m R API.
#
# Reads the host case file written by run_matched_diagnostic_hosts.py, calls the
# exported n4m functions and prints each result as binary64 bit patterns. Labels
# are passed the way an R caller holds them: as R numeric (binary64) values
# parsed from their decimal form. The script contains no numerical code.
suppressPackageStartupMessages(library(n4m))

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
spec <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)

hex_double <- function(values) {
  vapply(values, function(text) {
    bytes <- strtoi(substring(text, seq(1L, 15L, 2L), seq(2L, 16L, 2L)), 16L)
    readBin(as.raw(bytes), "double", n = 1L, size = 8L, endian = "big")
  }, numeric(1L))
}
double_hex <- function(values) {
  vapply(as.double(values), function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), size = 8L, endian = "big"))),
          collapse = "")
  }, character(1L))
}
matrix_input <- function(x) {
  matrix(hex_double(x$data), nrow = x$rows, ncol = x$cols, byrow = TRUE)
}
decimal_labels <- function(values) as.numeric(unlist(values))
row_major <- function(m) as.vector(t(m))

run_case <- function(case) {
  switch(case$method,
    "diagnostics.adjusted_rand_index" = {
      score <- adjusted_rand_index(decimal_labels(case$labels_a_decimal),
                                   decimal_labels(case$labels_b_decimal))
      matrix(score, 1L, 1L)
    },
    "diagnostics.bh_adjust" = matrix(bh_adjust(matrix_input(case$x)[, 1L]), ncol = 1L),
    "diagnostics.holm_adjust" = matrix(holm_adjust(matrix_input(case$x)[, 1L]), ncol = 1L),
    "diagnostics.cluster_jaccard_matrix" = {
      result <- cluster_jaccard_matrix(decimal_labels(case$labels_a_decimal),
                                       decimal_labels(case$labels_b_decimal),
                                       case$clusters_a, case$clusters_b)
      scores <- result$jaccard
      scores[is.nan(scores)] <- -1
      values <- c(row_major(scores), row_major(result$intersections),
                  result$sizes_a, result$sizes_b)
      matrix(values, nrow = 1L)
    },
    "diagnostics.group_means" = {
      result <- group_means(matrix_input(case$x), decimal_labels(case$codes_decimal),
                            case$n_groups)
      cbind(result$means, result$counts)
    },
    "diagnostics.linear_sum_assignment" = {
      result <- linear_sum_assignment(matrix_input(case$x), isTRUE(case$maximize))
      # The R API returns one-based indices; the shared layout is zero-based.
      cbind(result$rows - 1, result$columns - 1)
    },
    "diagnostics.regression_scores" = {
      matrix(unname(regression_scores(matrix_input(case$x)[, 1L], hex_double(case$target))), nrow = 1L)
    },
    "diagnostics.factor_association_exact" = {
      matrix(unname(factor_association_exact(decimal_labels(case$groups_decimal), hex_double(case$target),
                                             isTRUE(case$categorical), case$max_arrangements)), nrow = 1L)
    },
    "diagnostics.correlation_test" = {
      matrix(unname(correlation_test(matrix_input(case$x)[, 1L], hex_double(case$target),
                                     case$correlation, case$permutations, case$seed_decimal)), nrow = 1L)
    },
    "model_selection.normalize_loss" = {
      matrix(normalize_loss(hex_double(case$values), hex_double(case$baselines)), ncol = 1L)
    },
    stop("No matched host profile for ", case$method)
  )
}

for (case in spec$cases) {
  result <- tryCatch(run_case(case), error = function(error) error)
  if (inherits(result, "error")) {
    cat("N4M_REFUSED\t", case$id, "\t", gsub("[\t\n]", " ", conditionMessage(result)), "\n", sep = "")
  } else {
    cat("N4M_MATCHED\t", case$id, "\t", nrow(result), "\t", ncol(result), "\t",
        paste(double_hex(row_major(result)), collapse = ","), "\n", sep = "")
  }
}
cat("N4M_MATCHED_RUNTIME\tr\t", getLoadedDLLs()[["n4m"]][["path"]], "\t",
    as.character(utils::packageVersion("n4m")), "\t", R.version.string, "\n", sep = "")
