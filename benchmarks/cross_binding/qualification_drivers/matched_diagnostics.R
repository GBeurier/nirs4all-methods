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
    "diagnostics.energy_distance" = {
      r <- energy_distance(matrix_input(case$x), decimal_labels(case$codes_decimal), case$n_groups,
                           case$permutations, case$seed_decimal)
      matrix(c(row_major(r$energy), row_major(r$mean_distances), r$statistic,
               r$log10_permutation_bound, r$p_value, r$exceedances, r$permutations_executed), nrow = 1L)
    },
    "diagnostics.permdisp" = {
      r <- permdisp(matrix_input(case$x), decimal_labels(case$codes_decimal), case$permutations,
                    case$seed_decimal)
      # Distances are reported as value times 2^distance_exponent.
      scale <- 2^r$distance_exponent
      matrix(c(r$distances * scale, r$group_mean_distances * scale, r$f, r$df_between, r$df_within,
               length(r$group_mean_distances), r$log10_permutation_bound, r$p_value, r$exceedances,
               r$permutations_executed), nrow = 1L)
    },
    "diagnostics.permanova" = {
      x <- matrix_input(case$x)
      codes <- decimal_labels(case$codes_decimal)
      strata <- decimal_labels(case$strata_decimal)
      r <- switch(case$scheme,
        unrestricted = permanova(x, codes, permutations = case$permutations, seed = case$seed_decimal),
        stratified = permanova(x, codes, strata = strata, permutations = case$permutations,
                               seed = case$seed_decimal),
        freedman_lane = permanova(x, codes, conditions = matrix(strata, ncol = 1L),
                                  permutations = case$permutations, seed = case$seed_decimal))
      dims <- if (case$scheme == "freedman_lane") r[["reduced_rank"]] else
        c(r[["n_term_levels"]], r[["n_strata"]])
      # Sums of squares are reported as value times 2^ss_exponent.
      scale <- 2^r[["ss_exponent"]]
      ss <- c(r[["ss_total"]], r[["ss_covariates"]], r[["ss_term"]], r[["ss_residual"]]) * scale
      matrix(c(ss, r[["pseudo_f"]], r[["df_term"]], r[["df_residual"]], dims,
               r[["log10_permutation_bound"]], r[["p_value"]], r[["exceedances"]],
               r[["permutations_executed"]]), nrow = 1L)
    },
    "diagnostics.pca_monitor" = {
      r <- pca_monitor(matrix_input(case$x), matrix_input(case$monitored), case$max_components,
                       case$n_folds, hex_double(case$alpha))
      summary <- r$summary
      matrix(c(r$eigenvalues, r$reference_t2, r$reference_q, r$monitored_t2, r$monitored_q,
               summary[["t2_limit"]], summary[["q_limit"]], summary[["reference_variance"]],
               summary[["monitored_variance"]], summary[["centroid_distance"]], r$above_counts,
               r$undetermined_counts, r$effective_components), nrow = 1L)
    },
    "diagnostics.variance_components" = {
      # Default 0.95 confidence without bootstrap. Per feature: between, within, ICC and
      # the exact within-SD lower and upper bounds.
      r <- variance_components(matrix_input(case$x), decimal_labels(case$groups_decimal))
      cbind(r$estimates[, 1:3, drop = FALSE], r$bounds[, 1:2, drop = FALSE])
    },
    "diagnostics.explain.linear_shap" = {
      groups <- decimal_labels(case$feature_group_decimal)
      r <- if (length(groups)) {
        linear_shap(matrix_input(case$x), matrix_input(case$coefficients), hex_double(case$reference),
                    hex_double(case$intercept), groups, case$n_groups)
      } else {
        linear_shap(matrix_input(case$x), matrix_input(case$coefficients), hex_double(case$reference),
                    hex_double(case$intercept))
      }
      # Attributions are rows x groups x outputs; flatten as [row][group][output].
      matrix(c(as.vector(aperm(r$attributions, c(3L, 2L, 1L))), row_major(r$expected),
               row_major(r$predictions)), nrow = 1L)
    },
    "model_selection.ranking" = {
      # Average rank over complete blocks: mean rank per candidate, Friedman statistic and p-value.
      x <- matrix_input(case$x)
      r <- rank_scores(x, matrix(1L, nrow(x), ncol(x)))
      matrix(unname(c(r$candidates[, "mean_rank"], r$summary[["friedman_statistic"]],
                      r$summary[["friedman_p_value"]])), nrow = 1L)
    },
    "model_selection.relative_gain" = {
      x <- matrix_input(case$x)  # columns: baseline loss, candidate loss, sampling variance
      matrix(unlist(paired_relative_gain(x[, 1L], x[, 2L], rep(1, nrow(x)), x[, 3L]), use.names = FALSE),
             nrow = 1L)
    },
    "filters.composite" = {
      filters <- list(
        list(kind = "leverage", absolute_threshold = hex_double(case$absolute_threshold)),
        list(kind = "quality", max_nan_ratio = hex_double(case$max_nan_ratio),
             max_zero_ratio = hex_double(case$max_zero_ratio), min_variance = hex_double(case$min_variance),
             max_value = hex_double(case$max_value), min_value = hex_double(case$min_value)))
      r <- composite_filter(matrix_input(case$x), matrix_input(case$x_eval), filters, case$mode)
      stopifnot(r$n_samples == length(r$keep), r$n_kept == sum(r$keep))
      matrix(as.double(r$keep), ncol = 1L)
    },
    "preprocessing.feature_selection.spectral_encoding" = {
      encoder <- if (case$kind == 0L) {
        stopifnot(case$max_iter == 60L, hex_double(case$tol) == 0.001)  # lvse_fit fixes both
        lvse_fit(matrix_input(case$x), width = case$width, rank = case$rank)
      } else {
        stopifnot(case$width == 64L)  # gcu_fit fixes the width
        gcu_fit(matrix_input(case$x), rank = case$rank, max_iter = case$max_iter, tol = hex_double(case$tol))
      }
      spectral_transform(encoder, matrix_input(case$x_eval))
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
