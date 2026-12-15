library(n4m)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
fixture <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = FALSE, simplifyMatrix = FALSE)

ari_errors <- vapply(fixture$partitions, function(partition) {
  actual <- adjusted_rand_index(partition$a, partition$b)
  expected <- as.double(partition$adjusted_rand)
  stopifnot(identical(actual, expected))
  abs(actual - expected)
}, numeric(1L))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.adjusted_rand_index %.17g\n", max(ari_errors)))
stopifnot(is.nan(adjusted_rand_index(numeric(), numeric())),
          is.nan(adjusted_rand_index(c(1L, 1L), c(-1L, -1L))),
          inherits(try(adjusted_rand_index(c(1, 2.5), 1:2), silent = TRUE), "try-error"),
          inherits(try(adjusted_rand_index(c(1, NA_real_), 1:2), silent = TRUE), "try-error"))
cat("N4M_DIAGNOSTIC_PASS diagnostics.adjusted_rand_index\n")

minimum <- .Machine$double.xmin
expected <- list(bh_adjust = fixture$bh_adjusted, holm_adjust = fixture$holm_adjusted)
methods <- list(bh_adjust = "BH", holm_adjust = "holm")
for (name in names(methods)) {
  adjust <- getExportedValue("n4m", name)
  p <- fixture$p_values
  actual <- adjust(p)
  max_error <- max(abs(actual - expected[[name]]))
  stopifnot(max_error <= 1e-14,
            max(abs(actual - stats::p.adjust(p, method = methods[[name]]))) <= 1e-14,
            identical(adjust(c(minimum, 1)), c(2 * minimum, 1)),
            inherits(try(adjust(c(0, minimum / 2)), silent = TRUE), "try-error"),
            inherits(try(adjust(c(0, 1.1)), silent = TRUE), "try-error"))
  cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.%s %.17g\n", name, max_error))
  cat("N4M_DIAGNOSTIC_PASS diagnostics.", name, "\n", sep = "")
}

matrix_rows <- function(rows) do.call(rbind, rows)
overlap <- fixture$cluster_overlap
actual <- cluster_jaccard_matrix(overlap$labels_a, overlap$labels_b,
                                 length(overlap$sizes_a), length(overlap$sizes_b))
defined <- matrix_rows(overlap$defined)
stopifnot(identical(is.nan(actual$jaccard), !defined),
          all(actual$intersections == matrix_rows(overlap$intersections)),
          all(actual$sizes_a == overlap$sizes_a), all(actual$sizes_b == overlap$sizes_b))
max_error <- max(abs(actual$jaccard[defined] - matrix_rows(overlap$jaccard)[defined]))
stopifnot(max_error < 1e-14,
          inherits(try(cluster_jaccard_matrix(3, 0, 3, 4), silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.cluster_jaccard_matrix %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.cluster_jaccard_matrix\n")

assignment <- fixture$assignment
cost <- matrix_rows(assignment$cost)
max_error <- 0
for (maximize in c(FALSE, TRUE)) {
  actual <- linear_sum_assignment(cost, maximize)
  columns <- if (maximize) assignment$max_columns else assignment$min_columns
  stopifnot(length(actual$rows) == length(assignment$rows),
            length(actual$columns) == length(columns))
  max_error <- max(max_error, abs(actual$rows - 1L - assignment$rows),
                   abs(actual$columns - 1L - columns))
}
stopifnot(max_error == 0,
          inherits(try(linear_sum_assignment(rbind(c(Inf, Inf), c(0, 1))), silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.linear_sum_assignment %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.linear_sum_assignment\n")

groups <- fixture$group_means
actual <- group_means(matrix_rows(groups$x), groups$groups, length(groups$counts))
stopifnot(identical(dim(actual$means), dim(matrix_rows(groups$means))),
          all(actual$counts == groups$counts))
max_error <- max(abs(actual$means - matrix_rows(groups$means)))
stopifnot(max_error < 1e-14,
          inherits(try(group_means(matrix_rows(groups$x), groups$groups, 4L), silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.group_means %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.group_means\n")

scores <- fixture$regression_scores
actual <- regression_scores(scores$actual, scores$forecast)
max_error <- max(abs(actual - scores$expected))
large <- 2 ^ scores$scaled_forecast_exponent
scaled <- regression_scores(c(0, 2 ^ scores$scaled_y_exponent), c(large, large))
stopifnot(max_error <= 1e-14,
          all(scaled[c("r2_significand", "r2_exponent")] == scores$scaled_r2),
          regression_scores(c(1, 1), c(2, 2))[["r2_significand"]] == 0,
          regression_scores(c(1, 1), c(1, 1))[["r2_significand"]] == 1)
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.regression_scores %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.regression_scores\n")

correlation <- fixture$correlation_test
max_error <- 0
for (case in correlation$cases) {
  seed <- if (case$seed == "193") 193 else case$seed
  actual <- correlation_test(correlation$x, correlation$y, case$method, correlation$draws, seed)
  expected <- c(case$coefficient, correlation$distinct_x, correlation$distinct_y,
                correlation$log10_distinct_permutations,
                (1 + case$exceedances) / (1 + correlation$draws),
                case$exceedances, correlation$draws)
  max_error <- max(max_error, abs(actual - expected))
}
stopifnot(max_error <= 1e-14)
constant <- correlation_test(rep(1, length(correlation$x)), correlation$y, "spearman",
                             correlation$draws, "18446744073709551615")
stopifnot(is.nan(constant[["coefficient"]]), is.nan(constant[["p_value"]]),
          constant[["permutations_executed"]] == 0)
for (seed in list(2^53, "18446744073709551616", -1, "1.5")) {
  stopifnot(inherits(try(correlation_test(correlation$x, correlation$y, seed = seed),
                         silent = TRUE), "try-error"))
}
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.correlation_test %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.correlation_test\n")

factor_fixture <- fixture$factor_association_exact
max_error <- 0
for (case in factor_fixture$cases) {
  actual <- factor_association_exact(factor_fixture$groups, case$target, case$categorical, 6L)
  max_error <- max(max_error, abs(actual - case$expected))
  refused <- tryCatch(factor_association_exact(factor_fixture$groups, case$target, case$categorical, 5L),
                     error = conditionMessage)
  stopifnot(is.character(refused), grepl("unsupported", refused, ignore.case = TRUE))
}
stopifnot(max_error <= 1e-14)
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.factor_association_exact %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.factor_association_exact\n")

losses <- fixture$normalize_loss
actual <- normalize_loss(losses$losses, losses$baselines)
stopifnot(all(actual == losses$expected),
          inherits(try(normalize_loss(1, 0), silent = TRUE), "try-error"),
          inherits(try(normalize_loss(1e308, 1e-308), silent = TRUE), "try-error"))
max_error <- max(abs(actual - losses$expected))
cat(sprintf("N4M_DIAGNOSTIC_DELTA model_selection.normalize_loss %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS model_selection.normalize_loss\n")

energy <- fixture$energy_distance
actual <- energy_distance(matrix_rows(energy$x), energy$groups, 2L, energy$draws, energy$seed)
max_error <- max(abs(actual$energy - matrix_rows(energy$energy)),
                 abs(actual$mean_distances - matrix_rows(energy$mean_distances)),
                 abs(actual$statistic - energy$statistic),
                 abs(actual$log10_permutation_bound - energy$log10_permutation_bound),
                 abs(actual$p_value - energy$p_value))
stopifnot(max_error <= 1e-14, actual$conservative_p_value == energy$p_value,
          all(actual$energy_bounds >= 0), actual$statistic_bound >= 0,
          all(c(actual$exceedances, actual$permutations_executed, actual$undecidable) == energy$counts),
          inherits(try(energy_distance(matrix(c(1, 2^33)), 0:1, 2), silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.energy_distance %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.energy_distance\n")

linear <- fixture$linear_shap
x <- matrix_rows(linear$x)
coefficients <- matrix_rows(linear$coefficients)
actual <- linear_shap(x, coefficients, linear$reference, linear$intercept, linear$groups)
expected_attributions <- array(0, c(nrow(x), 2L, ncol(coefficients)))
for (row in seq_len(nrow(x))) expected_attributions[row, , ] <- matrix_rows(linear$attributions[[row]])
stopifnot(identical(dim(actual$attributions), dim(expected_attributions)))
max_error <- max(abs(actual$attributions - expected_attributions),
                 abs(actual$expected - matrix_rows(linear$expected)),
                 abs(actual$predictions - matrix_rows(linear$predictions)))
stopifnot(max_error == 0,
          inherits(try(linear_shap(x, coefficients, linear$reference, linear$intercept, c(0, 0, 2)),
                       silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.explain.linear_shap %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.explain.linear_shap\n")

pca <- fixture$pca_monitor
reference <- matrix_rows(pca$reference)
monitored <- matrix_rows(pca$monitored)
actual <- pca_monitor(reference, monitored, pca$max_components, pca$folds, pca$alpha)
stopifnot(actual$effective_components == pca$effective_components,
          all(actual$above_counts == pca$above_counts),
          all(actual$undetermined_counts == pca$undetermined_counts))
fields <- c("eigenvalues", "reference_t2", "reference_q", "monitored_t2", "monitored_q", "summary")
max_error <- 0
for (field in fields) {
  stopifnot(length(actual[[field]]) == length(pca[[field]]))
  max_error <- max(max_error, abs(actual[[field]] - pca[[field]]))
}
stopifnot(max_error <= 1e-14,
          inherits(try(pca_monitor(reference, monitored, 1L, 1L), silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.pca_monitor %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.pca_monitor\n")

dispersion <- fixture$permdisp
actual <- permdisp(matrix_rows(dispersion$x), dispersion$groups, dispersion$draws, dispersion$seed)
stopifnot(all(c(actual$df_between, actual$df_within) == dispersion$df),
          actual$exceedances == dispersion$exceedances, actual$permutations_executed == dispersion$draws,
          actual$distance_exponent == 0, !actual$numerically_unresolved, actual$resolution_ratio >= 0,
          inherits(try(permdisp(matrix(c(1, 2^33)), 0:1), silent = TRUE), "try-error"))
values <- c(actual$distances, actual$group_mean_distances, actual$f, actual$log10_permutation_bound, actual$p_value)
expected <- c(dispersion$distances, dispersion$means, dispersion$f,
              dispersion$log10_permutation_bound, dispersion$p_value)
stopifnot(length(values) == length(expected))
max_error <- max(abs(values - expected))
stopifnot(max_error <= 1e-14)
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.permdisp %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.permdisp\n")

manova <- fixture$permanova
x <- matrix_rows(manova$x)
conditions <- matrix_rows(manova$conditions)
within <- permanova(x, manova$groups, strata = manova$strata, permutations = manova$draws, seed = manova$seed)
residual <- permanova(x, manova$groups, conditions = conditions, permutations = manova$draws, seed = manova$seed)
stopifnot(all(c(within$n_term_levels, within$n_strata, residual$reduced_rank) == 2L))
fields <- c("ss_total", "ss_covariates", "ss_term", "ss_residual", "r_squared",
            "partial_r_squared", "pseudo_f", "log10_permutation_bound", "p_value")
max_error <- 0
for (mode in c("stratified", "freedman_lane")) {
  result <- if (mode == "stratified") within else residual
  expected <- manova[[mode]]
  stopifnot(all(c(result$df_term, result$df_residual) == manova$df),
            result$exceedances == expected$exceedances, result$permutations_executed == manova$draws,
            result$ss_exponent == 0, !result$numerically_unresolved, result$resolution_ratio >= 0)
  wanted <- c(manova$summary, expected$log10_bound, expected$p_value)
  max_error <- max(max_error, abs(unlist(result[fields]) - wanted))
}
stopifnot(max_error <= 1e-14,
          inherits(try(permanova(x, manova$groups, manova$strata, conditions), silent = TRUE), "try-error"))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.permanova %.17g\n", max_error))
cat("N4M_DIAGNOSTIC_PASS diagnostics.permanova\n")
