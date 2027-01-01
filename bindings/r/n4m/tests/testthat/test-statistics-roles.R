# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Statistics, clustering and assignment procedure roles through the R host:
# every role must give, bit for bit, the outputs of the dedicated R function of
# the same kernel, and refuse unused or missing inputs and kernel-domain
# violations.

grid <- function(rows, cols, salt = 0) {
  i <- (seq_len(rows) - 1) + salt
  j <- (seq_len(cols) - 1) + 3 * salt
  outer(i, j, function(a, b) 0.5 + ((a * 7919 + b * 104729 + 13 + a * b * 31) %% 1000) / 1000)
}

# Exact equality of the values; n4m_run() returns int32 and int64 vectors as doubles.
same <- function(actual, expected) {
  expect_equal(as.vector(actual), as.vector(expected), tolerance = 0)
}

test_that("adjustments follow the dedicated functions", {
  p <- c(0.01, 0.04, 0.03, 0.2, 0, 1, 0.5, 0.04)
  same(n4m_run(n4m_bh_adjust(), matrix(p, ncol = 1))$adjusted, n4m:::bh_adjust(p))
  same(n4m_run(n4m_holm_adjust(), matrix(p, ncol = 1))$adjusted, n4m:::holm_adjust(p))
  for (bad in c(1.5, -0.1, NaN, 1e-310)) {
    q <- p
    q[3] <- bad
    expect_error(n4m_run(n4m_bh_adjust(), matrix(q, ncol = 1)))
  }
  expect_error(n4m_run(n4m_bh_adjust(), matrix(p, ncol = 1), p), "not used")
  expect_error(n4m_run(n4m_holm_adjust(), grid(8, 2)))
})

test_that("regression scores and the correlation test keep every kernel output", {
  y <- as.vector(grid(17, 1, 2))
  pred <- as.vector(grid(17, 1, 5))
  scores <- n4m_run(n4m_regression_scores(), matrix(pred, ncol = 1), y)
  expect_setequal(names(scores), c("rmse", "mae", "r2_significand", "r2_exponent"))
  dedicated <- n4m:::regression_scores(y, pred)
  for (key in names(dedicated)) same(scores[[key]], dedicated[[key]])
  expect_error(n4m_run(n4m_regression_scores(), matrix(pred, ncol = 1)), "y")
  for (scale in c(1e-200, 3.2e-162, 1e200, 16 * .Machine$double.xmin * .Machine$double.eps)) {
    expected <- c(0, scale)
    predicted <- matrix(0, nrow = 2)
    scaled <- n4m_run(n4m_regression_scores(), predicted, expected)
    same(scaled$r2_significand, -1)
    same(scaled$r2_exponent, 0)
    same(scaled$mae, scale / 2)
    same(n4m_run(n4m_regression_metrics(), predicted, expected)$r2, -1)
  }

  x <- as.vector(grid(14, 1, 1))
  z <- as.vector(grid(14, 1, 9))
  test <- n4m_run(
    n4m_correlation_test(method = "spearman", n_permutations = 199L, seed = 11L),
    matrix(x, ncol = 1), z
  )
  dedicated <- n4m:::correlation_test(x, z, "spearman", 199L, 11L)
  for (key in names(dedicated)) same(test[[key]], dedicated[[key]])
  expect_identical(test$permutations_executed, 199)
  expect_error(n4m_run(n4m_correlation_test(method = "kendall"), matrix(x, ncol = 1), z))
})

test_that("exact association and partitions follow the dedicated functions", {
  factor <- c(-2147483647, -2147483647, -2147483647, 5, 5, 5, 2147483647, 2147483647, 2147483647)
  target <- c(1, 2.5, 0.5, 3, 2, 4, 1.5, 3.5, 0.25)
  got <- n4m_run(n4m_factor_association_exact(), grid(9, 2), target, labels = factor)
  dedicated <- n4m:::factor_association_exact(factor, target, FALSE, 1000000L)
  same(got$arrangements, dedicated[["arrangements"]])
  same(got$p_value, dedicated[["p_value"]])
  same(got$min_p_value, dedicated[["minimum_p_value"]])
  same(got$max_statistic, dedicated[["maximum_statistic"]])
  expect_error(
    n4m_run(n4m_factor_association_exact(max_arrangements = 100L), grid(9, 2), target,
            labels = factor),
    "arrangements"
  )

  a <- c(0, 0, 1, 1, 2, 2, -1, 0, 1)
  b <- c(0, 1, 1, 1, 0, -1, 0, 0, 1)
  same(n4m_run(n4m_adjusted_rand_index(), grid(9, 1), labels = a, groups = b)$ari,
       n4m:::adjusted_rand_index(a, b))
  expect_error(n4m_run(n4m_adjusted_rand_index(), grid(9, 1), labels = a), "groups")
  overlap <- n4m_run(n4m_cluster_jaccard_matrix(n_clusters_a = 3L, n_clusters_b = 2L),
                     grid(9, 1), labels = a, groups = b)
  dedicated <- n4m:::cluster_jaccard_matrix(a, b, 3L, 2L)
  for (key in names(dedicated)) same(overlap[[key]], dedicated[[key]])
  expect_error(
    n4m_run(n4m_cluster_jaccard_matrix(n_clusters_a = 100000L, n_clusters_b = 100000L),
            grid(9, 1), labels = a, groups = b),
    "100 million"
  )
})

test_that("assignment and clustering follow the dedicated functions", {
  cost <- matrix(c(4, 1, 3, 2, 0, 5, 3, 2, 2, Inf, 7, 1), 4, byrow = TRUE)
  assigned <- n4m_run(n4m_linear_sum_assignment(), cost)
  dedicated <- n4m:::linear_sum_assignment(cost)
  same(assigned$row_ind + 1, dedicated$rows)
  same(assigned$col_ind + 1, dedicated$columns)
  bad <- cost
  bad[2, 3] <- NaN
  expect_error(n4m_run(n4m_linear_sum_assignment(), bad))

  points <- t(sapply(1:40, function(i) {
    (if (i <= 20) 0 else 6) + 0.4 * (grid(1, 2, i - 1)[1, ] - 1)
  }))
  out <- n4m_run(n4m_hdbscan(min_cluster_size = 6L, min_samples = 4L, selection_method = "leaf"),
                 points)
  dedicated <- n4m:::hdbscan(points, 6, 4, "leaf")
  same(out$labels, dedicated$labels)
  same(out$membership, dedicated$membership)
  same(out$outlier_scores, dedicated$outlier_scores)
  same(out$persistence, dedicated$persistence)
  same(out$tree_stability, dedicated$tree$stability)
  expect_identical(out$n_clusters, 2)
  unset <- n4m_run(n4m_hdbscan(min_cluster_size = 7L), points)
  same(unset$labels, n4m:::hdbscan(points, 7, 7)$labels)
  expect_error(n4m_run(n4m_hdbscan(min_samples = 41L), points))
})

test_that("monitoring and group tests follow the dedicated functions", {
  reference <- grid(30, 4, 1)
  monitored <- grid(10, 4, 8) + 0.35
  out <- n4m_run(n4m_pca_monitor(max_components = 2L, n_folds = 5L, alpha = 0.1), reference,
                 X_target = monitored)
  dedicated <- n4m:::pca_monitor(reference, monitored, 2, 5, 0.1)
  same(out$eigenvalues, dedicated$eigenvalues)
  same(out$reference_t2, dedicated$reference_t2)
  same(out$monitored_q, dedicated$monitored_q)
  same(out$above_counts, dedicated$above_counts)
  same(out$undetermined_counts, dedicated$undetermined_counts)
  expect_error(n4m_run(n4m_pca_monitor(max_components = 2L), reference), "target_domain")
  expect_error(n4m_run(n4m_pca_monitor(max_components = 5L), reference, X_target = monitored))

  n <- 24
  x <- grid(n, 3, 2) + 0.3 * ((seq_len(n) - 1) %% 3)
  level <- (seq_len(n) - 1) %% 3
  term <- c(-9, 7, 1000007)[level + 1]
  strata <- c(-5, 40, 41, 1000)[floor((seq_len(n) - 1) / 6) + 1]
  condition <- ifelse((seq_len(n) - 1) %% 2 == 0, 3, 8)

  free <- n4m_run(n4m_permanova(n_permutations = 99L, seed = 5L), x, labels = term)
  dedicated <- n4m:::permanova(x, term, permutations = 99L, seed = 5L)
  for (key in c("pseudo_f", "p_value", "ss_term", "ss_exponent", "exceedances", "n_term_levels"))
    same(free[[key]], dedicated[[key]])
  within <- n4m_run(n4m_permanova(scheme = "stratified", n_permutations = 99L, seed = 5L), x,
                    labels = term, groups = strata)
  dedicated <- n4m:::permanova(x, term, strata = strata, permutations = 99L, seed = 5L)
  for (key in c("pseudo_f", "p_value", "ss_covariates", "n_strata")) same(within[[key]], dedicated[[key]])
  lane <- n4m_run(n4m_permanova(scheme = "freedman_lane", n_permutations = 99L, seed = 5L), x,
                  labels = term, groups = condition)
  dedicated <- n4m:::permanova(x, term, conditions = matrix(condition, ncol = 1),
                               permutations = 99L, seed = 5L)
  for (key in c("pseudo_f", "p_value", "reduced_rank")) same(lane[[key]], dedicated[[key]])
  expect_error(n4m_run(n4m_permanova(), x, labels = term, groups = strata), "groups")
  expect_error(n4m_run(n4m_permanova(scheme = "stratified"), x, labels = term), "groups")

  disp <- n4m_run(n4m_permdisp(n_permutations = 99L, seed = 3L, bias_adjust = FALSE), x, groups = term)
  dedicated <- n4m:::permdisp(x, term, 99L, 3L)
  same(disp$distances, dedicated$distances)
  same(disp$group_ids, sort(unique(term)))
  same(disp$f, dedicated$f)
  same(disp$p_value, dedicated$p_value)

  groups <- rep(c(100, 7, 5), 6)
  dense <- rep(c(2, 1, 0), 6)
  points <- grid(18, 2, 4)
  energy <- n4m_run(n4m_energy_distance(n_permutations = 99L, seed = 2L), points, groups = groups)
  dedicated <- n4m:::energy_distance(points, dense, 3, 99L, 2L)
  same(energy$energy, dedicated$energy)
  same(energy$group_ids, c(5, 7, 100))
  same(energy$p_value, dedicated$p_value)

  ids <- c(30, 10, 30, 20, 10, 20, 30, 10, 20, 30, 10, 20)
  table <- grid(12, 3, 5)
  means <- n4m_run(n4m_group_means(), table, groups = ids)
  dedicated <- n4m:::group_means(table, match(ids, c(10, 20, 30)) - 1, 3)
  same(means$means, dedicated$means)
  exact_groups <- c("-9223372036854775808", "9223372036854775806", "9223372036854775807")
  exact_ids <- exact_groups[match(ids, c(10, 20, 30))]
  typed <- n4m_run_typed(n4m_group_means(), table, groups = exact_ids)
  expect_identical(typed$group_ids$value, exact_groups)
  same(typed$means$value, dedicated$means)
  for (invalid in c("9223372036854775808", "-9223372036854775809", "2.5", " 1", NA_character_)) {
    malformed <- exact_ids
    malformed[1L] <- invalid
    expect_error(n4m_run_typed(n4m_group_means(), table, groups = malformed), "signed decimal integers")
  }
  same(means$counts, dedicated$counts)
  same(means$group_ids, c(10, 20, 30))
})

test_that("variance components follow the dedicated function", {
  groups <- rep(c(-7, 2, 9, 40), each = 3)
  x <- grid(12, 3, 7) + 0.8 * (floor((seq_len(12) - 1) / 3) %% 2)
  out <- n4m_run(n4m_variance_components(), x, groups = groups)
  dedicated <- n4m:::variance_components(x, groups)
  expect_equal(dim(out$between), c(3, 1))
  same(out$between, dedicated$estimates[, 1])
  same(out$within, dedicated$estimates[, 2])
  same(out$icc, dedicated$estimates[, 3])
  same(out$status, dedicated$band_status)
  mask <- matrix(TRUE, 12, 3)
  mask[2, 2] <- FALSE
  masked <- n4m_run(n4m_variance_components(valid_mask = as.integer(t(mask))), x, groups = groups)
  dedicated <- n4m:::variance_components(x, groups, valid_mask = mask)
  same(masked$between, dedicated$estimates[, 1])
  expect_error(n4m_run(n4m_variance_components(valid_mask = rep(1L, 35)), x, groups = groups),
               "valid_mask")
})

testthat::test_that("draws replay recorded draws of augmenters, permutation tests and ensembles", {
  set.seed(7)
  X <- matrix(stats::rnorm(60), 12, 5)
  # gaussian_noise: one record of rows x cols standard normals, row-major.
  z <- stats::rnorm(length(X))
  scale <- 0.1 * apply(X, 1L, function(r) sqrt(mean((r - mean(r))^2)))
  noisy <- n4m_augment(n4m_gaussian_noise(sigma = 0.1), X,
                       draws = list(z))
  testthat::expect_equal(noisy, X + matrix(z, nrow(X), byrow = TRUE) * scale,
                         tolerance = 1e-14)
  testthat::expect_error(n4m_augment(n4m_gaussian_noise(), X, draws = list(z[-1])),
                         "values, expected")
  # permanova: one permutation of 0..n-1 per draw; identity permutations
  # reproduce the observed statistic, so every draw is an exceedance.
  labels <- rep(0:2, 4L)
  identity <- rep(list(as.double(0:11)), 9L)
  out <- n4m_run(n4m_permanova(n_permutations = 9L), X, labels = labels,
                 draws = identity)
  testthat::expect_equal(out$p_value, 1)
  testthat::expect_error(n4m_run(n4m_permanova(n_permutations = 9L), X,
                                 labels = labels, draws = identity[-1]),
                         "exhausted")
  # bagging_pls: one record of n row indices per member.
  y <- X[, 1] - X[, 2] + 0.1 * stats::rnorm(12)
  rows <- lapply(1:3, function(i) as.double(sample(0:11, 12, replace = TRUE)))
  fitted <- n4m_estimator_fit(n4m_bagging_pls(n_components = 2L, n_estimators = 3L),
                              X, y, draws = rows)
  testthat::expect_length(predict(fitted, X), 12L)
  testthat::expect_error(n4m_estimator_fit(n4m_bagging_pls(n_components = 2L,
                                                           n_estimators = 3L),
                                           X, y, draws = rows[-1]),
                         "exhausted")
})

test_that("Preflight procedures retain spectral and group dimensions", {
  x <- matrix(seq_len(18) / 10, 6, 3)
  expect_equal(dim(n4m_run(n4m_preflight_pca(), x)$scores), c(6, 2))
  result <- n4m_run(n4m_preflight_repeatability(), x, groups = rep(1:3, each = 2))
  expect_equal(as.numeric(result$n_complete_groups), rep(3, 3))
})
