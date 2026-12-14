# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

test_that("transfer metrics require explicit pairing and a valid neighborhood", {
    x <- matrix(c(0, 1, 3, 10, 15), ncol = 1L)
    y <- x[c(3, 4, 1, 5, 2), , drop = FALSE]
    paired <- n4m_transfer_metrics(n_components = 1L, k_neighbors = 1L, paired = TRUE)
    values <- n4m_run(paired, x, X_target = y)
    expect_equal(values$trustworthiness, 4 / 15, tolerance = 1e-12)
    expect_equal(values$cka_similarity, 0.001661979768703023, tolerance = 1e-12)
    expect_equal(values$covariance_similarity, 1, tolerance = 1e-12)
    unpaired <- n4m_transfer_metrics(n_components = 1L, k_neighbors = 1L)
    expect_true(is.na(n4m_run(unpaired, x, X_target = y)$cka_similarity))
    expect_error(n4m_run(n4m_transfer_metrics(k_neighbors = 3L), x, X_target = y))
    expect_error(n4m_run(paired, x, X_target = y[-1, , drop = FALSE]))
})

test_that("randomization p-values are coarsely uniform under the null", {
    set.seed(20261212)
    p <- replicate(200L, {
        x <- matrix(rnorm(20L), ncol = 1L)
        y <- matrix(rnorm(20L), ncol = 1L)
        method <- n4m_randomization(n_components = 1L, n_permutations = 99L, alpha = 1,
                                    randomization_seed = sample.int(100000L, 1L))
        n4m_fit_result(n4m_estimator_fit(method, x, y))$p_values[[1L]]
    })
    ordered <- sort(p)
    n <- length(ordered)
    distance <- max(ordered - (seq_len(n) - 1) / n, seq_len(n) / n - ordered)
    expect_lt(distance, 0.14)
})

test_that("outlier masks use reweighted MCD, isolation scores and transductive LOF", {
    set.seed(42)
    x <- rbind(matrix(rnorm(98L), ncol = 2L), c(12, -12))
    order <- replicate(500L, sample.int(nrow(x)) - 1L, simplify = FALSE)
    robust <- n4m_estimator_fit(n4m_x_outlier(method = "robust_mahalanobis"), x, draws = order)
    mask <- n4m_sample_mask(robust, x)
    expect_false(as.logical(tail(mask, 1L)))
    expect_gt(sum(mask), 35L)
    x <- matrix(c(0, 0, 0, 10), ncol = 1L)
    forest <- n4m_estimator_fit(n4m_x_outlier(method = "isolation_forest",
                                          threshold = 0.55, n_estimators = 16L), x)
    expect_equal(as.logical(n4m_sample_mask(forest, x)), c(TRUE, TRUE, TRUE, FALSE))
    x <- matrix(c(rep(0, 23), 10), ncol = 1L)
    lof <- n4m_estimator_fit(n4m_x_outlier(method = "lof", threshold = 2e11), x)
    expect_equal(as.logical(n4m_sample_mask(lof, x)), c(rep(TRUE, 23), FALSE))
    stock <- n4m_estimator_fit(n4m_x_outlier(method = "lof", threshold = 2e11,
                                           preset = "sklearn_1_9"), x)
    expect_true(all(as.logical(n4m_sample_mask(stock, x))))
})
