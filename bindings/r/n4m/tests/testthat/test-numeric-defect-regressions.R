# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

testthat::test_that("Local SNV preserves small variance and constant windows", {
  ramp <- matrix(0:4, nrow = 1L)
  spec <- n4m_local_snv(window = 3L, pad_mode = "reflect")
  transform <- function(x) n4m_estimator_transform(n4m_estimator_fit(spec, x), x)
  for (h in c(1e-4, 1e-6, 1e-8)) {
    testthat::expect_lt(abs(transform(1 + h * ramp)[1L] / -sqrt(2) - 1), 1e-8)
  }
  expected <- matrix(c(-sqrt(2), 0, 0, 0, sqrt(2)), nrow = 1L)
  testthat::expect_equal(transform(1e8 + ramp), expected, tolerance = 1e-12)
  for (h in c(1e-200, 1, 1e200)) {
    testthat::expect_equal(transform(h * (1024 + ramp)), expected, tolerance = 1e-12)
  }
  testthat::expect_true(all(transform(matrix(1e8, nrow = 1L, ncol = 5L)) == 0))
})

testthat::test_that("Normalize handles zero and constant columns in both modes", {
  x <- rbind(c(0, 2, 3), c(0, 2, 4))
  l2 <- n4m_estimator_fit(n4m_normalize(), x)
  testthat::expect_equal(n4m_estimator_transform(l2, x),
                         rbind(c(0, 1 / sqrt(2), 0.6), c(0, 1 / sqrt(2), 0.8)),
                         tolerance = 1e-14)
  range <- n4m_estimator_fit(n4m_normalize(feature_min = 0, feature_max = 1), x)
  testthat::expect_equal(n4m_estimator_transform(range, x), rbind(c(0, 0, 0), c(0, 0, 1)),
                         tolerance = 0)
})

testthat::test_that("SimpleScale preserves the small span of a nearly constant column", {
  eps <- .Machine$double.eps
  x <- matrix(c(1, 1 + eps), ncol = 1L)
  est <- n4m_estimator_fit(n4m_simple_scale(), x)
  testthat::expect_equal(n4m_estimator_transform(est, x), matrix(c(0, eps)), tolerance = 0)
})

testthat::test_that("LocalMixup pairs duplicate spectra with different rows", {
  x <- rbind(c(1, 2), c(1, 2))
  y <- c(10, 20)
  spec <- n4m_local_mixup(alpha = 2, k_neighbors = 1L, seed = 42L, return_lineage = TRUE)
  out <- n4m_augment(spec, x, y)
  partners <- out$lineage$partner_indices
  testthat::expect_equal(partners, c(2, 1))
  w <- out$lineage$primary_weights
  testthat::expect_equal(out$Y, w * y + (1 - w) * y[partners])
})

testthat::test_that("Fused sparse PLS is invariant to spectral reversal", {
  set.seed(42)
  x <- matrix(rnorm(40 * 7), ncol = 7L)
  y <- rnorm(40)
  heldout <- matrix(rnorm(11 * 7), ncol = 7L)
  reversed <- 7:1
  for (fusion in c(0, 0.05, 1)) {
    spec <- n4m_fused_sparse_pls(n_components = 1L, l1_lambda = 0, fusion_lambda = fusion)
    forward <- predict(n4m_estimator_fit(spec, x, y), heldout)
    backward <- predict(n4m_estimator_fit(spec, x[, reversed], y), heldout[, reversed])
    testthat::expect_lte(max(abs(forward - backward)), 1e-12)
  }
})

testthat::test_that("Binned stratified group folds fill every fold with sparse strata", {
  for (n in c(5L, 10L)) {
    y <- as.double(seq_len(n))
    folds <- n4m_split(n4m_binned_strat_group_kfold(), matrix(y), y, 100L + seq_len(n))
    testthat::expect_length(folds, 5L)
    testthat::expect_true(all(vapply(folds, function(fold) length(fold$test), 0L) == n / 5L))
    testthat::expect_equal(sort(unlist(lapply(folds, `[[`, "test"))), seq_len(n))
  }
})
