# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
test_that("regression diagnostics share sample SEP and finite R squared", {
  y <- c(1, 3, 8, 11, 15)
  p <- matrix(c(2.5, 2, 8.75, 12.5, 18), ncol = 1L)
  scores <- n4m_run(n4m_regression_metrics(conventions = "extended"), p, y)
  expect_equal(scores$sep, sd(drop(p) - y), tolerance = 1e-12)
  expect_equal(scores$rpd, sd(y) / scores$sep, tolerance = 1e-12)
  expect_true(is.infinite(n4m_run(n4m_regression_metrics(), matrix(y), y)$rpd))
  if (requireNamespace("yardstick", quietly = TRUE)) {
    expect_equal(scores$rpd_rmse, yardstick::rpd_vec(y, drop(p)), tolerance = 1e-12)
  }

  p <- matrix(c(1, 2, 3), ncol = 1L)
  y <- rep(1, 3)
  expect_equal(n4m_run(n4m_regression_metrics(), p, y)$r2, 0)
  expect_equal(n4m_run(n4m_regression_scores(), p, y)$r2_significand, 0)
  expect_equal(n4m_run(n4m_regression_scores("ieee"), p, y)$r2_significand, -Inf)
  expect_true(is.nan(n4m_run(n4m_regression_scores("undefined"), p, y)$r2_significand))
})

test_that("Rosipal-Trejo kernel PLS fits and predicts through the generic role", {
  skip_if_not_installed("rchemo")
  x <- cbind(seq(-1, 1, length.out = 14), cos(seq_len(14)))
  y <- cbind(x[, 1]^2 + x[, 2], x[, 1] - x[, 2]^2)
  held_out <- rbind(c(.2, -.1), c(.8, .7))
  fit <- n4m_estimator_fit(n4m_kernel_rosipal_trejo(n_components = 2L, gamma = .3), x, y)
  reference <- rchemo::kplsr(x, y, nlv = 2, gamma = .3, tol = 1e-13, maxit = 500)
  expected <- predict(reference, held_out)$pred
  actual <- predict(fit, held_out)
  expect_true(all(abs(actual - expected) <= 1e-12 + 1e-10 * abs(expected)))
})

test_that("fused sparse PLS applies the n4m post-fit smoothing heuristic", {
  x <- as.matrix(expand.grid(x1 = c(-1, 1), x2 = c(-1, 1), x3 = c(-1, 1)))
  y <- 3 + 2 * x[, 2]
  fit <- n4m_estimator_fit(n4m_fused_sparse_pls(1L, 0, 1), x, y)
  expect_equal(as.numeric(predict(fit, matrix(c(-3, 4, 7), nrow = 1L))),
               3.5, tolerance = 1e-12)
})
