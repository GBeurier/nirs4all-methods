# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

testthat::test_that("descriptive regression metrics match independent R references", {
  truth <- c(-3, 0, 2, 2, 7, 9)
  prediction <- c(6, 4, 0, -1, 0, -8)
  residual <- prediction - truth
  absolute <- abs(residual)
  mse <- mean(residual^2)
  target_variance <- stats::var(truth) * (length(truth) - 1) / length(truth)
  nmse <- mse / target_variance
  span <- diff(range(truth))
  expected <- c(
    mse = mse, max_error = max(absolute), median_ae = stats::median(absolute),
    mape = mean(absolute / pmax(abs(truth), .Machine$double.eps)),
    explained_variance = 1 - stats::var(residual) / stats::var(truth),
    consistency = 1 - sqrt(nmse), nmse = nmse,
    nmae = mean(absolute) / span, nrmse_range = sqrt(mse) / span,
    pearson_r = stats::cor(truth, prediction, method = "pearson"),
    spearman_r = stats::cor(truth, prediction, method = "spearman")
  )

  X <- matrix(prediction, ncol = 1L)
  procedure <- n4m::n4m_regression_metrics(conventions = "descriptive")
  plain <- n4m::n4m_run(procedure, X, truth)
  typed <- n4m::n4m_run_typed(procedure, X, truth)
  extended <- n4m::n4m_run(n4m::n4m_regression_metrics("extended"), X, truth)
  testthat::expect_setequal(setdiff(names(plain), names(extended)), names(expected))
  testthat::expect_identical(plain[names(extended)], extended)
  for (metric in names(expected)) {
    testthat::expect_identical(typed[[metric]]$kind, "scalar", info = metric)
    testthat::expect_identical(typed[[metric]]$value, plain[[metric]], info = metric)
    testthat::expect_equal(plain[[metric]], expected[[metric]], tolerance = 1e-12,
                           info = metric)
  }
})

testthat::test_that("descriptive regression metrics distinguish variance and undefined ratios", {
  procedure <- n4m::n4m_regression_metrics("descriptive")
  truth <- c(1, 2, 2, 4, 6)
  shifted <- n4m::n4m_run(procedure, matrix(truth + 1), truth)
  testthat::expect_equal(shifted$explained_variance, 1)
  testthat::expect_equal(shifted$mse, 1)
  testthat::expect_equal(shifted$nrmse_range, 1 / 5)

  constant <- n4m::n4m_run(procedure, matrix(c(1, 2, 4)), rep(0.1, 3))
  testthat::expect_identical(constant$explained_variance, 0)
  testthat::expect_identical(constant$consistency, 0)
  testthat::expect_identical(unname(unlist(constant[c("nmse", "nmae", "nrmse_range")])),
                             rep(Inf, 3))
  testthat::expect_true(is.nan(constant$pearson_r) && is.nan(constant$spearman_r))

  testthat::expect_error(n4m::n4m_run(procedure, cbind(truth, truth), truth),
                         "one prediction column")
  testthat::expect_error(
    n4m::n4m_run(n4m::n4m_regression_metrics("unknown"), matrix(truth), truth),
    "conventions")
})
