test_that("FAST-MCD replays a recorded raw support through the filter role", {
  set.seed(42)
  x <- rbind(matrix(rnorm(100), ncol = 2L), c(8, -9), c(9, -8))
  raw <- 1:27
  fit <- n4m_estimator_fit(n4m_x_outlier(method = "robust_mahalanobis",
                                         mcd_input = "raw_support"), x,
                           draws = list(raw - 1L))
  result <- n4m_fit_result(fit)
  cov_raw <- cov(x[raw, ]) * (length(raw) - 1L) / length(raw)
  raw_distance <- mahalanobis(x, colMeans(x[raw, ]), cov_raw)
  factor <- median(raw_distance) / qchisq(0.5, 2)
  take <- raw_distance / factor <= qchisq(0.975, 2)
  covariance <- cov(x[take, ])
  d2 <- mahalanobis(x, colMeans(x[take, ]), covariance)
  expect_equal(as.integer(result$raw_support), raw - 1L)
  expect_equal(result$raw_scatter, cov_raw, tolerance = 1e-12)
  expect_equal(as.numeric(result$correction_factors), c(factor, 1, 1, 1), tolerance = 1e-12)
  expect_equal(as.integer(result$reweight_support), which(take) - 1L)
  expect_equal(result$scatter, covariance, tolerance = 1e-12)
  expect_equal(as.numeric(result$distances), sqrt(d2), tolerance = 1e-12)
  expect_equal(as.logical(n4m_sample_mask(fit, x)), d2 <= qchisq(0.975, 2))
})

test_that("robustbase finite-sample correction can be disabled", {
  set.seed(42)
  x <- matrix(rnorm(120), ncol = 2L)
  fit <- function(correction) {
    options <- if (correction) list(preset = "robustbase_0_99") else list(
      mcd_raw_ddof = 1L, mcd_exact_fit_support = "subset",
      mcd_correct_trivial_fits = TRUE, mcd_raw_consistency = "normal",
      mcd_cutoff = "strict", mcd_reweight_consistency = "normal_if_trimmed",
      mcd_finite_sample_correction = FALSE, mcd_max_c_steps = 200L
    )
    model <- do.call(n4m_x_outlier, c(list(
      method = "robust_mahalanobis", mcd_input = "raw_support"
    ), options))
    n4m_fit_result(n4m_estimator_fit(model, x, draws = list(0:30)))
  }
  expect_gt(as.numeric(fit(TRUE)$correction_factors)[2L], 1)
  expect_equal(as.numeric(fit(FALSE)$correction_factors)[c(2, 4)], c(1, 1))
})
