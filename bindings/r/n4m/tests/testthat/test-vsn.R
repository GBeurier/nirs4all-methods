test_that("VSN replays affine consensus draws through the generic transformer role", {
  x <- rbind(c(0, 1, 2, 3, 4), c(1, 3, 5, 7, 30), c(2, 5, 8, 42, 61))
  query <- rbind(c(1, 3, 5, 7, 9), c(1, 5, 8, 12, 31))
  draws <- list(c(1, 0), c(0, 1), c(0, 4), c(2, 0), c(0, 1), c(0, 4))
  model <- n4m_estimator_fit(n4m_vsn(n_pairs = 2, n_iterations = 2, tolerance = 0.125),
                             x, draws = draws)
  expect_equal(as.numeric(n4m_fit_result(model)$raw_weights), c(1, 1, 1, 0.5, 0))
  expected <- c(-18, -4, 10, 24, 38) / sqrt(146)
  expect_equal(as.numeric(n4m_estimator_transform(model, query)[1, ]), expected, tolerance = 1e-12)

  correlation <- n4m_estimator_fit(n4m_correlation_weighted_snv(eps = 0.25),
                                    rbind(c(0, 0, 1), c(2, 4, 1), c(4, 8, 1)))
  weights <- c(4, 4, 1) / 9
  centered <- c(1, 5, 7) - sum(weights * c(1, 5, 7))
  expect_equal(as.numeric(n4m_estimator_transform(correlation, matrix(c(1, 5, 7), nrow = 1))),
               centered / sqrt(sum(weights * centered^2)), tolerance = 1e-12)
})
