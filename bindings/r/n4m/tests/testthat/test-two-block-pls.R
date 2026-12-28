testthat::test_that("two-block PLS roles return X scores and only canonical PLS predicts", {
  x <- rbind(diag(c(3, 2, 1)), -diag(c(3, 2, 1)))
  y <- x[, 1:2]
  query <- matrix(c(1, -2, 4), 1)
  for (role in list(n4m_pls_canonical, n4m_pls_svd)) {
    model <- n4m_estimator_fit(role(scale_x = FALSE, scale_y = FALSE), x, y)
    replay <- n4m_estimator_import(n4m_estimator_export(model))
    scores <- n4m_estimator_transform(model, query)
    testthat::expect_equal(as.numeric(scores), c(1, -2), tolerance = 1e-12)
    testthat::expect_identical(n4m_estimator_transform(replay, query), scores)
    if (identical(role, n4m_pls_canonical)) {
      testthat::expect_identical(predict(replay, query), predict(model, query))
    } else {
      testthat::expect_false(inherits(replay, "n4m_regressor"))
    }
  }
})
