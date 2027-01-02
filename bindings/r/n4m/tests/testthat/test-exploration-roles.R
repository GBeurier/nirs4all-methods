testthat::test_that("seeded UMAP projects the same two points on every host", {
  x <- outer(0:23, 0:3, function(i, j) ((i + 1) * (j + 3)^2 + i^2 + 3 * j) %% 37)
  query <- rbind(c(1, 4, 9, 16), c(7, 2, 11, 1))
  fit <- n4m_estimator_fit(n4m_umap(), x)
  replay <- n4m_estimator_import(n4m_estimator_export(fit, allow_training_rows = TRUE))
  expected <- rbind(c(2.7112391355810948, -3.6971358554013514),
                    c(2.509964951710539, -3.6994081114833))
  testthat::expect_identical(unname(n4m_estimator_transform(fit, query)), expected)
  testthat::expect_identical(unname(n4m_estimator_transform(replay, query)), expected)
})
