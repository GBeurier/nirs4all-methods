testthat::test_that("marker roles replay their training choice and predictions", {
  x <- matrix(c(0,0,1, 0,1,NaN, 1,0,1, 1,1,0, 2,1,0,
                2,2,2, 1,0,1, 0,2,0, 1,1,2, 2,2,2), ncol = 3, byrow = TRUE)
  y <- c(1,2,5,1,4,6,3,0,2,5)
  query <- rbind(c(0,2,NaN), c(2,0,1))
  panel <- cbind(x, x[, 1], 1)
  for (fit in list(n4m_estimator_fit(n4m_marker_qc(), panel),
                   n4m_estimator_fit(n4m_ld_prune(), panel, feature_groups = rep(1, 5)))) {
    replay <- n4m_estimator_import(n4m_estimator_export(fit))
    testthat::expect_identical(n4m_estimator_transform(replay, panel),
                               n4m_estimator_transform(fit, panel))
    testthat::expect_equal(n4m_selected_indices(fit),
                           if (fit$method_id == "selection.genomic.ld_prune") 1:3 else 1:4)
  }
  expected <- list(c(1.1275958495028804, 4.672404150497119),
                   c(1.8006643291939177, 3.817084745871445))
  for (i in 1:2) {
    fit <- n4m_estimator_fit(list(n4m_gblup(), n4m_rkhs())[[i]], x, y)
    if (i == 2) testthat::expect_error(n4m_estimator_export(fit))
    replay <- n4m_estimator_import(n4m_estimator_export(fit, allow_training_rows = i == 2))
    testthat::expect_equal(as.numeric(predict(fit, query)), expected[[i]], tolerance = 1e-9)
    testthat::expect_identical(predict(fit, query), predict(replay, query))
  }
})
