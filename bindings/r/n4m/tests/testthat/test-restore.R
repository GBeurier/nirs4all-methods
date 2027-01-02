testthat::test_that("restored options work through the public roles", {
  x <- sin(outer(1:24, 1:12) * 0.19)
  y <- x[, 1] + x[, 2]
  labels <- rep(0:2, 8)
  for (id in c("pls_da", "opls_da", "pls_lda")) {
    params <- if (id == "pls_lda") list() else list(probability = "bayes")
    steps <- list(list(method_id = paste0("models.classification.", id), params = params))
    fit <- n4m_estimator_fit(n4m_role_pipeline(steps), x, labels)
    prob <- predict(fit, x, type = "prob")
    testthat::expect_equal(rowSums(prob), rep(1, 24))
  }
  crop <- n4m_estimator_fit(n4m_crop(-4L, -1L), x)
  testthat::expect_equal(n4m_estimator_transform(crop, x), x[, 9:11])
  wav <- n4m_estimator_fit(n4m_wavelet(family = "db38"), x)
  testthat::expect_true(all(is.finite(n4m_estimator_transform(wav, x))))
  split <- n4m_kennard_stone(metric = "mahalanobis", pca_components = 0.75)
  testthat::expect_length(n4m_split(split, x), 1)
  scores <- cbind(1:6, rep(0, 6))
  out <- n4m_run(n4m_model_comparison(test = "wilcoxon"), scores)
  testthat::expect_equal(out$p_value, 1/32)
  for (op in list(n4m_interval_select(interval_width = 4L, scale_x = TRUE),
                  n4m_uve(preset = "cai_li_shao_2008"), n4m_cars(n_runs = 4L))) {
    z <- n4m_estimator_transform(n4m_estimator_fit(op, x, y), x)
    testthat::expect_true(ncol(z) > 0)
  }
  testthat::expect_true(any(x != n4m_augment(n4m_dead_band(), x)))
  for (op in list(n4m_batch_effect(), n4m_temperature())) {
    testthat::expect_true(any(x != n4m_augment(op, x, axis = seq(1400, 1510, 10))))
  }
})
