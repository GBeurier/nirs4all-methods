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

test_that("X outlier scores and decisions survive N4ME", {
  x <- sin(outer(1:24, 1:12) * 0.19)
  signal <- n4m_run(n4m_signal_type_detector(), matrix(c(-1, 1), 1))
  expect_equal(signal$signal_type, 9)
  expect_equal(signal$confidence, 0.9)
  for (method in c("mahalanobis", "robust_mahalanobis", "pca_residual",
                   "pca_leverage", "isolation_forest", "lof")) {
    fit <- n4m_estimator_fit(n4m_x_outlier(method = method, n_components = 3L), x)
    rows <- method == "lof"
    expect_identical(n4m_contains_training_rows(fit), rows)
    if (rows) expect_error(n4m_estimator_export(fit))
    bytes <- n4m_estimator_export(fit, allow_training_rows = rows)
    back <- n4m_estimator_import(bytes)
    expect_identical(n4m_contains_training_rows(back), rows)
    expect_identical(n4m_estimator_export(back, allow_training_rows = rows), bytes)
    for (data in list(x, x[1:5, ] + 0.25)) {
      a <- n4m_estimator_query(fit, "scores", data)
      b <- n4m_estimator_query(back, "scores", data)
      expect_identical(writeBin(c(a$scores, a$threshold), raw()),
                       writeBin(c(b$scores, b$threshold), raw()))
      expect_identical(n4m_sample_mask(fit, data), n4m_sample_mask(back, data))
    }
  }
})
