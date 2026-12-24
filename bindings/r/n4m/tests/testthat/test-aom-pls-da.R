# SPDX-License-Identifier: CECILL-2.1
# The stored reference is an enumeration by pls::simpls.fit and scikit-learn.
testthat::test_that("AOM-PLS-DA gives the enumerated selection and probabilities", {
  testthat::skip_if_not_installed("jsonlite")
  path <- testthat::test_path("../../../../../parity/fixtures/aom_pls_da_v1.json")
  testthat::skip_if_not(file.exists(path), "parity fixtures are outside the package")
  fixture <- jsonlite::fromJSON(path)
  for (name in names(fixture$cases)) {
    case <- fixture$cases[[name]]
    data <- fixture$data[[case$data]]
    params <- case[c("selection", "n_components", "max_components", "C")]
    if (case$n_operators == 1L) {
      params <- c(params, list(op_kinds = 0L, param_offsets = c(0L, 0L), op_params = numeric()))
    }
    fold_ids <- if (!case$default_folds) case$fold_ids
    fit <- n4m_estimator_fit(do.call(n4m_aom_pls_da, params), data$X, data$y, fold_ids = fold_ids)
    k <- case$selected_n_components
    testthat::expect_equal(as.numeric(n4m_fit_result(fit)$selected_operator_indices),
                           rep(case$selected_operator, k), info = name)
    probabilities <- unname(predict(fit, data$X_new, type = "prob"))
    testthat::expect_lt(max(abs(probabilities - case$probabilities)), 2e-8)
    testthat::expect_equal(as.numeric(predict(fit, data$X_new, type = "class")), case$labels,
                           info = name)
    replay <- n4m_estimator_import(n4m_estimator_export(fit))
    testthat::expect_identical(unname(predict(replay, data$X_new, type = "prob")), probabilities)
  }
  testthat::expect_error(
    n4m_estimator_fit(n4m_aom_pls_da(n_components = 60L), data$X, data$y), "allow")
})
