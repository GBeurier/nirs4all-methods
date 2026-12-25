# SPDX-License-Identifier: CECILL-2.1
# The stored reference is scikit-learn for the PLS and PyDMD for the dynamics.
testthat::test_that("Koopman PLS gives the forecasts of the reference", {
  testthat::skip_if_not_installed("jsonlite")
  path <- testthat::test_path("../../../../../parity/fixtures/koopman_pls_v1.json")
  testthat::skip_if_not(file.exists(path), "parity fixtures are outside the package")
  fixture <- jsonlite::fromJSON(path)
  for (name in names(fixture$cases)) {
    case <- fixture$cases[[name]]
    fit <- n4m_estimator_fit(do.call(n4m_koopman_pls, case$params), case$X, case$y,
                             groups = case$groups, external_parameter = case$time)
    predictions <- predict(fit, case$X_new)
    testthat::expect_lt(max(abs(as.matrix(predictions) - case$predictions)), 1e-9)
    testthat::expect_equal(as.numeric(n4m_fit_result(fit)$n_pairs), case$n_pairs, info = name)
    replay <- n4m_estimator_import(n4m_estimator_export(fit))
    testthat::expect_identical(c(predict(replay, case$X_new)), c(predictions))
  }
  testthat::expect_error(
    n4m_estimator_fit(n4m_koopman_pls(), case$X, case$y, groups = case$groups,
                      external_parameter = 0 * case$time), "same time")
})
