# SPDX-License-Identifier: CECILL-2.1
# The stored references come from SciPy, NumPy and tmm (parity/synthesis_reference.py).
testthat::test_that("mixtures, samplers, detector noise and ATR give the stored references", {
  testthat::skip_if_not_installed("jsonlite")
  path <- testthat::test_path("../../../../../parity/fixtures/synthesis_v1.json")
  testthat::skip_if_not(file.exists(path), "parity fixtures are outside the package")
  cases <- jsonlite::fromJSON(path)$cases
  for (name in names(cases)) {
    case <- cases[[name]]
    role <- do.call(paste0("n4m_", sub(".*[.]", "", case$method_id)), case$params)
    if (case$output == "transform") {
      fit <- n4m_estimator_fit(role, case$X, axis = case$axis)
      actual <- n4m_estimator_transform(fit, case$X)
      replay <- n4m_estimator_import(n4m_estimator_export(fit))
      testthat::expect_identical(n4m_estimator_transform(replay, case$X), actual)
    } else if (case$output == "augment") {
      actual <- n4m_augment(role, case$X, axis = case$axis)
    } else {
      actual <- n4m_run(role, case$X)[[case$output]]
    }
    allowed <- case$tolerance[1] + case$tolerance[2] * abs(as.numeric(case$expected))
    testthat::expect_length(actual, length(case$expected))
    testthat::expect_true(all(abs(as.numeric(actual) - as.numeric(case$expected)) <= allowed), info = name)
  }
  testthat::expect_error(n4m_augment(n4m_detector_noise(adc_bits = 8L), matrix(0.1)), "full_well")
})
