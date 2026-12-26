# SPDX-License-Identifier: CECILL-2.1
# The stored rankings come from NumPy, SciPy and PyWavelets (parity/transfer_choice_reference.py).
testthat::test_that("the transfer choice gives the stored rankings", {
  testthat::skip_if_not_installed("jsonlite")
  path <- testthat::test_path("../../../../../parity/fixtures/transfer_choice_v1.json")
  testthat::skip_if_not(file.exists(path), "parity fixtures are outside the package")
  document <- jsonlite::fromJSON(path)
  for (name in names(document$cases)) {
    case <- document$cases[[name]]
    result <- n4m_run(do.call(n4m_transfer_choice, case$params), case$source, X_target = case$target)
    testthat::expect_true(all(abs(as.numeric(result$scores) - case$scores) <= document$tolerance), info = name)
    first <- seq_len(case$chain_offsets[2])
    testthat::expect_equal(as.numeric(result$chain_steps)[first], case$chain_steps[first], info = name)
    testthat::expect_equal(as.numeric(result$left_out), as.numeric(unlist(case$left_out)), info = name)
    testthat::expect_length(result$candidates, 18L)
    columns <- match(case$measure_names, result$measure_names)
    raw <- as.numeric(result$raw_measures)[columns]
    testthat::expect_equal(raw, case$raw_measures, tolerance = document$tolerance, info = name)
  }
  x <- document$cases$defaults$source
  testthat::expect_error(n4m_run(n4m_transfer_choice(), x, X_target = x[1, , drop = FALSE]), "two rows of each")
})
