# SPDX-License-Identifier: CECILL-2.1
# The stored cases come from scipy.stats.bootstrap (parity/paired_bootstrap_reference.py).
testthat::test_that("the paired bootstrap gives the stored intervals", {
  testthat::skip_if_not_installed("jsonlite")
  path <- testthat::test_path("../../../../../parity/fixtures/paired_bootstrap_v1.json")
  testthat::skip_if_not(file.exists(path), "parity fixtures are outside the package")
  document <- jsonlite::fromJSON(path)
  for (name in names(document$cases)) {
    case <- document$cases[[name]]
    result <- n4m_run(do.call(n4m_paired_bootstrap, case$params), case$X, case$y, groups = case$groups)
    for (entry in c("difference", "interval", "standard_error")) {
      gap <- max(abs(as.numeric(result[[entry]]) - case[[entry]]))
      testthat::expect_lte(gap, document$tolerance, label = paste(name, entry))
    }
  }
  testthat::expect_error(n4m_run(n4m_paired_bootstrap(), matrix(1, 4, 3)), "two columns")
})
