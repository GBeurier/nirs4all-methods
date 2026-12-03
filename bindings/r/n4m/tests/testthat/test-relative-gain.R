test_that("paired_relative_gain uses masked pairs and caller effect variances", {
  baseline <- c(2, 2, NaN)
  candidate <- c(1, 1, NaN)
  present <- c(TRUE, TRUE, FALSE)
  gain <- paired_relative_gain(baseline, candidate, present, c(1e-16, 1, NaN))
  expect_identical(
    unname(unlist(gain[c("n", "mean_gain", "sample_sd", "pooled_gain", "tau_squared", "q", "i_squared")])),
    c(2, .5, 0, .5, 0, 0, 0)
  )
  expect_lt(abs(gain$standard_error / 1e-8 - 1), 1e-14)
  expect_true(is.na(paired_relative_gain(baseline, candidate, present)$pooled_gain))
  expect_error(paired_relative_gain(baseline, candidate, c(TRUE, TRUE, TRUE)))
  expect_error(paired_relative_gain(baseline, candidate, c(1, 2, 0)), "zeroes and ones")
  expect_error(paired_relative_gain(baseline, candidate, TRUE), "matching")
})
