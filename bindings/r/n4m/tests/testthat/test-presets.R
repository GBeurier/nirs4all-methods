# A catalog preset resolves in the native core: reflectance_from_references
# preset "plantcv" equals the explicit clip = "unit_interval".
test_that("a preset reproduces its explicit option", {
  x <- rbind(c(-0.5, 1, 2, 3, 9), c(0.5, 1.25, 2, 2.75, 3.5), c(1.2, 2.9, 3.4, 4.5, 1))
  run <- function(...) {
    est <- n4m_reflectance_from_references(white_reference = c(1, 2, 3, 4, 5),
                                           dark_reference = c(0, 0.5, 1, 1.5, 2), ...)
    n4m_estimator_transform(n4m_estimator_fit(est, x), x)
  }
  clipped <- run(clip = "unit_interval")
  expect_equal(range(clipped), c(0, 1))
  expect_identical(run(preset = "plantcv"), clipped)
  expect_identical(run(preset = "plantcv", clip = "none"), clipped)
})
