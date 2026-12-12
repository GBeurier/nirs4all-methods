test_that("EMSC training reference and predictions match Python n4m", {
    train <- outer(0:5, 0:8, function(i, j)
        1.5 + 0.08 * i + 0.04 * j + 0.11 * sin((i + 1) * (j + 2)))
    test <- outer(0:2, 0:8, function(i, j)
        1.3 + 0.13 * i + 0.05 * j + 0.09 * cos((i + 2) * (j + 1)))
    reference <- emsc_fit(train, degree = 2L)
    python_reference <- c(
        1.696000466935961, 1.7333367622922748, 1.7692831840984675,
        1.800564912737596, 1.7783733174539165, 1.9258582713371728,
        1.9459429653863995, 1.9784937844670896, 2.0119117036926744)
    # Native Methods 1.7.0 uses the EMSC intercept and polynomial correction.
    python_output <- matrix(c(
        1.6873983304224343, 1.693083254258801, 1.8459447914350127,
        1.7922774798226035, 1.7744151039048903, 1.94437025020788,
        1.933290020251963, 1.8961557612182, 2.072830376879775,
        1.6455799689793158, 1.8337003884991134, 1.6858737793689378,
        1.8711966647502756, 1.7621622333308076, 1.932128031478783,
        1.8733615329589035, 2.0178079739087877, 2.017954795126634,
        1.8026032953933193, 1.7003216992333585, 1.4004013436358131,
        2.176748546986225, 1.7097088984550979, 1.7578306961505699,
        2.341840596824245, 1.6760946084329567, 2.0742156832899985),
        nrow = 3L, byrow = TRUE)
    expect_equal(reference, python_reference, tolerance = 1e-12)
    expect_equal(emsc_transform(test, reference, degree = 2L), python_output,
                 tolerance = 1e-11)
    expect_equal(emsc_transform(test, unserialize(serialize(reference, NULL)), 2L),
                 python_output, tolerance = 1e-11)
    expect_error(emsc_transform(test[, -1L, drop = FALSE], reference),
                 "feature-aligned")
    expect_error(emsc_transform(test, c(reference[-1L], Inf)), "finite")
    expect_error(emsc_fit(train, degree = ncol(train)), "at least")
})
