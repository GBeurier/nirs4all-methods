test_that("R MethodResult solver conventions match the native Python binding", {
    testthat::skip_if_not("n4m" %in% names(getLoadedDLLs()),
                          "n4m DLL not loaded")
    X <- outer(seq_len(12L), seq_len(8L),
               function(i, j) sin(i * j / 7) + i * j / 50)
    y <- 2 + X[, 2L] - 0.3 * X[, 5L]
    expected <- list(
        cppls = c(2.4782440961054117, 2.2890294509225764,
                  2.437026067885301),
        # R pls::plsr(method = "simpls", center = FALSE) after centring
        # the calibration data and appending the ridge and zero rows.
        ridge_pls = c(2.4871402565440852, 2.3124032506664176,
                      2.4566031841806821),
        continuum_regression = c(2.478244096105412,
                                 2.2890294509225764, 2.437026067885301))
    for (method in names(expected)) {
        # The ridge reference centres without scaling and uses lambda 1.
        fit <- if (method == "ridge_pls")
            n4m_method(method, X, y, 2L, list(ridge_lambda = 1),
                       scale_x = FALSE, scale_y = FALSE)
        else n4m_method(method, X, y, 2L)
        expect_equal(as.numeric(fit$predictions[1:3]), expected[[method]],
                     tolerance = 1e-12)
    }
})


test_that("direct continuum regression matches the Stone-Brooks role", {
    X <- outer(seq_len(12L), seq_len(8L),
               function(i, j) sin(i * j / 7) + i * j / 50)
    y <- 2 + X[, 2L] - 0.3 * X[, 5L]
    query <- X[seq(1L, nrow(X), by = 2L), , drop = FALSE] + 0.031
    fit <- n4m_affine_fit("continuum_regression", X, y, 2L, list(alpha = 0.35))
    role <- n4m_estimator_fit(n4m_continuum_regression(n_components = 2L, alpha = 0.35), X, y)
    expect_identical(as.numeric(predict(fit, query)), as.numeric(predict(role, query)))
    expect_error(n4m_method("continuum_regression", X, y, 2L, params = list(tau = 0.35)),
                 "alpha")
})
