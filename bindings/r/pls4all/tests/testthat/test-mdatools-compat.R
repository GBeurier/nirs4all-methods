# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

skip_if_no_libn4m <- function() {
    so <- tryCatch(getLoadedDLLs()[["pls4all"]], error = function(e) NULL)
    if (is.null(so)) testthat::skip("n4m DLL not loaded")
}

mdatools_compat_data <- function(n = 45, p = 9, seed = 20) {
    set.seed(seed)
    X <- matrix(stats::rnorm(n * p), n, p)
    y <- 2 * X[, 2] - X[, 5] + 0.05 * stats::rnorm(n)
    list(X = X, y = y)
}

test_that("pls_mdatools() fits matrix-oriented NIRS workflow", {
    skip_if_no_libn4m()
    xy <- mdatools_compat_data()
    fit <- pls_mdatools(xy$X, xy$y, ncomp = 3L, cv = 3L)
    expect_s3_class(fit, "n4m_mdatools_pls")
    expect_named(fit$calres, c("y.pred", "residuals", "rmse"))
    expect_named(fit$cvres, c("y.pred", "rmse"))
    preds <- predict(fit, x = xy$X)
    expect_length(preds, nrow(xy$X))
    expect_lt(sqrt(mean((preds - xy$y) ^ 2)), 0.2)
})

test_that("pls() dispatches matrix calls to the mdatools-compatible path", {
    skip_if_no_libn4m()
    xy <- mdatools_compat_data(seed = 21)
    fit <- pls(xy$X, xy$y, ncomp = 2L, method = "simpls")
    expect_s3_class(fit, "n4m_mdatools_pls")
    preds <- predict(fit, x = xy$X)
    expect_length(preds, nrow(xy$X))
})

test_that("mdatools-compatible prediction works when only final component is stored", {
    skip_if_no_libn4m()
    xy <- mdatools_compat_data(seed = 23)
    fit <- pls_mdatools(xy$X, xy$y, ncomp = 2L, fit_components = FALSE)
    preds <- predict(fit, x = xy$X, ncomp = 2L)
    expect_length(preds, nrow(xy$X))
    expect_error(predict(fit, x = xy$X, ncomp = 1L),
                 "requested ncomp was not fitted")
})

test_that("pls_mdatools() supports exclusions and external test results", {
    skip_if_no_libn4m()
    xy <- mdatools_compat_data(seed = 22)
    fit <- pls_mdatools(xy$X, xy$y, ncomp = 2L,
                        exclcols = 1L,
                        x.test = xy$X[1:5, , drop = FALSE],
                        y.test = xy$y[1:5])
    expect_s3_class(fit, "n4m_mdatools_pls")
    expect_named(fit$testres, c("y.pred", "residuals", "rmse"))
})

# PLS with one response in base R: least squares on the first k Krylov vectors.
base_pls <- function(X, y, k) {
    Xc <- sweep(X, 2L, colMeans(X))
    S <- crossprod(Xc)
    K <- matrix(0, ncol(X), k)
    v <- crossprod(Xc, y - mean(y))
    for (i in seq_len(k)) {
        v <- v - K %*% crossprod(K, v)
        v <- v - K %*% crossprod(K, v)
        K[, i] <- v / sqrt(sum(v ^ 2))
        v <- S %*% K[, i]
    }
    beta <- K %*% solve(crossprod(K, S %*% K), crossprod(K, crossprod(Xc, y - mean(y))))
    function(new) as.vector(sweep(new, 2L, colMeans(X)) %*% beta) + mean(y)
}

scattered_spectra <- function(n = 45, p = 9, seed = 31) {
    set.seed(seed)
    X <- matrix(stats::rnorm(n * p), n, p) + rep(seq_len(p), each = n)
    y <- 2 * X[, 2] - X[, 5] + 0.05 * stats::rnorm(n)
    list(X = X * stats::runif(n, 0.6, 1.6), y = y, train = 1:30, new = 31:45)
}

test_that("predict() applies prep and exclcols to new rows", {
    d <- scattered_spectra()
    scale_rows <- function(x) x / apply(x, 1L, stats::sd) + 1
    train <- d$X[d$train, ]
    new <- d$X[d$new, ]

    fit <- pls_mdatools(train, d$y[d$train], ncomp = 3L, prep = scale_rows,
                        x.test = new, y.test = d$y[d$new])
    expected <- base_pls(scale_rows(train), d$y[d$train], 3L)(scale_rows(new))
    expect_equal(as.vector(predict(fit, new)), expected, tolerance = 1e-10)
    expect_equal(as.vector(predict(fit, as.data.frame(new))), expected, tolerance = 1e-10)
    expect_equal(as.vector(fit$testres$y.pred), expected, tolerance = 1e-10)
    expect_equal(fit$testres$rmse, sqrt(mean((d$y[d$new] - expected) ^ 2)), tolerance = 1e-10)

    both <- pls_mdatools(train, d$y[d$train], ncomp = 3L, prep = scale_rows,
                         exclcols = c(1L, 9L))
    kept <- 2:8
    expected <- base_pls(scale_rows(train[, kept]), d$y[d$train], 3L)(scale_rows(new[, kept]))
    expect_equal(as.vector(predict(both, new)), expected, tolerance = 1e-10)
    # Rows without the excluded columns were the only accepted form in 1.10.0.
    expect_equal(as.vector(predict(both, new[, kept])), expected, tolerance = 1e-10)
    expect_error(predict(both, new[, 1:4]), "4 features")

    path <- tempfile(fileext = ".rds")
    saveRDS(both, path)
    expect_equal(predict(readRDS(path), new), predict(both, new))
})

test_that("a model saved by version 1.10.0 still predicts treated rows", {
    d <- scattered_spectra(seed = 32)
    scale_rows <- function(x) x / apply(x, 1L, stats::sd) + 1
    fit <- pls_mdatools(d$X[d$train, ], d$y[d$train], ncomp = 3L, prep = scale_rows)
    expected <- predict(fit, d$X[d$new, ])
    fit[c("prep", "n_features_raw")] <- NULL  # fields that 1.10.0 did not store
    expect_warning(observed <- predict(fit, scale_rows(d$X[d$new, ])), "without its `prep`")
    expect_equal(observed, expected, tolerance = 1e-14)
})
