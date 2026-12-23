# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

test_that("recursive_pls() has no prediction before the first full window", {
    set.seed(41)
    n <- 60L
    window <- 20L
    X <- matrix(stats::rnorm(n * 5L), n, 5L)
    y <- 10 + X[, 1] - 0.5 * X[, 3] + 0.1 * stats::rnorm(n)
    data <- data.frame(y = y, X)
    # With as many components as predictors, PLS is ordinary least squares.
    ols <- function(rows, new) {
        beta <- qr.solve(cbind(1, X[rows, ]), y[rows])
        as.vector(cbind(1, new) %*% beta)
    }
    fit <- recursive_pls(y ~ ., data, ncomp = 5L, window_size = window)

    expect_true(all(is.na(fit$predictions[seq_len(window)])))
    rolling <- vapply((window + 1L):n, function(i)
        ols((i - window):(i - 1L), X[i, , drop = FALSE]), 1)
    expect_equal(fit$predictions[(window + 1L):n], rolling, tolerance = 1e-9)
    expect_identical(predict(fit, data), fit$predictions)

    # Other rows get the model of the last window, for any number of rows.
    last <- (n - window + 1L):n
    new <- matrix(stats::rnorm(n * 5L), n, 5L)
    colnames(new) <- colnames(data)[-1L]
    expect_equal(predict(fit, as.data.frame(new)), ols(last, new), tolerance = 1e-9)
    expect_equal(predict(fit, as.data.frame(new[1:7, ])), ols(last, new[1:7, ]), tolerance = 1e-9)
    expect_equal(predict(fit, data[n:1, ]), ols(last, X[n:1, ]), tolerance = 1e-9)

    path <- tempfile(fileext = ".rds")
    saveRDS(fit, path)
    expect_equal(predict(readRDS(path), as.data.frame(new)), ols(last, new), tolerance = 1e-9)
})

test_that("a recursive model saved by version 1.10.0 is not used for other rows", {
    set.seed(42)
    data <- data.frame(y = stats::rnorm(40), matrix(stats::rnorm(160), 40))
    fit <- recursive_pls(y ~ ., data, ncomp = 2L, window_size = 15L)
    expected <- fit$predictions
    # 1.10.0 stored neither the training rows nor the last model, and 0 for no prediction.
    fit[c("training_rows", "last_model")] <- NULL
    fit$predictions[1:15] <- 0
    expect_warning(observed <- predict(fit, data), "training rows")
    expect_equal(observed, expected)
    expect_error(predict(fit, data[1:10, ]), "Fit it again")
})
