# Defaults that the R wrappers have published since 1.10.0. Some differ from the
# defaults of the n4m_* role constructors. Both are valid settings, so a change
# of either is a change of published results.

data <- local({
  set.seed(3)
  latent <- matrix(rnorm(240), 80)
  X <- sweep(latent %*% matrix(rnorm(72), 3), 2, seq(0.2, 3, length.out = 24), "*") +
    0.1 * matrix(rnorm(80 * 24), 80)
  list(X = X, y = 10 * as.numeric(latent %*% c(1, -0.5, 0.25)) + 0.05 * rnorm(80))
})

test_that("signature defaults are the published ones", {
  published <- list(
    ridge_fit = list(ridge_lambda = 1), ridge_pls_fit = list(ridge_lambda = 1),
    ridge_pls = list(ridge_lambda = 1), robust_pls_fit = list(huber_k = 1.345, max_irls_iter = 20L),
    recursive_pls_fit = list(window_size = 50L), lw_pls_fit = list(n_neighbors = 30L),
    gpr_pls_fit = list(length_scale = 1, noise_level = 1e-4), pds_fit = list(window_half_width = 2L),
    savgol_transform = list(polyorder = 3L), n4m_splitter_run = list(n_splits = 3L),
    factor_association_exact = list(max_arrangements = 10000000L))
  for (name in names(published))
    expect_equal(formals(getExportedValue("n4m", name))[names(published[[name]])],
                 published[[name]], info = name)
})

test_that("omitted parameters are the published ones", {
  published <- list(
    ridge_pls = list(ridge_lambda = 1), robust_pls = list(huber_k = 1.345, max_irls_iter = 20L),
    recursive_pls = list(window_size = 50L), lw_pls = list(n_neighbors = 30L),
    gpr_pls = list(length_scale = 1, noise_level = 1e-4), sparse_simpls = list(sparsity_lambda = 0.05))
  for (name in names(published))
    expect_equal(n4m_method(name, data$X, data$y, 2L)$predictions,
                 n4m_method(name, data$X, data$y, 2L, params = published[[name]])$predictions,
                 info = name)
})

test_that("default fits centre and do not scale", {
  X <- scale(data$X, scale = FALSE)
  y <- data$y - mean(data$y)
  ridge <- X %*% solve(crossprod(X) + diag(24), crossprod(X, y)) + mean(data$y)
  expect_equal(as.numeric(ridge_fit(data$X, data$y)$predictions), as.numeric(ridge), tolerance = 1e-8)
  # With one response, PLS predictions are the projection on the Krylov space of X'X and X'y.
  directions <- cbind(crossprod(X, y), crossprod(X) %*% crossprod(X, y))
  pls <- qr.fitted(qr(X %*% directions), y) + mean(data$y)
  for (fit in list(sparse_simpls_fit(data$X, data$y, 2L, sparsity_lambda = 0),
                   ridge_pls_fit(data$X, data$y, 2L, ridge_lambda = 0)))
    expect_equal(as.numeric(fit$predictions), as.numeric(pls), tolerance = 1e-8)
})
