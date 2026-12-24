spectra <- function() {
  set.seed(3)
  latent <- matrix(rnorm(135), 45)
  X <- latent %*% matrix(rnorm(72), 3) + 0.1 * matrix(rnorm(45 * 24), 45)
  y <- as.numeric(latent %*% c(1, -0.5, 0.25)) + 0.05 * rnorm(45)
  list(X = X, y = y, labels = as.integer(cut(y, 3)) - 1L)
}

test_that("sparse_pls_da_fit uses its threshold", {
  data <- spectra()
  fits <- lapply(c(0, 0.5, 0.9), function(eta)
    sparse_pls_da_fit(data$X, data$labels, 2L, sparsity_lambda = eta)$coefficients)
  dropped <- vapply(fits, function(beta) sum(rowSums(abs(beta)) == 0), numeric(1))
  expect_equal(dropped[1], 0)
  expect_gt(dropped[3], dropped[1])
  expect_gt(max(abs(fits[[2]] - fits[[1]])), 1e-3)
  expect_error(sparse_pls_da_fit(data$X, data$labels, 2L, sparsity_lambda = -1),
               "sparsity_lambda")
  expect_error(sparse_pls_da_fit(data$X, data$labels + 1L, 2L), "class 0 has no labels")
})

test_that("sparse_pls_da_fit gives the discriminant of the spls package", {
  labels <- (0:29) %% 3L
  X <- outer(1:30, 1:12, function(i, j) sin(0.7 * i * j) + cos(0.3 * i + j) * j / 4)
  for (k in 1:3) X[, k] <- X[, k] + 2 * (labels == k - 1)
  # First two rows of the linear discriminants (moment covariance, empirical priors) on the scores of
  # spls::splsda(X, labels, K = 2, eta = eta), spls 2.3.2, eps = 1e-10, maxstep = 5000.
  expected <- list(
    list(0.05, 3, c(3.3199232259, -12.3015202591, -8.2676453824,
                    -10.9033401768, 6.7313030956, -13.0772053344)),
    list(0.5, 8, c(0.8866394027, -3.6500310607, -11.4115276919,
                   -5.5932606068, 6.3578827124, -14.9395414555)),
    list(0.8, 9, c(1.0324213341, -7.2290135373, -9.1477088873,
                   -5.5555377124, 6.5245983644, -16.3133617426)))
  # The field predictions holds class indicators, so the decision values come from the coefficients.
  centred <- sweep(X, 2, colMeans(X))[1:2, ]
  for (case in expected) {
    fit <- sparse_pls_da_fit(X, labels, 2L, sparsity_lambda = case[[1]])
    expect_equal(sum(rowSums(abs(fit$coefficients)) == 0), case[[2]])
    values <- sweep(centred %*% fit$coefficients, 2, fit$y_mean, "+")
    expect_lt(max(abs(as.numeric(t(values)) - case[[3]])), 1e-8)
  }
  expect_identical(sparse_pls_da_fit(X, labels, 2L)$coefficients,
                   sparse_pls_da_fit(X, labels, 2L, sparsity_lambda = 0.05)$coefficients)
})

test_that("MB-PLS scales the responses with scale_y", {
  X <- outer(1:30, 1:12, function(i, j) sin(0.7 * i * j) + cos(0.3 * i + j) * j / 4)
  Y <- cbind(a = X[, 1] + X[, 7] + 0.1 * sin((1:30)^2), b = 100 * X[, 2] + cos(5 * (1:30)))
  blocks <- c(4L, 8L)
  # First two rows of a NumPy calculation: PLS2 on the blocks divided by the root
  # of their width, on the centred (and scaled) responses, back in their units.
  expected <- list(
    "FALSE" = c(-0.901655360655, 47.759052348898, -0.419791085003, -17.189178048957),
    "TRUE" = c(0.481912299338, -43.159306869847, 0.668663444932, -68.504371549762))
  for (scale_y in c(FALSE, TRUE)) {
    fit <- mb_pls_fit(X, Y, 2L, blocks, scale_y = scale_y)
    expect_lt(max(abs(as.numeric(t(fit$predictions[1:2, ])) -
                        expected[[as.character(scale_y)]])), 1e-9)
    affine <- sweep(X %*% fit$coefficients, 2, as.numeric(fit$intercept), "+")
    expect_lt(max(abs(affine - fit$predictions)), 1e-9)
    by_flag <- n4m_method("mb_pls", X, Y, 2L, params = list(block_sizes = blocks),
                          scale_y = scale_y)
    by_param <- n4m_method("mb_pls", X, Y, 2L,
                           params = list(block_sizes = blocks, scale_y = scale_y))
    for (other in list(by_flag, by_param))
      expect_lt(max(abs(other$coefficients - fit$coefficients)), 1e-9)
  }
  # The formula interface uses SIMPLS: compare with its own fit of scaled responses.
  by_formula <- function(Y, ...)
    mb_pls(cbind(a, b) ~ ., data.frame(Y, X), ncomp = 2L, block_sizes = blocks, ...)$coefficients
  units <- apply(Y, 2, sd)
  expect_lt(max(abs(by_formula(Y, scale_y = TRUE) -
                      sweep(by_formula(sweep(Y, 2, units, "/")), 2, units, "*"))), 1e-9)
  expect_gt(max(abs(by_formula(Y, scale_y = TRUE) - by_formula(Y))), 1e-3)
  expect_identical(mb_pls_fit(X, Y, 2L, blocks)$coefficients,
                   mb_pls_fit(X, Y, 2L, blocks, scale_y = FALSE)$coefficients)
  model <- n4m_affine_fit("mb_pls", X, Y, 2L, list(block_sizes = blocks, scale_y = TRUE))
  expect_lt(max(abs(as.numeric(t(predict(model, X[1:2, ]))) - expected[["TRUE"]])), 1e-9)
  expect_error(mb_pls_fit(X, Y, 2L, blocks, scale_y = NA), "scale_y")
  expect_error(n4m_method("mb_pls", X, Y, 2L, params = list(block_sizes = blocks, scale_y = 2)),
               "scale_y")
})
