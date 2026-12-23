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
})

test_that("sparse_pls_da_fit gives the coefficients of the spls package", {
  labels <- (0:29) %% 3L
  X <- outer(1:30, 1:12, function(i, j) sin(0.7 * i * j) + cos(0.3 * i + j) * j / 4)
  for (k in 1:3) X[, k] <- X[, k] + 2 * (labels == k - 1)
  # First two rows of predict(spls::spls(X, diag(3)[labels + 1, ], K = 2, eta = eta), X),
  # spls 2.3.2, eps = 1e-10, maxstep = 5000.
  expected <- list(
    list(0.05, 3, c(0.9970298857, 0.1994212089, -0.1964510946,
                    0.2718802760, 0.9937053051, -0.2655855811)),
    list(0.5, 8, c(0.8030858736, 0.3514304476, -0.1545163213,
                   0.1655224506, 1.0317909577, -0.1973134084)),
    list(0.8, 9, c(0.9235299047, 0.2375653487, -0.1610952533,
                   0.3655690720, 0.9199726966, -0.2855417685)))
  # The field predictions holds class indicators, so the decision values come from the coefficients.
  centred <- sweep(X, 2, colMeans(X))[1:2, ]
  for (case in expected) {
    fit <- sparse_pls_da_fit(X, labels, 2L, sparsity_lambda = case[[1]])
    expect_equal(sum(rowSums(abs(fit$coefficients)) == 0), case[[2]])
    values <- 1 / 3 + centred %*% fit$coefficients
    expect_lt(max(abs(as.numeric(t(values)) - case[[3]])), 1e-9)
  }
  expect_identical(sparse_pls_da_fit(X, labels, 2L)$coefficients,
                   sparse_pls_da_fit(X, labels, 2L, sparsity_lambda = 0.05)$coefficients)
})
