test_that("marked group-sparse MethodResult predicts held-out via native model", {
  X <- outer(seq_len(21L), seq_len(12L), function(i, j)
    sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
  colnames(X) <- paste0("wl", seq_len(ncol(X)))
  Y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
  held <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
  groups <- stats::setNames(rep(0:2, each = 4L), colnames(X))
  expected <- c(1.3282844224601467, 2.271438789343851,
                0.5328424819729966)
  expect_true("group_sparse_pls" %in% n4m_affine_supported_methods())
  fit <- n4m_affine_fit("group_sparse_pls", X, Y, 2L,
    list(group_assignment = groups, keep_groups = 2L))
  expect_s3_class(fit, "n4m_affine_fit")
  expect_equal(predict(fit, held), expected, tolerance = 1e-10)
  expect_equal(as.numeric(n4m_predict(fit$native_model, held)), expected,
    tolerance = 1e-10)
  bytes <- n4m_affine_model_export(fit)
  expect_type(bytes, "raw")
  expect_equal(as.numeric(n4m_predict(n4m_model_import(bytes), held)),
    expected, tolerance = 1e-10)
  expect_error(predict(fit, held[, rev(seq_len(ncol(held))), drop = FALSE]),
    "feature names or order")
  expect_error(n4m_affine_fit("group_sparse_pls", X, Y, 2L,
    list(group_assignment = groups[-1L])), "one non-negative")
  expect_error(n4m_affine_fit("group_sparse_pls", X, Y, 2L,
    list(group_assignment = rev(groups))), "match X feature names")
  expect_error(n4m_affine_fit("group_sparse_pls", X, Y, 2L,
    list(group_assignment = groups, keep_groups = -1L)), "keep_groups")

  two_targets <- cbind(Y, 0.5 - 0.2 * X[, 4L] + 0.3 * X[, 10L])
  multi <- n4m_affine_fit("group_sparse_pls", X, two_targets, 2L,
    list(group_assignment = groups, keep_groups = 2L))
  raw_multi <- n4m_method("group_sparse_pls", X, two_targets, 2L,
    params = list(group_assignment = unname(groups), keep_groups = 2L))
  expected_multi <- sweep(held, 2L, as.numeric(raw_multi$x_mean), "-") %*%
    raw_multi$coefficients
  expected_multi <- sweep(expected_multi, 2L,
    as.numeric(raw_multi$y_mean), "+")
  expect_equal(predict(multi, held), expected_multi, tolerance = 1e-10)
  expect_equal(n4m_predict(n4m_model_import(n4m_affine_model_export(multi)),
    held), expected_multi, tolerance = 1e-10)
})

test_that("other marked affine methods predict held-out; non-affine methods refuse", {
  X <- outer(seq_len(21L), seq_len(12L), function(i, j)
    sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
  Y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
  held <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
  fitted <- n4m_affine_fit("fused_sparse_pls", X, Y, 2L)
  # Native Methods 1.7.0 applies simultaneous fused-coefficient updates.
  expected <- c(1.3369905146534617, 1.937675399275657,
                0.7538427622119368)
  expect_equal(predict(fitted, held), expected, tolerance = 1e-10)
  expect_equal(as.numeric(n4m_predict(n4m_model_import(
    n4m_affine_model_export(fitted)), held)), expected, tolerance = 1e-10)
  ridge <- n4m_affine_fit("ridge", X, Y, 2L)
  expect_equal(predict(ridge, held),
    as.numeric(n4m_predict(n4m_model_import(n4m_affine_model_export(ridge)),
      held)), tolerance = 1e-10)
  expect_length(n4m_affine_supported_methods(), 16L)
  expect_error(n4m_affine_fit("kernel_pls", X, Y, 2L),
    "unsupported affine")
})

test_that("ridge_pls and sparse_simpls have the defaults of their roles", {
  X <- outer(seq_len(21L), seq_len(8L), function(i, j)
    sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
  Y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
  held <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
  # NumPy on features divided by their SD: PLS on [X; sqrt(0.1) I] and [y - mean(y); 0],
  # and SIMPLS, because the sparsity 0.05 keeps the 8 features.
  expected <- list(
    ridge_pls = c(1.2145020937342106, 2.3674551871836544, 0.5515941605754373),
    sparse_simpls = c(1.2143693341803283, 2.373428054254558, 0.54873537654919))
  roles <- list(ridge_pls = n4m_ridge_pls(), sparse_simpls = n4m_sparse_simpls())
  for (method in names(expected)) {
    expect_equal(predict(n4m_affine_fit(method, X, Y, 2L), held),
                 expected[[method]], tolerance = 1e-10)
    expect_equal(as.numeric(predict(n4m_estimator_fit(roles[[method]], X, Y), held)),
                 expected[[method]], tolerance = 1e-10)
  }
  # The values of 1.10.
  expect_equal(predict(n4m_affine_fit("ridge_pls", X, Y, 2L,
    list(ridge_lambda = 1, scale_x = FALSE)), held),
    c(1.0198316595260775, 2.1663592175515474, 0.9217940505573636), tolerance = 1e-10)
  expect_error(n4m_affine_fit("sparse_simpls", X, Y, 2L, list(scale_x = NA)), "scale_x")
})

test_that("all 16 marked MethodResult regressors promote to native N4MM", {
  X <- outer(seq_len(21L), seq_len(12L), function(i, j)
    sin(i * j / 9) + cos(i + j / 7) + i * j / 100)
  Y <- 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L]
  held <- X[c(2L, 8L, 17L), , drop = FALSE] + 0.031
  special <- list(
    n_pls = list(mode_j = 3L, mode_k = 4L),
    mb_pls = list(block_sizes = c(6L, 6L)),
    di_pls = list(X_target = X + 0.02),
    group_sparse_pls = list(group_assignment = rep(0:2, each = 4L)))
  methods <- n4m_affine_supported_methods()
  expect_length(methods, 16L)
  for (method in methods) {
    params <- special[[method]]
    if (is.null(params)) params <- list()
    fit <- n4m_affine_fit(method, X, Y, 2L, params)
    expect_type(fit$native_model, "externalptr")
    imported <- n4m_model_import(n4m_affine_model_export(fit))
    expect_equal(predict(fit, held),
                 as.numeric(n4m_predict(imported, held)),
                 tolerance = 1e-10)
  }
})
