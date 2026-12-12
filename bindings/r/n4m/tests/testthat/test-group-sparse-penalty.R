test_that("direct group PLS matches the role and the sgPLS primary", {
    set.seed(42)
    X <- matrix(rnorm(240L), ncol = 8L)
    Y <- cbind(X[, 1L] + 0.3 * X[, 8L], X[, 4L] + 0.3 * X[, 2L])
    query <- matrix(rnorm(56L), ncol = 8L)
    groups <- rep(0:3, each = 2L)
    keep <- c(2L, 1L)
    direct <- n4m_affine_fit("group_sparse_pls", X, Y, 2L,
                            list(group_assignment = groups, keep_groups = keep))
    role <- n4m_estimator_fit(n4m_group_sparse_pls(n_components = 2L, keep_groups = keep),
                              X, Y, feature_groups = groups)
    expect_identical(as.numeric(predict(direct, query)),
                     as.numeric(predict(role, query)))
    testthat::skip_if_not_installed("sgPLS")
    ref <- sgPLS::gPLS(X, Y, ncomp = 2L, keepX = keep, ind.block.x = c(2L, 4L, 6L))
    expected <- predict(ref, query)$predict[, , 2L]
    expect_true(all(abs(predict(direct, query) - expected) <= 1e-12 + 1e-10 * abs(expected)))
})

test_that("gPLS requires group counts in place of the old penalty", {
    X <- matrix(seq_len(32L), ncol = 4L)
    groups <- c(0L, 0L, 1L, 1L)
    expect_error(n4m_method("group_sparse_pls", X, X[, 1L], 2L,
                            params = list(group_assignment = groups, group_lambda = 0.2)),
                 "keep_groups")
    expect_error(group_sparse_pls_fit(X, X[, 1L], 2L, groups, keep_groups = 0.2),
                 "keep_groups")
})
