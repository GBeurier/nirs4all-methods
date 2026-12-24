test_that("AOM-PLS and POP-PLS return prediction matrices", {
    set.seed(42)
    X <- matrix(rnorm(36 * 18), nrow = 36)
    Y <- as.numeric(0.7 * X[, 1] - 0.2 * X[, 2] + rnorm(36, sd = 0.05))

    aom <- aom_pls(X, Y, max_components = 2L, n_operators = 4L, cv = 3L)
    expect_named(aom, c("predictions", "operator_kinds", "operator_scores",
                        "rmse_curves", "selected_operator_index",
                        "selected_n_components", "n_operators",
                        "max_components", "best_score"))
    expect_equal(dim(aom$predictions), c(nrow(X), 1L))
    expect_true(aom$selected_operator_index >= 1L)
    expect_true(aom$selected_n_components >= 1L)
    expect_equal(dim(aompls(X, Y, max_components = 2L,
                            n_operators = 4L, cv = 3L)$predictions),
                 c(nrow(X), 1L))

    pop <- pop_pls(X, Y, max_components = 2L, n_operators = 4L, cv = 3L)
    expect_named(pop, c("predictions", "operator_kinds",
                        "selected_operator_indices", "component_scores",
                        "prefix_scores", "selected_n_components",
                        "n_operators", "max_components", "best_score"))
    expect_equal(dim(pop$predictions), c(nrow(X), 1L))
    expect_true(all(pop$selected_operator_indices >= 1L))
    expect_true(pop$selected_n_components >= 1L)
    expect_equal(dim(poppls(X, Y, max_components = 2L,
                            n_operators = 4L, cv = 3L)$predictions),
                 c(nrow(X), 1L))
})

test_that("AOM-PLS and POP-PLS have the defaults of the AOM paper", {
    set.seed(7)
    X <- matrix(rnorm(40 * 24), nrow = 40)
    Y <- as.numeric(X[, 1] - 0.5 * X[, 3] + rnorm(40, sd = 0.05))
    expect_identical(aom_pls(X, Y), aom_pls(X, Y, 15L, 9L, 5L))
    expect_identical(pop_pls(X, Y), pop_pls(X, Y, 15L, 9L, 5L))
    expect_equal(as.numeric(aom_pls(X, Y)$predictions),
                 as.numeric(predict(n4m_estimator_fit(n4m_aom_pls(), X, Y), X)), tolerance = 1e-10)
    expect_equal(as.numeric(pop_pls(X, Y)$predictions),
                 as.numeric(predict(n4m_estimator_fit(n4m_pop_pls(), X, Y), X)), tolerance = 1e-10)
})
