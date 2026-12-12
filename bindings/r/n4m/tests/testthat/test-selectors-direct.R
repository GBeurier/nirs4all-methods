# Direct selectors over the published implementations (Methods 1.7.0): the
# published parameters plus a SplitMix64 seed, through n4m_method().

selector_data <- function() {
  set.seed(7)
  X <- matrix(stats::rnorm(30 * 12), 30, 12)
  y <- X[, 2] - 0.7 * X[, 5] + 0.4 * X[, 9] + 0.05 * stats::rnorm(30)
  list(X = X, y = y)
}

expect_selection <- function(res, p) {
  testthat::expect_true(is.list(res))
  idx <- res$selected_indices
  testthat::expect_true(length(idx) >= 1L)
  testthat::expect_true(all(idx >= 1 & idx <= p))
  testthat::expect_identical(anyDuplicated(idx), 0L)
}

testthat::test_that("direct stochastic selectors run with their published parameters", {
  d <- selector_data()
  p <- ncol(d$X)
  runs <- list(
    bve = function(seed) bve_select(d$X, d$y, 2L, seed = seed),
    rep = function(seed) rep_select(d$X, d$y, 2L, n_repeats = 2L, seed = seed),
    ipw = function(seed) ipw_select(d$X, d$y, 2L, n_iterations = 5L, seed = seed),
    st = function(seed) st_select(d$X, d$y, 2L, shrink = c(0.1, 0.5), n_segments = 5L,
                                  seed = seed),
    cars = function(seed) cars_select(d$X, d$y, 2L, n_runs = 10L, seed = seed),
    random_frog = function(seed) random_frog_select(d$X, d$y, 2L, top_k = 4L,
                                                    n_iterations = 200L, seed = seed),
    scars = function(seed) scars_select(d$X, d$y, 2L, n_loops = 5L, n_monte_carlo = 10L,
                                        seed = seed),
    ga = function(seed) ga_select(d$X, d$y, population_size = 10L, max_variables = 6L,
                                  initial_variables_mean = 3, backward_frequency = 10L,
                                  n_runs = 2L, max_components = 3L, n_evaluations = 30L,
                                  seed = seed),
    vissa = function(seed) vissa_select(d$X, d$y, 2L, n_submodels = 100L, ratio = 0.1,
                                        seed = seed),
    uve = function(seed) uve_select(d$X, d$y, 2L, noise_seed = seed),
    emcuve = function(seed) emcuve_select(d$X, d$y, 2L, noise_seed = seed, n_ensembles = 3L)
  )
  for (name in names(runs)) {
    first <- runs[[name]](3L)
    expect_selection(first, p)
    testthat::expect_identical(runs[[name]](3L)$selected_indices, first$selected_indices,
                               info = name)
  }
})

testthat::test_that("enumerated selector parameters take their catalog names", {
  d <- selector_data()
  testthat::expect_error(cars_select(d$X, d$y, 2L, pretreatment = "unit"), "pretreatment")
  auto <- cars_select(d$X, d$y, 2L, pretreatment = "autoscaling", lv_rule = "minimum",
                      cv_order = "original", n_runs = 10L)
  expect_selection(auto, ncol(d$X))
  testthat::expect_identical(
    cars_select(d$X, d$y, 2L, pretreatment = 1L, lv_rule = 1L, cv_order = 2L,
                n_runs = 10L)$selected_indices,
    auto$selected_indices)
})

testthat::test_that("EMCUVE's seeded direct and generic routes agree", {
  d <- selector_data()
  for (mode in c("abs_max", "max_abs")) {
    direct <- emcuve_select(d$X, d$y, noise_seed = 3L, n_ensembles = 3L,
                           sample_size = 21L, n_runs = 12L, threshold_mode = mode)
    est <- n4m_emcuve(noise_seed = 3L, n_ensembles = 3L, sample_size = 21L,
                      n_runs = 12L, threshold_mode = mode)
    fit <- n4m_fit_result(n4m_estimator_fit(est, d$X, d$y))
    # Generic diagnostics preserve the native zero-based indices.
    testthat::expect_equal(direct$selected_indices, fit$selected_indices + 1, tolerance = 0)
    for (field in c("mean_real_stability_scores", "vote_frequencies", "noise_thresholds")) {
      testthat::expect_equal(as.numeric(direct[[field]]), as.numeric(fit[[field]]),
                             tolerance = 0)
    }
  }
})
