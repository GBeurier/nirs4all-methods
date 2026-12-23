# Portable *_select selectors: each fits its catalog selector role through the
# generic estimator roles (legacy_selectors_generated.R, generated from the
# catalog and the public header by scripts/generate_r_roles.py).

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

testthat::test_that("portable selector names fit their catalog selector roles", {
  d <- selector_data()
  specs <- n4m:::.n4m_legacy_selectors
  testthat::expect_length(specs, 25L)
  for (name in names(specs)) {
    testthat::expect_true(is.function(getExportedValue("n4m", name)), info = name)
    testthat::expect_true(startsWith(specs[[name]]$method_id, "selection."), info = name)
  }
  # The wrapper equals the role fit, with 1-based selected_indices.
  legacy <- cars_select(d$X, d$y, 3L, n_folds = 3L, n_runs = 10L, seed = 5L,
                        pretreatment = 1L)
  role <- n4m_estimator_fit(n4m_cars(n_components = 3L, n_folds = 3L, n_runs = 10L,
                                     seed = 5L, pretreatment = "autoscaling"), d$X, d$y)
  testthat::expect_equal(legacy$selected_indices, n4m_selected_indices(role))
  testthat::expect_equal(legacy$rmsecv_by_run, n4m_fit_result(role)$rmsecv_by_run)
  # n4m_method() routes the portable names to the same fit.
  routed <- n4m_method("cars_select", d$X, d$y, 3L,
                       params = list(n_folds = 3L, n_runs = 10L, seed = 5L,
                                     pretreatment = "autoscaling"))
  testthat::expect_identical(routed$selected_indices, legacy$selected_indices)
  testthat::expect_error(n4m_method("cars_select", d$X, d$y, 3L, params = list(top_k = 2L)),
                         "unsupported")
  testthat::expect_error(n4m_method("cars_select", d$X, d$y, 3L, scale_x = TRUE),
                         "preprocessing")
  # An internal-CV plan becomes the role cv = min(3, n %/% 2).
  interval <- interval_select(d$X, d$y, interval_width = 3L)
  plan <- n4m_estimator_fit(n4m_interval_select(interval_width = 3L, cv = 3L), d$X, d$y)
  testthat::expect_equal(interval$selected_indices, n4m_selected_indices(plan))
  # Position entries keep the historical 1-based convention.
  frog <- random_frog_select(d$X, d$y, 2L, top_k = 4L, n_iterations = 50L, seed = 3L)
  frog_role <- n4m_estimator_fit(n4m_random_frog(n_components = 2L, top_k = 4L,
                                                 n_iterations = 50L, seed = 3L), d$X, d$y)
  testthat::expect_equal(frog$variable_rank, n4m_fit_result(frog_role)$variable_rank + 1L)
  testthat::expect_setequal(frog$variable_rank, seq_len(ncol(d$X)))
})

testthat::test_that("the default seed of the direct selectors is 0, as in their roles", {
  d <- selector_data()
  same <- function(unseeded, zero, role) {
    testthat::expect_identical(unseeded, zero)
    fit <- n4m_estimator_fit(role, d$X, d$y)
    testthat::expect_equal(unseeded$selected_indices, n4m_selected_indices(fit))
  }
  same(uve_select(d$X, d$y), uve_select(d$X, d$y, noise_seed = 0L), n4m_uve(cv = 3L))
  same(emcuve_select(d$X, d$y), emcuve_select(d$X, d$y, noise_seed = 0L), n4m_emcuve())
  same(pso_select(d$X, d$y), pso_select(d$X, d$y, seed = 0L), n4m_pso(cv = 3L))
  same(randomization_select(d$X, d$y, alpha = 0.5),
       randomization_select(d$X, d$y, randomization_seed = 0L, alpha = 0.5),
       n4m_randomization(alpha = 0.5))
  testthat::expect_identical(n4m_method("pso_select", d$X, d$y, 2L), pso_select(d$X, d$y, 2L))
})

testthat::test_that("portable selectors refuse missing unpublished defaults and bad codes", {
  d <- selector_data()
  testthat::expect_error(wvc_select(d$X, d$y), "requires explicit top_k")
  testthat::expect_error(cars_select(d$X, d$y, pretreatment = 2L), "integer code")
  testthat::expect_error(interval_select(d$X[1:3, ], d$y[1:3], interval_width = 3L),
                         "at least 4 samples")
})
