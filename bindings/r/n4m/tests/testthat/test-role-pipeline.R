# Native role pipelines (ABI 2.14): R facade, strict inputs and the shared
# role-pipeline fixture written by the Python binding.
source(testthat::test_path("fixture-role-pipeline.R"))

rp <- role_pipeline_fixture
# Fixture outputs come from Linux x86-64; kernels drift by a few ulps on other
# platforms, so replays compare at 1e-9 (the exported bytes stay identical).
replay_tol <- 1e-9
refit_tol <- 1e-9

hex_to_raw <- function(hex) {
  as.raw(strtoi(substring(hex, seq(1, nchar(hex), 2), seq(2, nchar(hex), 2)), 16L))
}
states_of <- function(hexes) lapply(hexes, hex_to_raw)
named <- function(X, names = rp$feature_names) {
  colnames(X) <- names
  X
}

toy <- function(n = 40, p = 8) {
  set.seed(3)
  X <- matrix(2 + stats::rnorm(n * p), n, p)
  list(X = X, y = drop(X %*% stats::rnorm(p)))
}

testthat::test_that("the recipe is validated natively", {
  testthat::expect_error(n4m_role_pipeline(list()), "at least one step")
  testthat::expect_error(
    n4m_role_pipeline(list("models.regularized.ridge", "models.regularized.ridge")),
    "only the last step")
})

testthat::test_that("a fitted pipeline matches the chain run by hand", {
  d <- toy()
  steps <- list("preprocessing.scatter.snv",
                list(method_id = "models.pls.pls_regression", params = list(n_components = 3L)),
                list(class = "n4m:models.regularized.ridge"))
  fit <- n4m_estimator_fit(n4m_role_pipeline(steps), d$X, d$y)
  snv <- n4m_estimator_fit(n4m_snv(), d$X)
  pls <- n4m_estimator_fit(n4m_pls_regression(n_components = 3L),
                           n4m_estimator_transform(snv, d$X), d$y)
  scores <- n4m_estimator_transform(pls, n4m_estimator_transform(snv, d$X))
  ridge <- n4m_estimator_fit(n4m_ridge(), scores, d$y)
  testthat::expect_identical(predict(fit, d$X), predict(ridge, scores))
  testthat::expect_identical(n4m_estimator_transform(fit, d$X), scores)
  info <- n4m_role_pipeline_steps(fit)
  testthat::expect_identical(info$role, c("transformer", "transformer", "regressor"))
  testthat::expect_identical(info$state_index, 0:2)
  # Native step traits: SNV keeps column positions, a PLS projection does not.
  testthat::expect_identical(info$column_aligned, c(TRUE, FALSE, FALSE))
  testthat::expect_identical(info$affine, c(FALSE, TRUE, TRUE))
})

testthat::test_that("one step's fit result is read from its state alone", {
  d <- toy()
  axis <- seq(1100, by = 25, length.out = ncol(d$X))
  steps <- list(list(method_id = "preprocessing.resampling.resampler",
                     params = list(target_wavelengths = c(1110, 1200, 1260))),
                "models.pls.kernel")
  fit <- n4m_estimator_fit(n4m_role_pipeline(steps), d$X, d$y, axis = axis)
  alone <- n4m_estimator_fit(n4m_resampler(target_wavelengths = c(1110, 1200, 1260)),
                             d$X, axis = axis)
  testthat::expect_identical(n4m_role_pipeline_fit_result(fit, 1), n4m_fit_result(alone))
  # The kernel PLS state keeps training rows and is never serialized here.
  testthat::expect_error(n4m_role_pipeline_fit_result(fit, 2), "keeps training rows")
  testthat::expect_error(n4m_role_pipeline_fit_result(fit, 3), "index of one pipeline step")
  snv <- n4m_estimator_fit(n4m_role_pipeline(list("preprocessing.scatter.snv", "models.regularized.ridge")),
                           d$X, d$y)
  testthat::expect_null(n4m_role_pipeline_fit_result(snv, 1))
})

testthat::test_that("targets are never recycled", {
  d <- toy()
  pipe <- n4m_role_pipeline(list("models.regularized.ridge"))
  testthat::expect_error(n4m_estimator_fit(pipe, d$X, d$y[1:20]), "20 values; X has 40 rows")
  testthat::expect_error(n4m_estimator_fit(pipe, d$X, 7), "1 values; X has 40 rows")
  testthat::expect_error(n4m_estimator_fit(pipe, d$X, matrix(d$y[1:20], 20)), "20 rows; X has 40")
  testthat::expect_error(n4m_estimator_fit(pipe, d$X, as.character(d$y)), "numeric vector or matrix")
  cls <- n4m_role_pipeline(list("models.classification.pls_lda"))
  testthat::expect_error(n4m_estimator_fit(cls, d$X, rep(c("a", "b"), 10)), "vector of 40 values")
  testthat::expect_error(n4m_estimator_fit(pipe, d$X, d$y, groups = seq_len(40)),
                         "not used by any step of the pipeline 'groups'")
})

testthat::test_that("column names are checked and training rows need an opt-in", {
  d <- toy()
  X <- named(d$X, paste0("w", 1:8))
  fit <- n4m_estimator_fit(n4m_role_pipeline(list("preprocessing.scatter.snv", "models.pls.kernel")),
                           X, d$y)
  testthat::expect_identical(predict(fit, X), predict(fit, d$X))  # positional arrays
  testthat::expect_error(predict(fit, X[, 8:1]), "the columns are reordered")
  testthat::expect_error(predict(fit, X[, -1]), "7 columns; the pipeline was fitted on 8")
  testthat::expect_identical(n4m_role_pipeline_steps(fit)$contains_training_rows, c(FALSE, TRUE))
  testthat::expect_error(n4m_role_pipeline_export(fit), "state retains training rows")
  states <- n4m_role_pipeline_export(fit, allow_training_rows = TRUE)
  back <- n4m_role_pipeline_import(fit$steps, states, feature_names = paste0("w", 1:8))
  testthat::expect_identical(predict(back, X), predict(fit, X))
  path <- tempfile(fileext = ".rds")
  saveRDS(fit, path)
  testthat::expect_identical(predict(readRDS(path), X), predict(fit, X))
})

testthat::test_that("the shared fixture's pipelines replay and refit identically", {
  reg <- rp$regression
  fit <- n4m_role_pipeline_import(reg$steps, states_of(reg$states), feature_names = rp$feature_names)
  testthat::expect_equal(predict(fit, named(rp$x_test)), reg$predict, tolerance = replay_tol)
  testthat::expect_equal(n4m_estimator_transform(fit, rp$x_test), reg$transform,
                         tolerance = replay_tol)
  exported <- n4m_role_pipeline_export(fit)
  testthat::expect_identical(vapply(exported, `[[`, "", "method_id"), reg$state_methods)
  for (i in seq_along(exported)) {
    testthat::expect_true(assert_n4me_reexport_equivalent(states_of(reg$states)[[i]], exported[[i]]$n4me))
  }
  refit <- n4m_estimator_fit(n4m_role_pipeline(reg$steps), named(rp$x_train), rp$y_train)
  testthat::expect_equal(predict(refit, rp$x_test), reg$predict, tolerance = refit_tol)

  cls <- rp$classification
  fit <- n4m_role_pipeline_import(cls$steps, states_of(cls$states),
                                  feature_names = rp$feature_names, class_names = cls$class_names)
  testthat::expect_identical(as.character(predict(fit, rp$x_test)), cls$predict)
  testthat::expect_equal(unname(predict(fit, rp$x_test, type = "decision")), cls$decision_function,
                         tolerance = replay_tol)
  refit <- n4m_estimator_fit(n4m_role_pipeline(cls$steps), rp$x_train, rp$labels_train)
  testthat::expect_identical(as.character(predict(refit, rp$x_test)), cls$predict)
})

testthat::test_that("the shared fixture's negative cases are refused alike", {
  reg <- rp$regression
  fitted <- n4m_role_pipeline_import(reg$steps, states_of(reg$states),
                                     feature_names = rp$feature_names)
  for (case in rp$cases) {
    if (case$stage == "fit") {
      fit <- n4m_estimator_fit(n4m_role_pipeline(case$steps), rp$x_train, rp[[case$y]])
      testthat::expect_equal(predict(fit, rp$x_test), case$predict, tolerance = refit_tol,
                             label = case$name)
      next
    }
    run <- switch(case$stage,
      create = function() n4m_role_pipeline(case$steps),
      import = function() n4m_role_pipeline_import(case$steps, states_of(case$states)),
      predict = function() {
        names <- if (isTRUE(case$drop_last_column)) rp$feature_names[-12] else case$feature_names
        predict(fitted, named(rp$x_test[, seq_along(names)], names))
      },
      export = function() {
        n4m_role_pipeline_export(
          n4m_estimator_fit(n4m_role_pipeline(case$steps), rp$x_train, rp[[case$y]]))
      })
    testthat::expect_error(run(), case$message, fixed = TRUE, label = case$name)
  }
})

testthat::test_that("n4m_role_pipeline_info exposes width, column names and classes", {
  set.seed(1)
  X <- matrix(stats::rnorm(400), 80, 5, dimnames = list(NULL, paste0("w", 1:5)))
  y <- factor(sample(c("a", "b"), 80, TRUE))
  fit <- n4m_estimator_fit(n4m_role_pipeline(list("preprocessing.scatter.snv",
                                                  "models.classification.pls_qda")), X, y)
  info <- n4m_role_pipeline_info(fit)
  testthat::expect_identical(info$n_features, 5L)
  testthat::expect_identical(info$feature_names, paste0("w", 1:5))
  testthat::expect_identical(info$classes, c("a", "b"))
  testthat::expect_identical(n4m_classes(fit), c("a", "b"))
  testthat::expect_identical(info$label_names, c("a", "b"))
  testthat::expect_identical(nrow(info$steps), 2L)
  reg <- n4m_estimator_fit(n4m_role_pipeline(list("models.pls.cppls")), X, stats::rnorm(80))
  testthat::expect_null(n4m_role_pipeline_info(reg)$classes)
})

testthat::test_that("the shared fixture's label cases are refused alike", {
  # JSON has no NaN / infinity: `inject` puts one at position `at` (0-based).
  injected <- function(values, case) {
    if (!is.null(case$inject)) {
      values[[case$inject$at + 1L]] <- if (case$inject$value == "inf") Inf else NaN
    }
    values
  }
  for (case in rp$label_cases) {
    if (case$stage == "fit") {
      labels <- injected(case$labels, case)
      testthat::expect_error(
        n4m_estimator_fit(n4m_role_pipeline(rp$classification$steps), rp$x_train, labels),
        case$message, fixed = TRUE, label = case$name)
      # The estimator-level classifiers encode labels the same way.
      testthat::expect_error(n4m_estimator_fit(n4m_pls_lda(), rp$x_train, labels),
                             case$message, fixed = TRUE, label = case$name)
      next
    }
    source <- rp[[case$pipeline]]
    load <- function() {
      n4m_role_pipeline_import(source$steps, states_of(source$states),
                               class_names = injected(case$class_names, case))
    }
    if (isTRUE(case$accept)) {
      testthat::expect_identical(as.character(predict(load(), rp$x_test)), source$predict,
                                 label = case$name)
    } else {
      testthat::expect_error(load(), case$message, fixed = TRUE, label = case$name)
    }
  }
})

testthat::test_that("non-integer numeric labels become a label table", {
  cls <- rp$classification
  labels <- c(high = 2.5, low = 0.5, mid = 1.5)[rp$labels_train]
  fit <- n4m_estimator_fit(n4m_role_pipeline(cls$steps), rp$x_train, unname(labels))
  testthat::expect_identical(n4m_role_pipeline_info(fit)$label_names, c(0.5, 1.5, 2.5))
  back <- n4m_role_pipeline_import(cls$steps, n4m_role_pipeline_export(fit),
                                   class_names = n4m_role_pipeline_info(fit)$label_names)
  testthat::expect_identical(predict(back, rp$x_test), predict(fit, rp$x_test))
})

testthat::test_that("pipeline fit inputs are converted as strictly as the estimators'", {
  d <- toy()
  weighted <- list("models.regularized.weighted_pls")
  testthat::expect_error(n4m_estimator_fit(n4m_role_pipeline(weighted), d$X, d$y,
                                           sample_weight = matrix(1, 20, 2)),
                         "sample_weight must be a vector")
  testthat::expect_error(n4m_estimator_fit(n4m_role_pipeline(weighted), d$X, d$y,
                                           sample_weight = array(1, c(40, 1, 1))),
                         "sample_weight must be a vector")
  ridge <- n4m_role_pipeline(list("models.regularized.ridge"))
  testthat::expect_error(n4m_estimator_fit(ridge, d$X, d$y, groups = matrix(1, 20, 2)),
                         "groups must be a vector")
  testthat::expect_error(n4m_estimator_fit(ridge, d$X, d$y, fold_ids = rep(0.5, 40)),
                         "fold_ids must contain finite integers")
  testthat::expect_error(n4m_estimator_fit(ridge, d$X, d$y, axis = matrix(1, 4, 2)),
                         "axis must be a vector")
})

testthat::test_that("zero new rows give an empty output whatever the steps", {
  d <- toy()
  for (steps in list(list("models.regularized.ridge"),
                     list("preprocessing.scatter.snv", "models.regularized.ridge"))) {
    fit <- n4m_estimator_fit(n4m_role_pipeline(steps), d$X, d$y)
    testthat::expect_length(predict(fit, d$X[0, , drop = FALSE]), 0L)
  }
})

testthat::test_that("numeric labels stay exact numbers in predictions", {
  set.seed(1)
  X <- matrix(stats::rnorm(400), 80, 5)
  close <- c(0.12345678901234559, 0.12345678901234571)
  y <- sample(close, 80, TRUE)
  fit <- n4m_estimator_fit(n4m_role_pipeline(list("models.classification.pls_logistic")), X, y)
  pred <- predict(fit, X)
  testthat::expect_type(pred, "double")
  testthat::expect_true(all(pred %in% close))
  prob <- predict(fit, X, type = "prob")
  testthat::expect_identical(anyDuplicated(colnames(prob)), 0L)
  testthat::expect_identical(as.numeric(colnames(prob)), close)
})


testthat::test_that("role pipelines expose the fitted raw-input affine map", {
  X <- matrix(sin(seq_len(60)), ncol = 4)
  y <- cbind(X[, 1L] - X[, 3L], X[, 2L] + X[, 4L])
  ridge <- "models.regularized.ridge"
  steps <- list(list(method_id = "preprocessing.baselines.detrend", params = list(polyorder = 1L)), ridge)
  model <- n4m_role_pipeline(steps)
  testthat::expect_error(n4m_role_pipeline_input_affine(model), "not fitted")
  model <- n4m_estimator_fit(model, X[1:10, ], y[1:10, ])
  map <- n4m_role_pipeline_input_affine(model)
  testthat::expect_identical(dim(map$coefficients), c(4L, 2L))
  testthat::expect_equal(sweep(X[11:15, ] %*% map$coefficients, 2L, map$intercept, `+`),
                         predict(model, X[11:15, ]), tolerance = 1e-10)
  snv <- n4m_estimator_fit(n4m_role_pipeline(list("preprocessing.scatter.snv", ridge)), X, y)
  testthat::expect_error(n4m_role_pipeline_input_affine(snv), "step 0.*snv")
})

testthat::test_that("the training keep mask composes the sample filters of the fit (ABI 2.27)", {
  d <- toy()
  d$y[c(4, 17)] <- d$y[c(4, 17)] + 60
  lev <- list(method_id = "filters.high_leverage", params = list(threshold_multiplier = 1.2))
  fit <- n4m_estimator_fit(
    n4m_role_pipeline(list("filters.y_outlier", lev, "models.regularized.ridge")), d$X, d$y)
  keep <- n4m_role_pipeline_fit_keep_mask(fit)
  # The same filters run by hand: each one sees the rows the previous kept.
  first <- n4m_sample_mask(n4m_estimator_fit(n4m_y_outlier(), d$X, d$y), d$X, d$y)
  rows <- which(first)
  hat <- n4m_estimator_fit(n4m_high_leverage(threshold_multiplier = 1.2), d$X[rows, , drop = FALSE])
  second <- n4m_sample_mask(hat, d$X[rows, , drop = FALSE])
  expected <- rep(FALSE, nrow(d$X))
  expected[rows[second]] <- TRUE
  testthat::expect_identical(keep, expected)
  testthat::expect_false(keep[4] || keep[17])
  testthat::expect_true(any(!second))

  # A retention recipe (sample filters only) keeps no state and has no
  # predict-time operation; its result is the keep mask of the fit.
  only <- n4m_estimator_fit(n4m_role_pipeline(list("filters.y_outlier", lev)), d$X, d$y)
  testthat::expect_identical(n4m_role_pipeline_fit_keep_mask(only), expected)
  testthat::expect_length(n4m_role_pipeline_export(only), 0L)
  testthat::expect_error(predict(only, d$X), "sample filters only")
  testthat::expect_error(n4m_estimator_transform(only, d$X), "sample filters only")
  testthat::expect_error(n4m_role_pipeline_import(list("filters.y_outlier", lev), list()),
                         "refit")
  # The mask is a fit fact: a pipeline imported from states has none.
  imported <- n4m_role_pipeline_import(
    list("filters.y_outlier", lev, "models.regularized.ridge"), n4m_role_pipeline_export(fit))
  testthat::expect_error(n4m_role_pipeline_fit_keep_mask(imported), "recorded by fit")
  # It survives saveRDS()/readRDS() with the fitted object.
  path <- tempfile(fileext = ".rds")
  saveRDS(only, path)
  testthat::expect_identical(n4m_role_pipeline_fit_keep_mask(readRDS(path)), expected)
})

testthat::test_that("fit entry points reject unknown and partially matched input names", {
  X <- cbind(seq_len(12), sin(seq_len(12)))
  y <- X[, 1] + X[, 2]
  weights <- rep(1, nrow(X))
  for (object in list(n4m_weighted_pls(), n4m_role_pipeline("models.regularized.weighted_pls"))) {
    testthat::expect_error(n4m_estimator_fit(object, X, y, sample_weigth = weights),
                           "unknown fit input 'sample_weigth'")
    testthat::expect_error(n4m_estimator_fit(object, X, y, sample_weig = NULL),
                           "unknown fit input 'sample_weig'")
    testthat::expect_length(predict(n4m_estimator_fit(object, X, y, sample_weight = weights), X),
                            nrow(X))
  }
})

testthat::test_that("external_parameter reaches EPO at fit and transform (ABI 2.28)", {
  d <- toy()
  n <- nrow(d$X)
  ext <- 0.1 * d$y + 0.05 * ((seq_len(n) - 1) %% 7)
  new_rows <- d$X[1:5, , drop = FALSE] + 0.01
  ext_new <- 0.3 - 0.11 * (0:4)
  epo <- list(method_id = "preprocessing.orthogonalization.epo", params = list(scale = TRUE))
  steps <- list(epo, "models.regularized.ridge")
  # d = y is the derived-D fit: the same fitted states.
  derived <- n4m_estimator_fit(n4m_role_pipeline(steps), d$X, d$y)
  explicit <- n4m_estimator_fit(n4m_role_pipeline(steps), d$X, d$y, external_parameter = d$y)
  testthat::expect_identical(n4m_role_pipeline_export(explicit), n4m_role_pipeline_export(derived))
  measured <- n4m_estimator_fit(n4m_role_pipeline(steps), d$X, d$y, external_parameter = ext)
  with_d <- n4m_estimator_transform(measured, new_rows, external_parameter = ext_new)
  testthat::expect_identical(dim(with_d), dim(new_rows))
  testthat::expect_identical(with_d, n4m_estimator_transform(measured, new_rows))
  testthat::expect_identical(predict(measured, new_rows, external_parameter = ext_new),
                             predict(measured, new_rows))
  testthat::expect_error(predict(measured, new_rows, external_parameter = ext_new[-1]),
                         "external_parameter")
  standalone <- n4m_estimator_fit(n4m_role_pipeline(list(epo)), d$X, d$y,
                                 external_parameter = ext)
  testthat::expect_identical(n4m_estimator_transform(standalone, new_rows,
                                                  external_parameter = ext_new), with_d)
  testthat::expect_error(predict(standalone, new_rows, external_parameter = ext_new),
                         "terminal regressor or classifier")
  classified <- n4m_estimator_fit(n4m_role_pipeline(list(epo, list(
    method_id = "models.classification.pls_logistic", params = list(n_components = 1L)))),
    d$X, as.integer(d$y > median(d$y)), external_parameter = ext)
  for (type in c("class", "prob", "decision")) {
    testthat::expect_identical(predict(classified, new_rows, type, external_parameter = ext_new),
                               predict(classified, new_rows, type))
    testthat::expect_error(predict(classified, new_rows, type, external_parameter = ext_new[-1]),
                           "external_parameter")
  }

  testthat::expect_error(n4m_estimator_transform(measured, new_rows, external_parameter = ext_new[-1]),
                         "external_parameter")
  testthat::expect_error(n4m_estimator_transform(measured, new_rows, external_parameter = NA * ext_new),
                         "not finite")
  testthat::expect_error(n4m_estimator_fit(n4m_role_pipeline(list("preprocessing.scatter.snv",
                                                                  "models.regularized.ridge")),
                                           d$X, d$y, external_parameter = ext),
                         "not used by any step")
})

testthat::test_that("draws replay recorded random draws of a stochastic selector (ABI 2.29)", {
  set.seed(11)
  X <- matrix(stats::rnorm(160), 20, 8)
  y <- X[, 1] - 0.5 * X[, 3] + 0.1 * stats::rnorm(20)
  bve <- function() n4m_bve(n_components = 2L, ratio = 0.75, vip_threshold = 1)
  # BVE draws one record: a permutation of 0..n-1 (the calibration split).
  fitted <- n4m_estimator_fit(bve(), X, y, draws = list(as.double(0:19)))
  testthat::expect_true(length(n4m_selected_indices(fitted)) > 0L)
  steps <- list(list(method_id = "selection.bve",
                     params = list(n_components = 2L, ratio = 0.75, vip_threshold = 1)),
                "models.regularized.ridge")
  piped <- n4m_estimator_fit(n4m_role_pipeline(steps), X, y, draws = list(as.double(0:19)))
  testthat::expect_length(predict(piped, X), 20L)
  testthat::expect_error(n4m_estimator_fit(n4m_role_pipeline(list("preprocessing.scatter.snv",
                                                                  "models.regularized.ridge")),
                                           X, y, draws = list(as.double(0:19))),
                         "not used by any step")
  testthat::expect_error(n4m_estimator_fit(bve(), X, y, draws = list(as.double(0:18))),
                         "draws.*19 values, expected 20")
  testthat::expect_error(n4m_estimator_fit(bve(), X, y, draws = as.double(0:19)),
                         "list of numeric vectors")
})

testthat::test_that("the spectral encoding role scores like the standalone encoder (ABI 2.28)", {
  d <- toy()
  new_rows <- d$X[1:5, , drop = FALSE] + 0.01
  id <- "preprocessing.feature_selection.spectral_encoding"
  lvse <- n4m_estimator_fit(n4m_role_pipeline(list(
    list(method_id = id, params = list(kind = "lvse", width = 4L, rank = 2L)),
    "models.regularized.ridge")), d$X, d$y)
  testthat::expect_identical(n4m_estimator_transform(lvse, new_rows),
                             spectral_transform(lvse_fit(d$X, width = 4L, rank = 2L), new_rows))
  gcu <- n4m_estimator_fit(n4m_role_pipeline(list(
    list(method_id = id, params = list(kind = "gcu", rank = 1L, max_iter = 100L, tol = 1e-8)),
    "models.regularized.ridge")), d$X, d$y)
  testthat::expect_identical(n4m_estimator_transform(gcu, new_rows),
                             spectral_transform(gcu_fit(d$X, rank = 1L, max_iter = 100L, tol = 1e-8),
                                                new_rows))
})
