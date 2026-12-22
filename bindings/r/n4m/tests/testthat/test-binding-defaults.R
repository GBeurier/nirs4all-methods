# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#
# The native method descriptor is the only source of a parameter default. The
# hand-written wrappers of a method are found from the descriptor's name; their
# literal defaults and their default fits are compared with it.

testthat::skip_if_not_installed("jsonlite")
methods <- jsonlite::fromJSON(n4m_manifest_json(), simplifyVector = FALSE)$methods

wrappers <- list()
for (method in methods) {
  leaf <- sub(".*[.]", "", method$fq_name)
  if (leaf == "savitzky_golay") leaf <- "savgol"
  for (name in intersect(paste0(leaf, c("_fit", "", "_transform", "_split")),
                         getNamespaceExports("n4m")))
    wrappers[[name]] <- method
}

test_that("wrappers are found from the descriptor", {
  expect_true(all(c("ridge_pls_fit", "robust_pls", "pls_monitoring", "savgol_transform") %in%
                    names(wrappers)))
})

test_that("literal defaults are the descriptor defaults", {
  for (name in names(wrappers)) {
    arguments <- formals(getExportedValue("n4m", name))
    for (spec in wrappers[[name]]$params) {
      # NULL leaves the choice to the native method; a required argument has none.
      if (is.null(arguments[[spec$name]]) || is.null(spec$default) ||
          identical(arguments[[spec$name]], quote(expr = ))) next
      expect_equal(eval(arguments[[spec$name]]), unlist(spec$default),
                   info = paste(name, spec$name),
                   ignore_attr = TRUE)
    }
  }
})

spectra <- function() {
  X <- outer(seq_len(40L), seq_len(12L), function(i, j) sin(i * j / 9) + cos(i + j / 7) * j)
  list(X = X, y = 1.3 + 0.7 * X[, 2L] - 0.4 * X[, 6L] + sin(seq_len(40L)))
}

test_that("a default fit is the default fit of the native role", {
  data <- spectra()
  compared <- character()
  for (name in grep("_fit$", names(wrappers), value = TRUE)) {
    method <- wrappers[[name]]
    arguments <- formals(getExportedValue("n4m", name))
    required <- names(arguments)[vapply(arguments, identical, logical(1), quote(expr = ))]
    if (!all(required %in% c("X", "Y", "n_components", "sample_weights")) ||
        !"regressor" %in% unlist(method$roles)) next
    call <- list(X = data$X, Y = data$y, n_components = 2L)[
      intersect(names(arguments), c("X", "Y", "n_components"))]
    Y <- as.matrix(data$y)
    if (method$method_id == "models.multiblock.o2pls") call$Y <- Y <- cbind(data$y, data$X[, 1:5])
    if ("sample_weights" %in% required) call$sample_weights <- rep(1, 40L)
    fitted <- do.call(getExportedValue("n4m", name), call)
    role <- n4m_constructor(method$method_id)()
    role <- n4m_estimator_fit(role, data$X, Y)
    expect_equal(as.numeric(fitted$predictions), as.numeric(predict(role, data$X)),
                 tolerance = 1e-9, info = name)
    compared <- c(compared, name)
  }
  expect_true(all(c("ridge_fit", "ridge_pls_fit", "robust_pls_fit", "sparse_simpls_fit",
                    "cppls_fit", "weighted_pls_fit", "gpr_pls_fit") %in% compared))
})

test_that("AOM wrappers screen the native operator bank on the native folds", {
  data <- spectra() # 40 rows: three folds differ in size
  for (name in c("aom_pls", "pop_pls")) {
    fitted <- getExportedValue("n4m", name)(data$X, data$y)
    role <- n4m_estimator_fit(n4m_constructor(paste0("aom_pop.", name))(), data$X,
                              as.matrix(data$y))
    expect_equal(as.numeric(fitted$predictions), as.numeric(predict(role, data$X)),
                 tolerance = 1e-9, info = name)
  }
  fitted <- aom_preprocess(data$X)
  role <- n4m_estimator_fit(n4m_aom_preprocessing(), data$X)
  expect_equal(as.numeric(fitted$transformed), as.numeric(n4m_estimator_transform(role, data$X)),
               tolerance = 1e-9)
})

test_that("formula fits and matrix fits use the same defaults", {
  data <- spectra()
  frame <- data.frame(data$X, y = data$y)
  for (name in c("sparse_simpls", "cppls", "ridge_pls", "robust_pls", "ecr")) {
    formula_name <- if (name == "sparse_simpls") "sparse_pls" else name
    fitted <- getExportedValue("n4m", formula_name)(y ~ ., frame, ncomp = 2L)
    matrix_fit <- getExportedValue("n4m", paste0(name, "_fit"))(data$X, data$y, 2L)
    expect_equal(as.numeric(fitted$predictions), as.numeric(matrix_fit$predictions),
                 tolerance = 1e-12, info = name)
  }
  role <- n4m_estimator_fit(n4m_constructor("models.pls.opls")(), data$X, as.matrix(data$y))
  expect_equal(as.numeric(predict(opls(y ~ ., frame), frame)),
               as.numeric(predict(role, data$X)), tolerance = 1e-9)
})

test_that("sparsity_lambda reaches the sparse PLS-DA kernel", {
  labels <- rep(0:2, length.out = 40L)
  X <- outer(labels, 1:12) + 4 * sin(outer(seq_len(40L), 1:12) * 1.7)
  scores <- lapply(c(0.05, 0.9), function(value) {
    fitted <- sparse_pls_da_fit(X, labels, 2L, value)
    role <- n4m_constructor("models.sparse.sparse_pls_da")(sparsity_lambda = value)
    role <- n4m_estimator_fit(role, X, labels)
    expect_equal(max.col(fitted$predictions) - 1, as.numeric(predict(role, X)))
    fitted$predictions
  })
  expect_gt(max(abs(scores[[1L]] - scores[[2L]])), 1e-3)
})

test_that("required parameters are asked for, not guessed", {
  data <- spectra()
  expect_error(n4m_method("lw_pls", data$X, data$y, 2L), "n_neighbors")
  expect_error(n4m_method("recursive_pls", data$X, data$y, 2L), "window_size")
})

test_that("default monitoring raises few alarms on its own reference rows", {
  X <- spectra()$X
  model <- n4m_fit(X, spectra()$y, "pls_nipals", 2L, store_scores = TRUE)
  alarms <- pls_monitoring(model, X, X)
  # Empirical limits are the 95 % quantiles of the reference statistics.
  expect_lte(mean(alarms$t2_alarms), 0.05)
  expect_lte(mean(alarms$q_alarms), 0.05)
})

test_that("fold splitters use the native number of folds", {
  data <- spectra()
  first <- n4m_splitter_run("spxy_fold", X = data$X, Y = as.matrix(data$y))
  expect_length(first$test, 8L)
})
