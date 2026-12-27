# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run planned Methods training-only augmentations through the nirs4all R SDK.
#
# Every route calls the R SDK, whose native recipe holds the augmenter as a step.
# The augmenter adds one copy of each training row, with one draw for all of them.
#
# * fit_predict: a run of the augmenter alone gives the generated rows, the rows
#   they come from and their targets. A second run, with a Ridge after the
#   augmenter, gives the held-out rows as its model reads them.
# * dag_cv_refit_predict: a run with a PLS learner and declared folds. The driver
#   reads the fold contract and OOF predictions and trains each fold alone on the
#   run's own training rows. It also reports a no-augmentation and a pre-split
#   augmentation variant, so a route that augmented held-out rows would be detected.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript run_augmentation_cohort.R PLAN DATASET", call. = FALSE)
}
suppressPackageStartupMessages({
  library(n4m)
  library(nirs4all)
})
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "qualification_drivers", "sdk_fit.R"))
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
mapped <- unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
if (!nzchar(native_path) || !identical(mapped, normalizePath(native_path, mustWork = TRUE))) {
  stop("The R binding did not load exactly the requested Methods library.", call. = FALSE)
}
plan <- jsonlite::read_json(args[[1L]])
dataset <- jsonlite::read_json(args[[2L]])
as_matrix <- function(block) {
  ids <- vapply(block$sample_ids, identity, character(1))
  X <- matrix(unlist(block$x, use.names = FALSE), nrow = length(ids), byrow = TRUE,
              dimnames = list(ids, vapply(block$axis, format, character(1), digits = 17)))
  list(ids = ids, X = X, y = stats::setNames(unlist(block$y, use.names = FALSE), ids))
}
fit <- as_matrix(dataset$fit)
evaluate <- as_matrix(dataset$evaluate)
version_of <- function(package) as.character(utils::packageVersion(package))
runtime <- list(
  R = paste(R.version$major, R.version$minor, sep = "."),
  sdk = "nirs4all-r", sdk_version = version_of("nirs4all"),
  sdk_library = normalizePath(find.package("nirs4all"), mustWork = TRUE),
  n4m_r_version = version_of("n4m"),
  native_sha256 = digest::digest(file = mapped, algo = "sha256"))

rows <- function(X) unname(lapply(seq_len(nrow(X)), function(i) as.numeric(X[i, ])))

learner <- function(method, ...) list(method_id = method, role = "regressor", params = list(...))
augmenter <- function(node) list(
  method_id = node$method, role = "augmenter", params = node$params,
  augmentation_policy = list(sample_scope = "train_only", feature_scope = "none"))
recipe_of <- function(...) list(steps = list(...), candidates = list(structure(list(), names = character())))

fit_predict <- function(node) {
  alone <- fit_recipe(recipe_of(augmenter(node)), fit$X, fit$y, fit$ids)
  block <- alone$blocks[[length(alone$blocks)]]
  copies <- seq_along(fit$ids) + length(fit$ids)
  stopifnot(identical(unlist(block$sample_ids[-copies]), fit$ids), length(block$values) == max(copies))
  operator <- list(class = paste0("n4m:", node$method), params = node$params)
  fitted <- fit_recipe(list(list(sample_augmentation = list(transformers = list(operator))),
                            list(model = list(class = "n4m:models.regularized.ridge"))), fit$X, fit$y, fit$ids)
  read <- nirs4all_transform(fitted, list(X = evaluate$X, sample_ids = evaluate$ids))[[1L]]
  operators <- vapply(nirs4all_results(fitted, "steps"), `[[`, "", "operator")
  list(
    outputs = list(list(
      name = "augmented_training_rows", partition = "augmented_calibration",
      origin_ids = block$parents, feature_names = block$feature_ids,
      y = as.list(as.numeric(unlist(block$targets[copies]))),
      values = lapply(block$values[copies], as.numeric))),
    observations = list(
      predict_ids = as.list(read$sample_ids), predict_feature_names = as.list(colnames(read$values)),
      predict_values = rows(read$values),
      fitted_augmentations = sum(operators == paste0("n4m:", node$method))))
}

dag_cv <- function(node) {
  pls <- learner("models.pls.pls_regression", n_components = as.integer(node$learner$n_components))
  fold_of <- (seq_along(fit$ids) - 1L) %% as.integer(node$folds)
  folds <- lapply(seq_len(node$folds) - 1L, function(k) list(
    fold_id = paste0("fold", k), train_sample_ids = fit$ids[fold_of != k], validation_sample_ids = fit$ids[fold_of == k]))
  outcome <- nirs4all_run(recipe_of(augmenter(node), pls), nirs4all_dataset(fit$X, unname(fit$y), fit$ids, folds = folds),
                          save_artifacts = FALSE, save_charts = FALSE)
  oof <- outcome$outcome$oof_averages[[1L]]$predictions
  oof_ids <- vapply(oof$unit_ids, `[[`, "", "id")
  oof_values <- stats::setNames(as.numeric(unlist(oof$values)), oof_ids)
  # Pre-split augmentation of the whole cohort with the same draw contract.
  leaked <- n4m_augment(do.call(n4m_constructor(node$method), node$params), fit$X)
  if (is.list(leaked)) leaked <- leaked$X
  dimnames(leaked) <- dimnames(fit$X)
  pls_predict <- function(X, y, query, ...) {
    trained <- fit_recipe(recipe_of(..., pls), X, unname(y), paste0("row", seq_along(y)))
    as.list(as.numeric(nirs4all_predict(trained, query)$y_pred))
  }
  scored <- lapply(outcome$outcome$effective_plan$fold_set$folds, function(fold) {
    train <- unlist(fold$train_sample_ids)
    test <- unlist(fold$validation_sample_ids)
    held_out <- fit$X[test, , drop = FALSE]
    list(
      fold_id = fold$fold_id, train_ids = as.list(train), validation_ids = as.list(test),
      dag_oof = as.list(unname(oof_values[test])),
      fold_local = pls_predict(fit$X[train, , drop = FALSE], fit$y[train], held_out, augmenter(node)),
      no_augmentation = pls_predict(fit$X[train, , drop = FALSE], fit$y[train], held_out),
      pre_split_augmentation = pls_predict(rbind(fit$X[train, , drop = FALSE], leaked[train, , drop = FALSE]),
                                           fit$y[c(train, train)], leaked[test, , drop = FALSE]))
  })
  phases <- vapply(Filter(function(task) startsWith(task$node_id, "model:"), outcome$outcome$lineage), `[[`, "", "phase")
  steps <- nirs4all_results(outcome, "steps")
  list(
    outputs = list(),
    observations = list(
      folds = scored, oof_sample_ids = as.list(oof_ids),
      fit_cv_result_count = sum(phases == "FIT_CV"), refit_result_count = sum(phases == "REFIT"),
      augmentation_step = list(operator = steps[[1L]]$operator, params = steps[[1L]]$params)))
}

run_route <- function(node) switch(node$workflow,
  fit_predict = fit_predict(node), dag_cv_refit_predict = dag_cv(node),
  stop("Unsupported R augmentation workflow.", call. = FALSE))

runs <- lapply(plan, function(route) {
  started <- proc.time()[["elapsed"]]
  result <- run_route(route$recipe$pipeline[[1L]])
  elapsed_ms <- (proc.time()[["elapsed"]] - started) * 1000
  list(id = route$id, outputs = result$outputs, observations = result$observations,
       runtime = c(runtime, list(elapsed_ms = elapsed_ms)))
})
# Seventeen significant digits round-trip every double exactly.
cat(jsonlite::toJSON(list(runtime = runtime, runs = runs), auto_unbox = TRUE,
                     digits = I(17), null = "null"))
