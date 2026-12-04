# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run planned Methods training-only augmentations through the nirs4all R SDK.
#
# Every route calls the R SDK, which applies the n4m augmentation in this
# process. The driver observes the rows that the SDK passes to its learner:
#
# * fit_predict: nirs4all_fit() with a capture controller records the
#   augmented training rows, their row names and targets, then
#   nirs4all_predict() records the rows it receives for the held-out cohort.
# * dag_cv_refit_predict: nirs4all_dag_cv_refit_predict() runs DAG-ML CV with a
#   PLS learner. The driver reads the fold contract and OOF predictions and
#   refits each fold through nirs4all_fit() on the DAG's own training rows.
#   It also reports a no-augmentation and a pre-split augmentation variant,
#   so a route that augmented held-out rows would be detected.
# * host_capabilities: records the SDK refusal for the requested kinds and
#   the exported sample filter and augmentation operations.
args <-commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript run_augmentation_cohort.R PLAN DATASET", call. = FALSE)
}
suppressPackageStartupMessages(library(nirs4all))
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

fit_predict <- function(spec) {
  seen <- new.env()
  capture <- nirs4all_controller(
    fit = function(X, y) {
      seen$fit_x <- X
      seen$fit_y <- y
      list()
    },
    predict = function(state, X) {
      seen$predict_x <- X
      numeric(nrow(X))
    },
    name = "qualification_capture_augmented_rows")
  fitted <- nirs4all_fit(nirs4all_pipeline(learner = capture, augmentations = list(spec)),
                         fit$X, fit$y)
  invisible(nirs4all_predict(fitted, evaluate$X))
  list(
    outputs = list(list(
      name = "augmented_training_rows", partition = "augmented_calibration",
      origin_ids = as.list(rownames(seen$fit_x)),
      feature_names = as.list(colnames(seen$fit_x)),
      y = as.list(unname(as.numeric(seen$fit_y))),
      values = rows(seen$fit_x))),
    observations = list(
      predict_ids = as.list(rownames(seen$predict_x)),
      predict_feature_names = as.list(colnames(seen$predict_x)),
      predict_values = rows(seen$predict_x),
      fitted_augmentations = length(fitted$augmentations)))
}

pls_predict <- function(X_train, y_train, X_test, n_components, augmentations) {
  fitted <- nirs4all_fit(nirs4all_pipeline(learner = nirs4all_pls(n_components),
                                           augmentations = augmentations),
                         X_train, y_train)
  as.numeric(nirs4all_predict(fitted, X_test))
}

dag_cv <- function(spec, node) {
  workdir <- tempfile("augmentation-cohort-dag-")
  on.exit(unlink(workdir, recursive = TRUE), add = TRUE)
  k <- as.integer(node$learner$n_components)
  outcome <- nirs4all_dag_cv_refit_predict(
    nirs4all_pipeline(learner = nirs4all_pls(k), augmentations = list(spec)),
    fit$X, unname(fit$y), folds = as.integer(node$folds), sample_ids = fit$ids,
    root_seed = as.integer(node$learner$root_seed),
    cli = Sys.getenv("N4M_QUALIFICATION_DAG_CLI"), workdir = workdir)
  dsl <- jsonlite::read_json(file.path(outcome$workdir, "dsl.json"))
  oof <- outcome$oof_average_results[[1L]]$aggregated_predictions[[1L]]
  oof_ids <- vapply(oof$unit_ids, `[[`, "", "id")
  oof_values <- stats::setNames(vapply(oof$values, function(value)
    as.numeric(value[[1L]]), numeric(1)), oof_ids)
  # Pre-split augmentation of the whole cohort with the same draw contract.
  leaked <- n4m::n4m_augmentation_apply(spec$kind, fit$X, spec$params, spec$seed)
  dimnames(leaked) <- dimnames(fit$X)
  folds <- lapply(dsl$split_invocation$fold_set$folds, function(fold) {
    train <- vapply(fold$train_sample_ids, identity, character(1))
    test <- vapply(fold$validation_sample_ids, identity, character(1))
    list(
      fold_id = fold$fold_id, train_ids = as.list(train), validation_ids = as.list(test),
      dag_oof = as.list(unname(oof_values[test])),
      fold_local = as.list(pls_predict(fit$X[train, , drop = FALSE], fit$y[train],
                                       fit$X[test, , drop = FALSE], k, list(spec))),
      no_augmentation = as.list(pls_predict(fit$X[train, , drop = FALSE], fit$y[train],
                                            fit$X[test, , drop = FALSE], k, list())),
      pre_split_augmentation = as.list(pls_predict(leaked[train, , drop = FALSE], fit$y[train],
                                                   leaked[test, , drop = FALSE], k, list())))
  })
  list(
    outputs = list(),
    observations = list(
      folds = folds, oof_sample_ids = as.list(oof_ids),
      fit_cv_result_count = as.integer(outcome$fit_cv_result_count),
      refit_result_count = as.integer(outcome$refit_result_count),
      augmentation_wire = dsl$steps))
}

run_route <- function(node) {
  spec <- nirs4all_native_augmentation(node$r_kind, as.numeric(unlist(node$r_values)),
                                       as.numeric(node$seed))
  if (identical(node$workflow, "fit_predict")) return(fit_predict(spec))
  if (identical(node$workflow, "dag_cv_refit_predict")) return(dag_cv(spec, node))
  stop("Unsupported R augmentation workflow.", call. = FALSE)
}

# Record the exact SDK refusal for each requested kind and any exported
# sample filter or exclusion operation.
host_capabilities <- function(node) {
  refusals <- lapply(node$kinds, function(kind) {
    message <- tryCatch({
      nirs4all_native_augmentation(kind, numeric(), 0)
      NULL
    }, error = function(error) conditionMessage(error))
    list(kind = kind, refused = !is.null(message), message = message)
  })
  exports <- sort(getNamespaceExports("nirs4all"))
  list(outputs = list(), observations = list(
    refusals = refusals,
    filter_exports = as.list(grep("filter|outlier|exclu", exports, value = TRUE)),
    augmentation_exports = as.list(grep("augment|mixup", exports, value = TRUE))))
}

runs <- lapply(plan, function(route) {
  started <- proc.time()[["elapsed"]]
  node <- route$recipe$pipeline[[1L]]
  result <- if (identical(node$workflow, "host_capabilities"))
    host_capabilities(node) else run_route(node)
  elapsed_ms <- (proc.time()[["elapsed"]] - started) * 1000
  list(id = route$id, outputs = result$outputs, observations = result$observations,
       runtime = c(runtime, list(elapsed_ms = elapsed_ms)))
})
# Seventeen significant digits round-trip every double exactly.
cat(jsonlite::toJSON(list(runtime = runtime, runs = runs), auto_unbox = TRUE,
                     digits = I(17), null = "null"))
