# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run planned Methods splitter workflows through the installed nirs4all R SDK.
#
# Every route calls the R SDK, which runs the n4m R binding in this process.
# The driver only converts the resulting indices or DAG fold contract to
# signed fold ranks: positive ranks are training rows, negative ranks are
# validation rows, both in the order reported by the host.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) {
  stop("Usage: Rscript run_splitter_cohort.R PLAN DATASET", call. = FALSE)
}
suppressPackageStartupMessages(library(nirs4all))
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
mapped <- unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
if (!nzchar(native_path) || !identical(mapped, normalizePath(native_path, mustWork = TRUE))) {
  stop("The R binding did not load exactly the requested Methods library.", call. = FALSE)
}
plan <- jsonlite::read_json(args[[1L]])
fit <- jsonlite::read_json(args[[2L]])$fit
ids <- vapply(fit$sample_ids, identity, character(1))
X <- matrix(unlist(fit$x, use.names = FALSE), nrow = length(ids), byrow = TRUE,
            dimnames = list(ids, NULL))
targets <- matrix(unlist(fit$y, use.names = FALSE), nrow = length(ids), byrow = TRUE)
groups <- if (is.null(fit$groups)) NULL else
  stats::setNames(as.character(unlist(fit$groups, use.names = FALSE)), ids)
version_of <- function(package) as.character(utils::packageVersion(package))
runtime <- list(
  R = paste(R.version$major, R.version$minor, sep = "."),
  sdk = "nirs4all-r", sdk_version = version_of("nirs4all"),
  sdk_library = normalizePath(find.package("nirs4all"), mustWork = TRUE),
  n4m_r_version = version_of("n4m"),
  native_sha256 = digest::digest(file = mapped, algo = "sha256"))

ranks <- function(order_train, order_test) {
  order <- c(order_train, order_test)
  if (length(order) != length(ids) || anyDuplicated(order) || anyNA(match(order, ids)))
    stop("The host did not partition the fit cohort.", call. = FALSE)
  values <- integer(length(ids))
  values[match(order_train, ids)] <- seq_along(order_train)
  values[match(order_test, ids)] <- -seq_along(order_test)
  values
}
fold_output <- function(index, train, test) {
  list(name = paste0("fold-", index - 1L), input_partition = "fit",
       sample_ids = as.list(ids), values = as.list(ranks(train, test)))
}

run_route <- function(node) {
  kind <- node$r_kind
  spec <- do.call(nirs4all_native_splitter, c(list(kind), node$r_params))
  y <- if (!isTRUE(node$r_uses_y)) NULL else if (ncol(targets) == 1L)
    stats::setNames(targets[, 1L], ids) else `rownames<-`(targets, ids)
  folds <- if (is.null(node$r_params$n_splits)) 1L else as.integer(node$r_params$n_splits)
  observations <- list()
  sdk_execution <- NULL
  if (identical(node$workflow, "native_split")) {
    outputs <- lapply(seq_len(folds), function(index) {
      split <- nirs4all_native_split(spec, X, y, ids, groups, fold = index)
      fold_output(index, split$train_sample_ids, split$test_sample_ids)
    })
  } else if (identical(node$workflow, "recipe_split")) {
    source <- node$pipeline_source
    key <- "r.qualification.splitter"
    options <- list(kind = kind, params = node$r_params, fold_count = folds)
    outputs <- NULL
    factory <- function(params) {
      stopifnot(identical(params$kind, options$kind), identical(params$params, options$params),
                as.integer(params$fold_count) == folds)
      nirs4all_controller(name = key, multi_output = TRUE, fit = function(x, target) {
        stopifnot(identical(rownames(x), ids), identical(dim(x), dim(X)), identical(as.double(x), as.double(X)),
                  identical(as.double(target), as.double(targets)))
        splitter <- do.call(nirs4all_native_splitter, c(list(params$kind), params$params))
        outputs <<- lapply(seq_len(folds), function(index) {
          split <- nirs4all_native_split(splitter, x, y, ids, groups, fold = index)
          fold_output(index, split$train_sample_ids, split$test_sample_ids)
        })
        list(length = length(outputs))
      }, predict = function(state, x) rep(0, nrow(x)))
    }
    pipeline <- nirs4all_r_pipeline_from_recipe(source, setNames(list(factory), key))
    nirs4all_fit(pipeline, X, if (ncol(targets) == 1L) targets[, 1L] else targets)
    stopifnot(length(outputs) == folds)
    sdk_execution <- list(entry_point = "nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_native_split",
                          recipe_format = "json", recipe_sha256 = digest::digest(file = source, algo = "sha256"))
  } else if (identical(node$workflow, "dag_cv_refit_predict")) {
    if (ncol(targets) != 1L)
      stop("The DAG CV learner fixture requires a single target.", call. = FALSE)
    workdir <- tempfile("splitter-cohort-dag-")
    on.exit(unlink(workdir, recursive = TRUE), add = TRUE)
    outcome <- nirs4all_dag_cv_refit_predict(
      nirs4all_pipeline(learner = nirs4all_pls(as.integer(node$learner$n_components))),
      X, targets[, 1L], folds = folds, sample_ids = ids, group_ids = groups,
      root_seed = as.integer(node$learner$root_seed), splitter = spec,
      cli = Sys.getenv("N4M_QUALIFICATION_DAG_CLI"), workdir = workdir)
    dsl <- jsonlite::read_json(file.path(outcome$workdir, "dsl.json"))
    fold_set <- dsl$split_invocation$fold_set
    outputs <- lapply(seq_along(fold_set$folds), function(index) {
      fold <- fold_set$folds[[index]]
      fold_output(index, unlist(fold$train_sample_ids), unlist(fold$validation_sample_ids))
    })
    oof <- outcome$oof_average_results[[1L]]$aggregated_predictions[[1L]]
    oof_ids <- vapply(oof$unit_ids, `[[`, "", "id")
    observations <- list(
      split_kind = dsl$split_invocation$params$kind, fold_set_id = fold_set$id,
      fit_cv_result_count = as.integer(outcome$fit_cv_result_count),
      refit_result_count = as.integer(outcome$refit_result_count),
      oof_sample_ids = as.list(oof_ids),
      oof_finite = all(is.finite(vapply(oof$values, function(value)
        as.numeric(value[[1L]]), numeric(1)))))
  } else if (identical(node$workflow, "portable_pipeline")) {
    source <- tempfile(fileext = ".json")
    on.exit(unlink(source), add = TRUE)
    jsonlite::write_json(node$pipeline_definition, source, auto_unbox = TRUE, digits = NA)
    result <- nirs4all_run_portable_pipeline(source, list(X = unname(X), y = targets[, 1L]))
    if (!identical(result$split$kind, "KennardStone"))
      stop("The portable pipeline did not run its Kennard-Stone splitter.", call. = FALSE)
    outputs <- list(fold_output(1L, ids[result$split$trainIndices + 1L],
                                ids[result$split$testIndices + 1L]))
    observations <- list(selected_n_components = result$selected$n_components,
                         prediction_count = length(result$selected$predictions))
  } else {
    stop("Unsupported R splitter workflow.", call. = FALSE)
  }
  list(outputs = outputs, observations = observations, sdk_execution = sdk_execution)
}

runs <- lapply(plan, function(route) {
  started <- proc.time()[["elapsed"]]
  result <- run_route(route$recipe$pipeline[[1L]])
  elapsed_ms <- (proc.time()[["elapsed"]] - started) * 1000
  list(id = route$id, outputs = result$outputs, observations = result$observations,
       runtime = c(runtime, list(elapsed_ms = elapsed_ms),
                   if (!is.null(result$sdk_execution)) list(sdk_execution = result$sdk_execution)))
})
cat(jsonlite::toJSON(list(runtime = runtime, runs = runs), auto_unbox = TRUE,
                     digits = NA, null = "null"))
