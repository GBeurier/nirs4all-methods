# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Run planned Methods splitter workflows through the installed nirs4all R SDK.
#
# Every route calls nirs4all_run(), whose recipe holds the Methods splitter.
# The driver only converts the fold contract of the run to signed fold ranks:
# positive ranks are training rows, negative ranks are validation rows, both in
# the order reported by the host.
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
  sdk_execution <- NULL
  if (identical(node$workflow, "recipe_split")) {
    recipe <- node$pipeline_source
    sdk_execution <- list(entry_point = "nirs4all_run", recipe_format = "json",
                          recipe_sha256 = digest::digest(file = recipe, algo = "sha256"))
  } else {
    if (!node$workflow %in% c("native_split", "dag_cv_refit_predict"))
      stop("Unsupported R splitter workflow.", call. = FALSE)
    recipe <- list(steps = list(list(method_id = node$method, role = "splitter", params = node$params)),
                   candidates = list(structure(list(), names = character())))
    if (identical(node$workflow, "dag_cv_refit_predict")) {
      if (ncol(targets) != 1L) stop("The DAG CV learner fixture requires a single target.", call. = FALSE)
      recipe <- list(list(split = list(class = paste0("n4m:", node$method), params = node$params)),
                     list(model = list(class = "n4m:models.pls.pls_regression",
                                       params = list(n_components = as.integer(node$learner$n_components)))))
    }
  }
  data <- nirs4all_dataset(X, if (ncol(targets) == 1L) targets[, 1L] else targets, ids, groups = unname(groups))
  run <- nirs4all_run(recipe, data, random_state = node$learner$root_seed, save_artifacts = FALSE, save_charts = FALSE)
  outcome <- run$outcome
  # A recipe of a splitter alone gives its folds without a model outcome.
  fold_set <- if (is.null(outcome)) jsonlite::parse_json(as.character(run$native_json))$split$fold_set else
    outcome$effective_plan$fold_set
  outputs <- lapply(seq_along(fold_set$folds), function(index) {
    fold <- fold_set$folds[[index]]
    fold_output(index, unlist(fold$train_sample_ids), unlist(fold$validation_sample_ids))
  })
  observations <- list()
  if (identical(node$workflow, "dag_cv_refit_predict")) {
    oof <- outcome$oof_averages[[1L]]$predictions
    phases <- vapply(Filter(function(task) startsWith(task$node_id, "model:"), outcome$lineage), `[[`, "", "phase")
    observations <- list(
      split_kind = node$method, fold_set_id = fold_set$id,
      fit_cv_result_count = sum(phases == "FIT_CV"), refit_result_count = sum(phases == "REFIT"),
      oof_sample_ids = as.list(vapply(oof$unit_ids, `[[`, "", "id")),
      oof_finite = all(is.finite(as.numeric(unlist(oof$values)))))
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
