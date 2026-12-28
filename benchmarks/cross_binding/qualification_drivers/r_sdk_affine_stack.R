# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
suppressPackageStartupMessages(library(n4m))
arguments <- commandArgs(TRUE)
direct <- length(arguments) == 2L && identical(arguments[[2L]], "direct")
if (!direct) {
  suppressPackageStartupMessages(library(nirs4all))
  source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
}

matrix_rows <- function(x) do.call(rbind, lapply(x, unlist, use.names = FALSE))
binary64 <- function(x) {
  encoded <- jsonlite::base64_enc(writeBin(as.double(x), raw(), size = 8L, endian = "little"))
  gsub("\n", "", encoded, fixed = TRUE)
}

measure <- function(job) {
  fit <- job$dataset$fit
  evaluate <- job$dataset$evaluate
  X <- matrix_rows(fit$x)
  query <- matrix_rows(evaluate$x)
  rownames(X) <- unlist(fit$sample_ids, use.names = FALSE)
  rownames(query) <- unlist(evaluate$sample_ids, use.names = FALSE)
  colnames(X) <- colnames(query) <- paste0("feature-", seq_len(ncol(X)))
  y <- setNames(as.double(unlist(fit$y)), rownames(X))
  # Core runs these functions in other R processes. They leave the rows that they receive in files: the final model comes last.
  received <- tempfile(c("fit", "evaluate"))
  on.exit(unlink(received), add = TRUE)
  matrix_rows <- matrix_rows
  fit_affine <- function(x, y) {
      saveRDS(list(x = x, y = y), received[[1L]])
      params <- job$params
      procedure <- n4m::n4m_linear_stack_compress(unlist(params$base_intercepts), unlist(params$meta_weights),
                                                  unlist(params$meta_intercept))
      result <- n4m::n4m_run_typed(procedure, matrix_rows(params$base_coefficients))
      list(coefficients = result$coefficients$value, intercept = as.vector(result$intercept$value), rows = nrow(x))
  }
  predict_affine <- function(state, x) {
      saveRDS(x, received[[2L]])
      model <- n4m::n4m_model_import_linear_predictor(state$coefficients, state$intercept, state$rows)
      drop(n4m::n4m_predict(model, x))
  }
  started <- microbenchmark::get_nanotime()
  digest <- NULL
  if (direct) {
    prediction <- predict_affine(fit_affine(X, y), query)
  } else {
    key <- "r.qualification.affine_stack"
    source <- job$recipe
    if (is.null(source)) {
      source <- tempfile(fileext = ".json")
      on.exit(unlink(source), add = TRUE)
    }
    recipe <- list(pipeline = list(list(model = list(class = key, params = list(affine = job$params)))))
    jsonlite::write_json(recipe, source, auto_unbox = TRUE, digits = NA)
    params <- jsonlite::read_json(source)$pipeline[[1L]]$model$params
    stopifnot(isTRUE(all.equal(params$affine, job$params, check.attributes = FALSE)))
    model <- fit_recipe(list(list(model = nirs4all_controller(fit_affine, predict_affine))), X, y, rownames(X))
    prediction <- nirs4all_predict(model, query, rownames(query))$y_pred
    digest <- digest::digest(file = source, algo = "sha256")
  }
  fitted_rows <- readRDS(received[[1L]])
  evaluated_rows <- readRDS(received[[2L]])
  stopifnot(identical(unname(fitted_rows$x), unname(X)), identical(as.double(fitted_rows$y), as.double(y)),
            identical(unname(evaluated_rows), unname(query)), length(prediction) == nrow(query))
  values <- list(id = job$id, fit_ids = as.list(rownames(X)), evaluate_ids = as.list(rownames(query)),
       fit_x = binary64(t(fitted_rows$x)), fit_y = binary64(fitted_rows$y),
       evaluate_x = binary64(t(evaluated_rows)), predictions = binary64(prediction))
  if (!is.null(job$recipe)) {
    values$elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
    values$recipe_sha256 <- digest
  }
  values
}

jobs <- jsonlite::fromJSON(arguments[[1L]], simplifyVector = FALSE)
report <- list(
  cases = lapply(jobs, measure), r_version = as.character(getRversion()),
  sdk_version = if (direct) NULL else as.character(packageVersion("nirs4all")),
  n4m_version = as.character(packageVersion("n4m")),
  library = getLoadedDLLs()[["n4m"]][["path"]], sdk_path = if (direct) NULL else system.file(package = "nirs4all")
)
cat(jsonlite::toJSON(report, auto_unbox = TRUE))
