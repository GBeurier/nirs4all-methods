# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
suppressPackageStartupMessages(library(n4m))
arguments <- commandArgs(TRUE)
direct <- length(arguments) == 2L && identical(arguments[[2L]], "direct")
if (!direct) suppressPackageStartupMessages(library(nirs4all))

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
  received <- new.env(parent = emptyenv())
  fit_affine <- function(x, target) {
      received$fit_x <- x
      received$fit_y <- target
      params <- job$params
      procedure <- n4m_linear_stack_compress(unlist(params$base_intercepts), unlist(params$meta_weights),
                                              unlist(params$meta_intercept))
      result <- n4m_run_typed(procedure, matrix_rows(params$base_coefficients))
      n4m_model_import_linear_predictor(result$coefficients$value, as.vector(result$intercept$value), nrow(x))
  }
  predict_affine <- function(state, x) {
      if (identical(rownames(x), rownames(query))) received$evaluate_x <- x
      drop(n4m_predict(state, x))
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
    factory <- function(params) {
      stopifnot(isTRUE(all.equal(params$affine, job$params, check.attributes = FALSE)))
      nirs4all_controller(name = "qualification-affine-stack", fit = fit_affine, predict = predict_affine)
    }
    model <- nirs4all_fit(nirs4all_r_pipeline_from_recipe(source, setNames(list(factory), key)), X, y)
    prediction <- nirs4all_predict(model, query)
    digest <- digest::digest(file = source, algo = "sha256")
  }
  stopifnot(identical(received$fit_x, X), identical(as.double(received$fit_y), as.double(y)),
            identical(received$evaluate_x, query), length(prediction) == nrow(query))
  values <- list(id = job$id, fit_ids = as.list(rownames(received$fit_x)),
       evaluate_ids = as.list(rownames(received$evaluate_x)),
       fit_x = binary64(t(received$fit_x)), fit_y = binary64(received$fit_y),
       evaluate_x = binary64(t(received$evaluate_x)), predictions = binary64(prediction))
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
