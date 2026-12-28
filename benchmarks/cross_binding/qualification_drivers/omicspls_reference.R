# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L || !args[1L] %in% c("direct", "sdk")) {
  stop("Usage: Rscript omicspls_reference.R direct|sdk REQUEST OUTPUT", call. = FALSE)
}
mode <- args[1L]
request <- jsonlite::read_json(args[2L])
runtime <- list(language_version = as.character(getRversion()), library = "OmicsPLS",
                library_version = as.character(utils::packageVersion("OmicsPLS")))
if (mode == "sdk") {
  source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
  runtime$sdk <- "nirs4all-r"
  runtime$sdk_version <- as.character(utils::packageVersion("nirs4all"))
  runtime$entrypoint <- "nirs4all::nirs4all_run + nirs4all::nirs4all_predict"
}

calibrate <- function(job) {
  row_matrix <- function(rows) do.call(rbind, lapply(rows, unlist, use.names = FALSE))
  X <- row_matrix(job$x_train)
  Y <- row_matrix(job$y_train)
  evaluation <- row_matrix(job$x_eval)
  rownames(X) <- rownames(Y) <- unlist(job$calibration_ids, use.names = FALSE)
  rownames(evaluation) <- unlist(job$evaluation_ids, use.names = FALSE)
  fit <- function(x, y) {
    stopifnot(nrow(x) < nrow(X) || identical(unname(x), unname(X)) && identical(unname(y), unname(Y)))
    params <- job$params
    OmicsPLS::o2m(x, y, n = params$n_predictive, nx = params$n_x_orthogonal,
                  ny = params$n_y_orthogonal, stripped = TRUE)
  }
  predict <- function(model, x) {
    loadNamespace("OmicsPLS")
    result <- stats::predict(model, x, XorY = "X")
    if (is.null(dim(result))) matrix(result, ncol = 1L) else result
  }
  if (mode == "sdk") {
    learner <- nirs4all::nirs4all_controller(fit, predict, multi_output = TRUE)
    fitted <- fit_recipe(list(list(model = learner)), X, Y, rownames(X))
    predictions <- as.matrix(nirs4all::nirs4all_predict(fitted, evaluation, rownames(evaluation))$y_pred)
  } else {
    predictions <- predict(fit(X, Y), evaluation)
  }
  stopifnot(nrow(predictions) == nrow(evaluation), ncol(predictions) == ncol(Y), all(is.finite(predictions)))
  list(id = job$id, sample_ids = job$evaluation_ids, values = unname(predictions))
}

reports <- lapply(request, calibrate)
jsonlite::write_json(list(runtime = runtime, cases = reports), args[3L], auto_unbox = TRUE, digits = 17)
