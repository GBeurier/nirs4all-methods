# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
mode <- args[[1L]]
jobs <- jsonlite::read_json(args[[2L]])

partition <- function(block) {
  x <- do.call(rbind, lapply(block$x, unlist, use.names = FALSE))
  rownames(x) <- unlist(block$sample_ids, use.names = FALSE)
  x
}

measure <- function(job) {
  fit_x <- partition(job$data$fit)
  train_y <- if (is.null(job$data$fit$y)) NULL else as.numeric(unlist(job$data$fit$y))
  calibration <- job$observation != "heldout_predict"
  query <- if (calibration) fit_x else partition(job$data$evaluate)
  constructor <- n4m::n4m_constructor(job$method)
  requested <- list(parameters = job$parameters, blocks = job$blocks, observation = job$observation)
  fit <- function(X, y, params) {
    object <- do.call(constructor, lapply(params$parameters, unlist))
    n4m::n4m_estimator_fit(object, X, if (is.null(train_y)) NULL else y, blocks = unlist(params$blocks))
  }
  observe <- function(model, X, operation) {
    switch(operation,
      block_reconstruction_0 = n4m::n4m_fit_result(model)$block_reconstruction_0,
      calibration_fitted = n4m::n4m_fit_result(model)$predictions,
      heldout_predict = predict(model, X),
      stop("Unknown multiblock observation"))
  }
  started <- microbenchmark::get_nanotime()
  recipe_sha <- NULL
  if (mode == "cli") {
    values <- observe(fit(fit_x, train_y, requested), query, job$observation)
  } else {
    key <- "r.qualification.multiblock.binding"
    recipe <- list(pipeline = list(list(model = list(class = key, params = requested))))
    jsonlite::write_json(recipe, job$recipe, auto_unbox = TRUE, digits = NA)
    observed <- new.env()
    factory <- function(params) {
      stopifnot(identical(params$observation, job$observation))
      nirs4all::nirs4all_controller(name = key, fit = function(X, y) {
        stopifnot(identical(rownames(X), rownames(fit_x)))
        model <- fit(X, y, params)
        if (calibration) observed$values <- observe(model, X, params$observation)
        model
      }, predict = function(model, X) {
        stopifnot(identical(rownames(X), rownames(query)))
        as.numeric(observe(model, X, params$observation))
      })
    }
    pipeline <- nirs4all::nirs4all_r_pipeline_from_recipe(job$recipe, setNames(list(factory), key))
    model <- nirs4all::nirs4all_fit(pipeline, fit_x, if (is.null(train_y)) seq_len(nrow(fit_x)) else train_y)
    values <- if (calibration) observed$values else nirs4all::nirs4all_predict(model, query)
    recipe_sha <- digest::digest(file = job$recipe, algo = "sha256")
  }
  elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  values <- as.matrix(values)
  stopifnot(nrow(values) == nrow(query), all(is.finite(values)))
  list(id = job$id, values = values, sample_ids = as.list(rownames(query)),
       elapsed_ms = elapsed_ms, recipe_sha256 = recipe_sha)
}

rows <- lapply(jobs, measure)
maps <- grep("/libn4m\\.so", readLines("/proc/self/maps"), value = TRUE)
libraries <- unique(sub("^.*? (/)", "/", maps, perl = TRUE))
stopifnot(length(libraries) == 1L)
jsonlite::write_json(list(rows = rows, library_sha256 = digest::digest(file = libraries[[1L]], algo = "sha256")),
                     args[[3L]], auto_unbox = TRUE, digits = NA)
