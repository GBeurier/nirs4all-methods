# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[[1L]] %in% c("cli", "sdk"))
mode <- args[[1L]]
plan <- jsonlite::read_json(args[[2L]])
if (mode == "sdk") suppressPackageStartupMessages(library(nirs4all))
stopifnot(as.character(utils::packageVersion("multiblock")) == "0.8.10")

partition <- function(block) {
  matrix <- do.call(rbind, lapply(block$x, unlist, use.names = FALSE))
  rownames(matrix) <- unlist(block$sample_ids, use.names = FALSE)
  matrix
}

fit_reference <- function(X, y, widths, components) {
  boundaries <- c(0L, cumsum(widths))
  blocks <- paste0("block", seq_along(widths))
  frame <- function(X, y) {
    data <- data.frame(row.names = rownames(X))
    data$Y <- I(matrix(y, nrow(X)))
    for (i in seq_along(widths)) {
      data[[blocks[[i]]]] <- I(X[, (boundaries[[i]] + 1L):boundaries[[i + 1L]], drop = FALSE])
    }
    data
  }
  fitted <- multiblock::sopls(stats::reformulate(blocks, response = "Y"), ncomp = components,
                              data = frame(X, y), validation = "none")
  list(fitted = fitted, frame = frame, components = components)
}

predict_reference <- function(model, query, calibration) {
  values <- if (calibration) model$fitted$fitted else {
    response <- numeric(nrow(query))
    stats::predict(model$fitted, newdata = model$frame(query, response), ncomp = model$components)
  }
  index <- which(dimnames(values)[[3L]] == paste(model$components, collapse = ","))
  stopifnot(length(index) == 1L)
  as.numeric(values[, , index])
}

measure <- function(job) {
  X <- partition(job$data$fit)
  y <- as.numeric(unlist(job$data$fit$y))
  query <- if (job$calibration) X else partition(job$data$evaluate)
  requested <- list(widths = unlist(job$widths), components = unlist(job$components),
                    calibration = job$calibration)
  started <- microbenchmark::get_nanotime()
  digest <- NULL
  if (mode == "cli") {
    fitted <- fit_reference(X, y, requested$widths, requested$components)
    values <- predict_reference(fitted, query, requested$calibration)
  } else {
    key <- "r.qualification.multiblock.sopls"
    recipe <- list(pipeline = list(list(model = list(class = key, params = requested))))
    jsonlite::write_json(recipe, job$recipe, auto_unbox = TRUE, digits = NA)
    seen <- new.env()
    factory <- function(params) {
      widths <- as.integer(unlist(params$widths))
      components <- as.integer(unlist(params$components))
      stopifnot(identical(widths, as.integer(requested$widths)),
                identical(components, as.integer(requested$components)),
                identical(params$calibration, requested$calibration))
      nirs4all_controller(name = key, fit = function(X, y) {
        seen$fit <- rownames(X)
        fit_reference(X, y, widths, components)
      }, predict = function(state, X) {
        seen$query <- rownames(X)
        predict_reference(state, X, params$calibration)
      })
    }
    pipeline <- nirs4all_r_pipeline_from_recipe(job$recipe, setNames(list(factory), key))
    fitted <- nirs4all_fit(pipeline, X, y)
    values <- nirs4all_predict(fitted, query)
    stopifnot(identical(seen$fit, rownames(X)), identical(seen$query, rownames(query)))
    digest <- digest::digest(file = job$recipe, algo = "sha256")
  }
  list(id = job$id, sample_ids = as.list(rownames(query)), values = as.list(as.numeric(values)),
       elapsed_ms = (microbenchmark::get_nanotime() - started) / 1e6, recipe_sha256 = digest)
}

jsonlite::write_json(lapply(plan, measure), args[[3L]], auto_unbox = TRUE, digits = NA, null = "null")
