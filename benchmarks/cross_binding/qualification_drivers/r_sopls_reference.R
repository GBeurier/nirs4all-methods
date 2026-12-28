# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[[1L]] %in% c("cli", "sdk"))
mode <- args[[1L]]
plan <- jsonlite::read_json(args[[2L]])
if (mode == "sdk") {
  suppressPackageStartupMessages(library(nirs4all))
  source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
}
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
    data <- data.frame(row.names = seq_len(nrow(X)))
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
  # The held-out row of the fold is not a calibration row.
  values <- if (calibration && nrow(query) == nrow(model$fitted$fitted)) model$fitted$fitted else {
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
    params <- jsonlite::read_json(job$recipe)$pipeline[[1L]]$model$params
    widths <- as.integer(unlist(params$widths))
    components <- as.integer(unlist(params$components))
    stopifnot(identical(widths, as.integer(requested$widths)),
              identical(components, as.integer(requested$components)),
              identical(params$calibration, requested$calibration))
    # Core runs these functions in other R processes, which do not receive the global environment.
    fit_reference <- fit_reference
    predict_reference <- predict_reference
    model <- nirs4all_controller(function(X, y) {
      stopifnot(nrow(X) < nrow(calibration) || identical(X, unname(calibration)))
      fit_reference(X, y, widths, components)
    }, function(state, X) {
      loadNamespace("multiblock")
      predict_reference(state, X, params$calibration)
    })
    calibration <- X
    fitted <- fit_recipe(list(list(model = model)), X, y, rownames(X))
    predicted <- nirs4all_predict(fitted, query, rownames(query))
    stopifnot(identical(predicted$sample_ids, rownames(query)))
    values <- predicted$y_pred
    digest <- digest::digest(file = job$recipe, algo = "sha256")
  }
  list(id = job$id, sample_ids = as.list(rownames(query)), values = as.list(as.numeric(values)),
       elapsed_ms = (microbenchmark::get_nanotime() - started) / 1e6, recipe_sha256 = digest)
}

jsonlite::write_json(lapply(plan, measure), args[[3L]], auto_unbox = TRUE, digits = NA, null = "null")
