# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Fit and transform matched spectral cases through the Methods R binding.
#
# Usage: Rscript --vanilla direct_spectral.R REQUEST.json OUT.json
#
# Nothing here is specific to a method: the binding's exported constructor of the method id is
# called with the typed parameters, n4m_estimator_fit() receives the fit inputs (y, axis, X_target)
# and n4m_estimator_transform() returns the held-out matrix, written to the case's `output` file as
# row-major little-endian float64. Doubles in the request are IEEE-754 bit patterns and matrices
# are binary files, so nothing is rounded between the harness and the host.
suppressPackageStartupMessages({
  library(n4m)
  library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript direct_spectral.R REQUEST.json OUT.json", call. = FALSE)
request <- fromJSON(args[[1L]], simplifyVector = FALSE)
# A case with `sdk_recipe` runs this recipe of the nirs4all SDK in place of the binding call.
if (any(vapply(request$cases, function(item) !is.null(item$sdk_recipe), NA)))
  source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))

read_f64 <- function(path) {
  size <- file.info(path)$size
  if (is.na(size) || size %% 8L != 0L) stop(path, ": not a float64 array", call. = FALSE)
  readBin(path, "double", n = size %/% 8L, size = 8L, endian = "little")
}
matrix_of <- function(path, rows, cols) {
  values <- read_f64(path)
  if (length(values) != rows * cols) {
    stop(sprintf("%s: expected %d values, got %d", path, rows * cols, length(values)), call. = FALSE)
  }
  matrix(values, nrow = rows, ncol = cols, byrow = TRUE)
}
from_bits <- function(bits) {
  bytes <- as.raw(strtoi(substring(bits, seq(1L, 15L, 2L), seq(2L, 16L, 2L)), 16L))
  readBin(bytes, "double", n = 1L, size = 8L, endian = "big")
}
typed_value <- function(item) {
  switch(item$type,
    int = as.integer(item$int),
    double = from_bits(item$bits),
    bool = isTRUE(item$bool),
    enum = item$text,
    double_array = vapply(item$list, from_bits, numeric(1)),
    int_array = vapply(item$integers, as.integer, integer(1)),
    stop("unsupported parameter type ", item$type, call. = FALSE))
}
constructors <- getFromNamespace(".n4m_method_constructors", "n4m")

run_case <- function(item) {
  operation <- if (is.null(item$operation)) "transform" else item$operation
  files <- item$files
  x <- matrix_of(files$x, item$rows, item$x_cols)
  y <- if (nzchar(files$y)) matrix_of(files$y, item$rows, item$y_cols) else NULL
  params <- lapply(item$params, typed_value)
  names(params) <- vapply(item$params, function(p) p$name, character(1))
  constructor <- constructors[[item$method_id]]
  if (is.null(constructor)) stop("no n4m R constructor for ", item$method_id, call. = FALSE)
  model <- do.call(getExportedValue("n4m", constructor), params)
  if (operation == "split") {
    groups <- if (is.null(item$groups_decimal)) NULL else unlist(item$groups_decimal)
    folds <- lapply(n4m_split(model, x, y, groups), function(fold) {
      list(train = as.list(fold$train - 1), test = as.list(fold$test - 1))
    })
    return(list(status = "ok", folds = folds))
  }
  eval_cols <- if (is.null(item$eval_cols)) item$x_cols else item$eval_cols
  evaluation <- if (nzchar(files$x_eval)) matrix_of(files$x_eval, item$eval_rows, eval_cols) else x
  axis <- if (nzchar(files$axis)) read_f64(files$axis) else NULL
  target <- if (nzchar(files$x_target)) matrix_of(files$x_target, item$target_rows, item$x_cols) else NULL
  weights <- if (!is.null(files$sample_weight) && nzchar(files$sample_weight)) read_f64(files$sample_weight) else NULL
  augment <- function() {
    if (is.null(item$sdk_recipe)) {
      return(n4m_augment(model, x, y = if (operation == "procedure") y else NULL, axis = axis))
    }
    ids <- sprintf("row%d", seq_len(nrow(x)))
    axes <- if (!is.null(axis)) list(wavelengths = axis, unit = item$axis_unit)
    run <- do.call(fit_recipe, c(list(item$sdk_recipe, x, as.vector(y), ids), axes))
    # The rows of the training set come first in the block, then one new row for each of them.
    block <- run$blocks[[length(run$blocks)]]
    made <- seq_len(nrow(x)) + nrow(x)
    stopifnot(identical(unlist(block$sample_ids[-made]), ids), identical(unlist(block$parents), ids))
    values <- do.call(rbind, lapply(block$values[made], as.numeric))
    if (is.null(block$mixing)) return(values)
    list(X = values, Y = as.numeric(unlist(block$targets[made])),
         lineage = list(partner_indices = match(vapply(block$mixing, `[[`, "", "partner"), ids),
                        primary_weights = vapply(block$mixing, `[[`, 0, "primary_weight")))
  }
  bits <- function(value) paste(sprintf("%02x", as.integer(
    writeBin(as.double(value), raw(), size = 8L, endian = "big"))), collapse = "")
  draws <- item$fit_inputs$draws
  if (!is.null(draws)) draws <- lapply(draws, function(record) as.double(unlist(record$values)))
  if (operation == "procedure") {
    if (inherits(model, "n4m_augmenter")) {
      augmented <- augment()
      if (is.matrix(augmented)) {
        raw <- list(list(name = "X", kind = "double_matrix", value = augmented))
      } else {
        raw <- list(list(name = "X", kind = "double_matrix", value = augmented$X),
                  list(name = "Y", kind = "double_matrix", value = as.matrix(augmented$Y)),
                  list(name = "partner_indices", kind = "int64_vector",
                       value = as.character(augmented$lineage$partner_indices - 1)),
                  list(name = "primary_weights", kind = "double_matrix",
                       value = matrix(augmented$lineage$primary_weights, ncol = 1L)))
      }
    } else {
      raw <- n4m_run_typed(model, x, y, axis = axis, X_target = target,
                           fold_ids = unlist(item$fit_inputs$fold_ids), draws = draws,
                           labels = unlist(item$category_inputs$labels),
                           groups = unlist(item$category_inputs$groups))
    }
    outputs <- lapply(raw, function(entry) {
      value <- entry$value
      if (entry$kind == "scalar") return(list(name = entry$name, kind = entry$kind, value = bits(value)))
      values <- if (entry$kind == "double_matrix") {
        lapply(seq_len(nrow(value)), function(row) as.list(vapply(value[row, ], bits, character(1))))
      } else as.list(value)
      list(name = entry$name, kind = entry$kind, values = values)
    })
    result <- list(status = "ok", outputs = unname(outputs), numeric_encoding = "f64be-hex")
    if (!is.null(item$sdk_recipe)) {
      result$recipe_sha256 <- digest::digest(file = item$sdk_recipe, algo = "sha256")
    }
    return(result)
  }
  result <- list(status = "ok")
  if (operation == "affine_stack_prediction") {
    affine <- n4m_run(model, x)
    predictor <- n4m_model_import_linear_predictor(affine$coefficients, drop(affine$intercept),
                                                   item$source_training_samples)
    out <- as.matrix(n4m_predict(predictor, evaluation))
  } else if (!is.null(files$external_parameter) && nzchar(files$external_parameter)) {
    tail <- lapply(request$terminal$params, typed_value)
    names(tail) <- vapply(request$terminal$params, function(p) p$name, character(1))
    pipeline <- n4m_role_pipeline(list(list(method_id = item$method_id, params = params),
                                      list(method_id = request$terminal$method_id, params = tail)))
    fitted <- n4m_estimator_fit(pipeline, x, y, external_parameter = read_f64(files$external_parameter))
    out <- n4m_estimator_transform(fitted, evaluation, external_parameter = read_f64(files$evaluate_parameter))
  } else if (operation == "augment") {
    out <- augment()
    if (!is.null(item$sdk_recipe)) {
      result$recipe_sha256 <- digest::digest(file = item$sdk_recipe, algo = "sha256")
    }
  } else if (operation %in% c("predict_labels", "decision_scores", "predict_probabilities")) {
    if (!is.null(item$sdk_recipe)) {
      fitted <- fit_recipe(item$sdk_recipe, x, as.vector(y), sprintf("row%d", seq_len(nrow(x))))
      predicted <- nirs4all::nirs4all_predict(fitted, evaluation)
      values <- switch(operation,
        predict_labels = as.numeric(predicted$y_pred),
        predict_probabilities = predicted$y_proba,
        decision_scores = {
          # The SDK gives labels and probabilities. The scores come from the Methods model in the exported file.
          file <- tempfile(fileext = ".n4a")
          on.exit(unlink(file), add = TRUE)
          nirs4all::nirs4all_export(fitted, file)
          predict(n4m_estimator_import(fitted_steps(file)[[1L]]$n4me), evaluation, type = "decision")
        })
      out <- as.matrix(values)
      result$recipe_sha256 <- digest::digest(file = item$sdk_recipe, algo = "sha256")
    } else {
      fitted <- n4m_estimator_fit(model, x, as.vector(y))
      type <- switch(operation, predict_labels = "class", decision_scores = "decision",
                     predict_probabilities = "prob")
      out <- as.matrix(predict(fitted, evaluation, type = type))
    }
  } else {
    fitted <- n4m_estimator_fit(model, x, y, axis = axis, X_target = target, sample_weight = weights,
                                blocks = unlist(item$fit_inputs$blocks),
                                feature_groups = unlist(item$fit_inputs$feature_groups),
                                fold_ids = unlist(item$fit_inputs$fold_ids),
                                groups = unlist(item$category_inputs$groups), draws = draws)
    if (operation == "selector_fit") {
      fit <- n4m_fit_result(fitted)
      outputs <- lapply(names(fit), function(name) {
        value <- fit[[name]]
        if (is.matrix(value)) {
          values <- lapply(seq_len(nrow(value)), function(row) as.list(vapply(value[row, ], bits, character(1))))
          return(list(name = name, kind = "double_matrix", values = values))
        }
        if (is.numeric(value)) {
          return(list(name = name, kind = "double_matrix", values = list(as.list(vapply(value, bits, character(1))))))
        }
        list(name = name, kind = "string_vector", values = as.list(value))
      })
      return(list(status = "ok", selected_indices = as.list(n4m_selected_indices(fitted) - 1),
                  outputs = outputs, numeric_encoding = "f64be-hex"))
    }
    out <- switch(operation,
      predict = as.matrix(predict(fitted, evaluation)),
      retention = matrix(as.double(n4m_sample_mask(fitted, evaluation, y)), ncol = 1L),
      n4m_estimator_transform(fitted, evaluation))
    if (isTRUE(item$observe_calibration)) {
      calibrated <- n4m_estimator_transform(fitted, x)
      writeBin(as.double(t(calibrated)), paste0(item$output, ".calibration"), size = 8L, endian = "little")
    }
    if (isTRUE(item$observe_axis)) {
      fitted_result <- n4m_fit_result(fitted)
      writeBin(as.double(fitted_result$axis), paste0(item$output, ".axis"), size = 8L, endian = "little")
      result$axis_unit <- as.list(fitted_result$axis_unit)
    }
  }
  writeBin(as.double(t(out)), item$output, size = 8L, endian = "little")
  c(result, list(rows = nrow(out), cols = ncol(out)))
}

mapped_libraries <- function() {
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
}
results <- lapply(request$cases, function(item) {
  started <- microbenchmark::get_nanotime()
  outcome <- tryCatch(run_case(item), error = function(error) {
    list(status = "refused", reason = conditionMessage(error), error_kind = class(error)[[1L]],
         native_status = NULL)
  })
  outcome$id <- item$id
  outcome$elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  outcome
})
runtime <- list(
  r = as.character(getRversion()), platform = R.version$platform,
  package = "n4m", package_version = as.character(packageVersion("n4m")),
  native_version = n4m_version(), mapped_libn4m = as.list(mapped_libraries()))
writeLines(toJSON(list(runtime = runtime, cases = results), auto_unbox = TRUE, null = "null",
                  digits = NA), args[[2L]])
