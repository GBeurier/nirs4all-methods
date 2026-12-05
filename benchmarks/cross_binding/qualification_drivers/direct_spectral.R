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
    stop("unsupported parameter type ", item$type, call. = FALSE))
}
constructors <- getFromNamespace(".n4m_method_constructors", "n4m")

run_case <- function(item) {
  files <- item$files
  x <- matrix_of(files$x, item$rows, item$x_cols)
  evaluation <- if (nzchar(files$x_eval)) matrix_of(files$x_eval, item$eval_rows, item$x_cols) else x
  y <- if (nzchar(files$y)) matrix_of(files$y, item$rows, item$y_cols) else NULL
  axis <- if (nzchar(files$axis)) read_f64(files$axis) else NULL
  target <- if (nzchar(files$x_target)) matrix_of(files$x_target, item$target_rows, item$x_cols) else NULL
  params <- lapply(item$params, typed_value)
  names(params) <- vapply(item$params, function(p) p$name, character(1))
  constructor <- constructors[[item$method_id]]
  if (is.null(constructor)) stop("no n4m R constructor for ", item$method_id, call. = FALSE)
  model <- do.call(getExportedValue("n4m", constructor), params)
  fitted <- n4m_estimator_fit(model, x, y, axis = axis, X_target = target)
  out <- n4m_estimator_transform(fitted, evaluation)
  writeBin(as.double(t(out)), item$output, size = 8L, endian = "little")
  list(status = "ok", rows = nrow(out), cols = ncol(out))
}

mapped_libraries <- function() {
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
}
results <- lapply(request$cases, function(item) {
  outcome <- tryCatch(run_case(item), error = function(error) {
    list(status = "refused", reason = conditionMessage(error), error_kind = class(error)[[1L]],
         native_status = NULL)
  })
  outcome$id <- item$id
  outcome
})
runtime <- list(
  r = as.character(getRversion()), platform = R.version$platform,
  package = "n4m", package_version = as.character(packageVersion("n4m")),
  native_version = n4m_version(), mapped_libn4m = as.list(mapped_libraries()))
writeLines(toJSON(list(runtime = runtime, cases = results), auto_unbox = TRUE, null = "null",
                  digits = NA), args[[2L]])
