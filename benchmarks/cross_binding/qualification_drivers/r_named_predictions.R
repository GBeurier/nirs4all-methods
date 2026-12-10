# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
mode <- args[[1L]]
jobs <- jsonlite::fromJSON(args[[2L]], simplifyVector = FALSE)

operand <- function(item) {
  file <- file(item$path, "rb")
  on.exit(close(file))
  data <- readBin(file, "double", n = item$rows * item$cols, size = 8L, endian = "little")
  stopifnot(length(data) == item$rows * item$cols)
  matrix(data, item$rows, item$cols, byrow = TRUE)
}

run <- function(job) {
  x <- operand(job$x)
  y <- operand(job$y)
  query <- operand(job$query)
  fit <- lapply(job$named, operand)
  if (!is.null(fit$sample_weight)) fit$sample_weight <- drop(fit$sample_weight)
  started <- Sys.time()
  if (mode == "sdk") {
    model <- nirs4all::nirs4all_fit_role_recipe(
      job$recipe, x, y, fit_inputs = fit, sample_ids = unlist(job$fit_ids)
    )
    predicted <- nirs4all::nirs4all_predict(model, query)
  } else {
    model <- n4m::n4m_role_pipeline(list(list(method_id = job$method, params = job$params)))
    trained <- do.call(n4m::n4m_estimator_fit, c(list(model, x, y), fit))
    predicted <- predict(trained, query)
  }
  elapsed_ms <- 1000 * as.numeric(difftime(Sys.time(), started, units = "secs"))
  recipe_sha256 <- if (mode == "sdk") digest::digest(file = job$recipe, algo = "sha256") else NULL
  list(
    id = job$id, elapsed_ms = elapsed_ms, recipe_sha256 = recipe_sha256,
    fit_ids = unlist(job$fit_ids), query_ids = unlist(job$query_ids),
    values = as.matrix(predicted), status = "ok"
  )
}

rows <- lapply(jobs, function(job) {
  tryCatch(run(job), error = function(error) {
    list(id = job$id, status = "error", reason = conditionMessage(error))
  })
})
maps <- readLines("/proc/self/maps")
libraries <- sub("^.*? (/)", "/", grep("/libn4m\\.so", maps, value = TRUE), perl = TRUE)
jsonlite::write_json(
  list(rows = rows, libraries = as.list(unique(libraries))),
  args[[3L]], auto_unbox = TRUE, digits = 17
)
