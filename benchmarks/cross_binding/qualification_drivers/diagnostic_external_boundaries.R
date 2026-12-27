# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Execute stock R calls and record their exact refusals on the qualification inputs.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
plan <- jsonlite::read_json(args[[1L]], simplifyVector = TRUE)
fit <- plan$dataset$fit
X <- matrix(fit$x$values, nrow = fit$x$shape[[1L]], ncol = fit$x$shape[[2L]], byrow = TRUE)
rownames(X) <- fit$sample_ids
step <- plan$step
press <- identical(step$implementation, "pls::plsr")
y <- if (press) plan$dataset$auxiliary$target$values else seq_len(nrow(X))
names(y) <- fit$sample_ids

refusal <- function(expr, expected) {
  result <- tryCatch(force(expr), error = identity)
  if (!inherits(result, "error")) stop("The stock diagnostic accepted the boundary input.")
  message <- conditionMessage(result)
  if (!grepl(expected, message, fixed = TRUE)) stop(message, call. = FALSE)
  message
}

captured <- new.env()
stock_call <- function(x, target) {
    stopifnot(identical(unname(x), unname(X)), identical(as.numeric(target), as.numeric(y)))
    if (press) {
      stopifnot(nrow(x) == 2L, ncol(x) == 1L, step$parameters$max_components == 1L)
      captured$messages <- vapply(seq_len(nrow(x)), function(row) {
        data <- data.frame(x = x[row, 1L], y = target[[row]])
        refusal(pls::plsr(y ~ x, data = data, ncomp = step$parameters$max_components, validation = "none"),
                "Invalid number of components, ncomp")
      }, character(1L))
    } else {
      stopifnot(identical(step$implementation, "pls::selectNcomp"), length(step$parameters) == 0L)
      captured$messages <- refusal(pls::selectNcomp(x, method = "onesigma"),
                                   "$ operator is invalid for atomic vectors")
    }
    list()
}
direct <- identical(plan$mode, "direct")
if (!direct) {
  source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
  # Core calls these functions in another R process, which receives a copy of these objects and leaves its record in a file.
  record <- tempfile(fileext = ".rds")
  controller <- local({
    environment(stock_call) <- environment()
    nirs4all::nirs4all_controller(function(X, y) {
      if (nrow(X) == length(fit$sample_ids)) {
        stock_call(X, y)
        saveRDS(as.list(captured), record)
      }
      list()
    }, function(state, X) numeric(nrow(X)))
  }, list2env(as.list(globalenv())))
}
started <- Sys.time()
if (direct) {
  invisible(stock_call(X, y))
} else {
  invisible(fit_recipe(list(list(model = controller)), X, y, rownames(X)))
}
elapsed_ms <- as.double(difftime(Sys.time(), started, units = "secs")) * 1000
if (!direct) captured <- readRDS(record)
stopifnot(is.character(captured$messages))
runtime <- list(
  sdk = if (direct) NULL else "nirs4all-r",
  sdk_version = if (direct) NULL else as.character(utils::packageVersion("nirs4all")),
  entrypoint = if (direct) step$implementation else "nirs4all::nirs4all_run",
  language_version = as.character(getRversion()),
  library = "pls", library_version = as.character(utils::packageVersion("pls")),
  elapsed_ms = elapsed_ms, timing_scope = if (direct) "Stock diagnostic call" else "R SDK fit and stock diagnostic call"
)
cat(jsonlite::toJSON(list(runtime = runtime, messages = unname(as.list(captured$messages))),
                     auto_unbox = TRUE, digits = 17))
