# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Keep the archived R reference warm and clock only the selection callable.
runtime <- list(R = as.character(getRversion()), pls = as.character(utils::packageVersion("pls")))
invisible(loadNamespace("pls"))
emit <- function(result) {
  cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = I(17)), "\n")
  flush(stdout())
}

configure <- function(request) {
  stopifnot(identical(digest::digest(file = request$source, algo = "sha256"), request$source_sha256))
  x <- do.call(rbind, lapply(request$x, unlist))
  y <- matrix(unlist(request$y), ncol = 1L)
  environment <- new.env()
  sys.source(request$source, envir = environment)
  select <- environment$select_features
  bindings <- as.list(body(select))
  stopifnot(identical(bindings[[length(bindings)]], quote(sort(unique(selected)))))
  capture <- length(bindings)
  prepare <- integer()
  evaluation_environment <- environment
  if (!is.null(request$fold_ids)) {
    # Inspect the archived recipe's own test sets before timing. The fixed-window
    # ABI accepts a prepared plan, so its independent operand also reuses that plan.
    defines <- function(expr) {
      is.call(expr) && identical(expr[[1L]], as.name("<-")) &&
        is.symbol(expr[[2L]]) && as.character(expr[[2L]]) %in% c("rows", "fold_size", "test_sets")
    }
    plan <- which(vapply(bindings, defines, logical(1)))
    stopifnot(length(plan) >= 2L)
    setup <- list2env(list(X = x), parent = environment)
    for (assignment in bindings[plan]) eval(assignment, setup)
    folds <- as.integer(unlist(request$fold_ids))
    stopifnot(identical(setup$test_sets, split(seq_along(folds), folds) |> unname()))
    if (isTRUE(request$prepared_plan)) {
      stopifnot(identical(plan, seq_len(length(plan)) + 1L))
      prepare <- plan
      evaluation_environment <- setup
    }
  }
  # The archive sorts columns for the observer. The C ABI fit also publishes
  # support before its observer does any ordering or held-out projection.
  compute_support <- select
  body(compute_support) <- as.call(c(bindings[-c(prepare, capture)], quote(selected)))
  environment(compute_support) <- evaluation_environment
  stopifnot(identical(select(x, y), sort(unique(compute_support(x, y)))))
  function(repeats) {
    elapsed <- 0
    for (i in seq_len(repeats)) {
      start <- microbenchmark::get_nanotime()
      columns <- compute_support(x, y)
      elapsed <- elapsed + (microbenchmark::get_nanotime() - start)
    }
    stopifnot(!anyDuplicated(columns))
    list(columns = as.list(sort(as.integer(columns)) - 1L), ms = elapsed / repeats / 1e6)
  }
}

emit(list(identity = runtime))
input <- file("stdin", open = "r")
repeat {
  line <- readLines(input, n = 1L, warn = FALSE)
  if (!length(line)) break
  emit(tryCatch({
    request <- jsonlite::fromJSON(line, simplifyVector = FALSE)
    if (!is.null(request$source)) {
      active <- configure(request)
      list(ready = TRUE)
    } else active(request$repeats)
  }, error = function(error) list(error = conditionMessage(error))))
}
close(input)
