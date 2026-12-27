# Runs both forms of each R pair of host_nodes.json, directly and through the
# R SDK. host_controllers.py writes the request and judges the predictions.
library(nirs4all)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
# Core runs a controller in another R process, which receives the environments of its functions but the global one.
helpers <- new.env()
sys.source(file.path(here, "../cross_binding/model_references/prm_l1m.R"), helpers)
paths <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::fromJSON(paths[[1L]], simplifyMatrix = TRUE, simplifyDataFrame = FALSE)

# The library call, as a user writes it in `nirs4all_controller(fit, predict)`.
# The `n4m` parameters are variables of the expression.
library_call <- local(function(pair, code, ...)
  eval(parse(text = code), list2env(c(pair$n4m, list(...)), parent = parent.env(environment()))), helpers)

# Three validation folds, then the refit and its held-out rows.
split_rows <- function(fold) lapply(c(0:2, -1L), function(k) list(fit = fold != k & fold >= 0, new = fold == k))

run_direct <- function(pair, form) lapply(split_rows(pair$fold), function(rows) {
  X <- pair$x[rows$fit, ]
  y <- pair$y[rows$fit]
  new <- pair$x[rows$new, ]
  if (form == "reference")
    return(library_call(pair, pair$predict, X = new,
                        state = library_call(pair, pair$fit, X = X, y = y)))
  model <- do.call(n4m::n4m_constructor(pair$method), pair$n4m)
  predict(do.call(n4m::n4m_estimator_fit, c(list(model, X, y), pair$inputs)), new)
})

# Named lists stay objects in JSON when they are empty.
object <- function() structure(list(), names = character())

# One run of the public entry point, with the same three folds. Its final model predicts the held-out rows.
run_sdk <- function(pair, form) {
  names <- colnames(pair$x)
  library_call <- library_call
  named <- function(X) structure(X, dimnames = list(NULL, names))
  classes <- form == "n4m" && identical(pair$n4m_role, "classifier")
  step <- list(model = if (form == "n4m")
    do.call(nirs4all_operator, c(list(paste0("n4m:", pair$method)), pair$n4m)) else
    # The process that predicts has not run the fit. The methods of `predict` are in the packages that the fit loaded.
    nirs4all_controller(function(X, y) list(state = library_call(pair, pair$fit, X = named(X), y = y),
                                            packages = loadedNamespaces()),
      function(model, X) {
        for (package in model$packages) loadNamespace(package)
        as.numeric(library_call(pair, pair$predict, X = named(X), state = model$state))
      }))
  if (form == "n4m" && isTRUE(pair$retains_rows)) step$allow_training_rows_in_artifact <- TRUE
  if (form == "n4m" && !is.null(pair$inputs)) step$fit_inputs <- lapply(pair$inputs, function(value)
    list(features = stats::setNames(as.list(value), names)))
  ids <- sprintf("s%03d", seq_along(pair$fold))
  rows <- split_rows(pair$fold)
  train <- pair$fold >= 0
  data <- nirs4all_dataset(pair$x[train, ], if (classes) as.integer(pair$y[train]) else pair$y[train],
    sample_ids = ids[train], task_type = if (classes) "classification" else "regression",
    folds = lapply(1:3, function(k) list(fold_id = paste0("fold", k),
      train_sample_ids = ids[rows[[k]]$fit], validation_sample_ids = ids[rows[[k]]$new])))
  run <- nirs4all_run(list(step), data, save_artifacts = FALSE, save_charts = FALSE)
  found <- run$outcome$oof_averages[[1L]]$predictions
  values <- stats::setNames(unlist(found$values), vapply(found$unit_ids, `[[`, "", "id"))
  stopifnot(setequal(names(values), ids[train]))
  held_out <- nirs4all_predict(run, pair$x[!train, ], ids[!train])
  stopifnot(identical(held_out$sample_ids, ids[!train]))
  c(lapply(rows[1:3], function(row) values[ids[row$new]]), list(held_out$y_pred))
}

results <- lapply(request, function(pair) {
  colnames(pair$x) <- paste0("x", seq_len(ncol(pair$x)))
  outputs <- errors <- object()
  for (form in c("n4m", "reference")) for (route in c("direct", "pipeline")) {
    run <- if (route == "direct") run_direct else run_sdk
    values <- tryCatch(lapply(run(pair, form), function(values) {
      if (is.factor(values)) values <- as.character(values)
      # 17 digits restore every double. `toJSON` writes 15.
      sprintf("%.17g", as.numeric(unlist(values)))
    }), error = conditionMessage)
    if (!is.list(values)) errors[[paste(form, route)]] <- values else
      outputs[[form]][[route]] <- values
  }
  list(outputs = outputs, errors = errors)
})
writeLines(jsonlite::toJSON(results, auto_unbox = TRUE), paths[[2L]])
