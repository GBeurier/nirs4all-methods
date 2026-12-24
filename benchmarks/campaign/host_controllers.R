# Runs both forms of each R pair of host_nodes.json, directly and through the
# R SDK. host_controllers.py writes the request and judges the predictions.
library(nirs4all)
here <- dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "../cross_binding/model_references/prm_l1m.R"))
paths <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::fromJSON(paths[[1L]], simplifyMatrix = TRUE, simplifyDataFrame = FALSE)

# The library call, as a user writes it in `nirs4all_controller(fit, predict)`.
# The `n4m` parameters are variables of the expression.
library_call <- function(pair, code, ...)
  eval(parse(text = code), list2env(c(pair$n4m, list(...)), parent = globalenv()))

run_direct <- function(pair, form, X, y, new) {
  if (form == "reference")
    return(library_call(pair, pair$predict, X = new,
                        state = library_call(pair, pair$fit, X = X, y = y)))
  model <- do.call(n4m::n4m_constructor(pair$method), pair$n4m)
  predict(do.call(n4m::n4m_estimator_fit, c(list(model, X, y), pair$inputs)), new)
}

# Named lists stay objects in JSON when they are empty.
object <- function() structure(list(), names = character())

run_sdk <- function(pair, form, X, y, new) {
  if (form == "reference") {
    learner <- nirs4all_controller(function(X, y) library_call(pair, pair$fit, X = X, y = y),
      function(state, X) library_call(pair, pair$predict, X = X, state = state), pair$method)
    return(nirs4all_predict(nirs4all_fit(nirs4all_pipeline(learner = learner), X, y), new))
  }
  ids <- sprintf("s%03d", seq_along(y))
  array <- function(type, shape, values) list(dtype = type, shape = as.list(shape), values = values)
  source <- list(name = "spectra", sample_ids = ids, representation_id = "tabular_numeric",
    axes = list("sample", "feature"), feature_names = colnames(X),
    axis_units = object(),
    axis_coordinates = object(), array = array("float64", dim(X), X))
  classes <- identical(pair$n4m_role, "classifier")
  dataset <- list(schema = "nirs4all.dataset.v1", schema_version = 1L, origin_ids = ids,
    fold_ids = rep_len(c("a", "b", "c"), length(ids)), dataset = list(
      schema = "nirs4all.multimodal-dataset", schema_version = 1L, name = "host-controllers",
      task_type = if (classes) "classification" else "regression", sample_ids = ids,
      sources = list(source), target_names = list("response"),
      y = array(if (classes) "int64" else "float64", length(y), if (classes) as.integer(y) else y),
      groups = NULL, partitions = array("<U5", length(y), rep("train", length(y)))))
  step <- list(method_id = pair$method, role = pair$n4m_role, params = pair$n4m,
               allow_training_rows_in_artifact = isTRUE(pair$retains_rows))
  operands <- NULL
  if (!is.null(pair$inputs)) {
    step$fit_inputs <- lapply(pair$inputs, function(value) list(source = TRUE))
    operands <- lapply(pair$inputs, function(value) stats::setNames(as.list(value), colnames(X)))
  }
  model <- nirs4all_run_pipeline(dataset, list(steps = list(step),
    candidates = list(object())), operands = operands)
  nirs4all_pipeline_predict(model, new)$outputs[[1L]]$predictions[[1L]]$values
}

results <- lapply(request, function(pair) {
  colnames(pair$x) <- paste0("x", seq_len(ncol(pair$x)))
  outputs <- errors <- object()
  for (form in c("n4m", "reference")) for (route in c("direct", "pipeline")) {
    run <- if (route == "direct") run_direct else run_sdk
    values <- tryCatch(lapply(c(0:2, -1L), function(k) {
      new <- pair$fold == k
      fit <- !new & pair$fold >= 0
      values <- run(pair, form, pair$x[fit, ], pair$y[fit], pair$x[new, ])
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
