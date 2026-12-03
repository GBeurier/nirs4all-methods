# Execute planned R SDK SIMPLS alternatives from one materialized case.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Usage: Rscript run_pipeline_qualification.R PLAN DATASET METHOD SCENARIO",
       call. = FALSE)
}
plan <- jsonlite::read_json(args[[1L]])
inputs <- jsonlite::read_json(args[[2L]])
run_ids <- vapply(plan, `[[`, character(1), "id")
if (!length(run_ids) || anyDuplicated(run_ids)) {
  stop("The plan must contain distinct alternatives.", call. = FALSE)
}

dataset_partition <- function(partition) {
  ids <- vapply(partition$sample_ids, identity, character(1))
  rows <- partition$x
  if (!length(ids) || anyDuplicated(ids) || length(rows) != length(ids) ||
      !length(rows[[1L]]) || any(lengths(rows) != length(rows[[1L]]))) {
    stop("The partition must contain one dense row per unique sample ID.", call. = FALSE)
  }
  values <- unlist(rows, use.names = FALSE)
  targets <- unlist(partition$y, use.names = FALSE)
  if (!is.numeric(values) || !all(is.finite(values)) || !is.numeric(targets) ||
      !all(is.finite(targets)) || length(targets) != length(ids)) {
    stop("Expected finite numeric data and one target per sample.", call. = FALSE)
  }
  features <- unlist(partition$feature_names, use.names = FALSE)
  if (!is.null(features) && length(features) != length(rows[[1L]])) {
    stop("Feature names must match the dense row width.", call. = FALSE)
  }
  list(ids = ids, x = matrix(values, nrow = length(ids), byrow = TRUE,
                            dimnames = list(ids, features)), y = targets)
}

fit <- dataset_partition(inputs$fit)
evaluate <- dataset_partition(inputs$evaluate)
if (length(intersect(fit$ids, evaluate$ids)) || ncol(fit$x) != ncol(evaluate$x) ||
    !identical(colnames(fit$x), colnames(evaluate$x))) {
  stop("Fit and evaluation samples must be disjoint and share a feature layout.",
       call. = FALSE)
}

versions <- function(package) as.character(utils::packageVersion(package))

reference_controller <- function(params) {
  supported <- c("ncomp", "center", "scale", "validation", "method")
  if (!setequal(names(params), supported) || !identical(params$method, "simpls") ||
      !identical(params$validation, "none")) {
    stop("Expected explicit SIMPLS parameters and no internal validation.", call. = FALSE)
  }
  nirs4all::nirs4all_controller(
    function(x, y) {
      do.call(pls::plsr, c(list(formula = y ~ x, data = list(x = x, y = y)), params))
    },
    function(state, x) {
      as.numeric(stats::predict(state, newdata = list(x = x), ncomp = params$ncomp))
    },
    "pls:simpls"
  )
}

measure <- function(alternative) {
  recipe <- alternative$recipe
  nodes <- recipe$pipeline
  if (!setequal(names(recipe), c("language", "pipeline", "preprocessing")) ||
      !identical(recipe$language, "R") || !identical(recipe$preprocessing, "legacy") ||
      length(nodes) != 3L ||
      !identical(vapply(nodes, `[[`, character(1), "kind"), c("input", "transform", "model")) ||
      !setequal(names(nodes[[1L]]), c("id", "kind", "inputs")) ||
      length(nodes[[1L]]$inputs) || !identical(nodes[[2L]]$inputs, list(nodes[[1L]]$id)) ||
      !identical(nodes[[3L]]$inputs, list(nodes[[2L]]$id)) ||
      !identical(nodes[[2L]]$call, "nirs4all_snv")) {
    stop("Expected an R local-controller input, SNV and one SIMPLS learner.", call. = FALSE)
  }
  ids <- vapply(nodes, `[[`, character(1), "id")
  properties <- c("id", "kind", "inputs", "call", "library", "library_version", "params")
  if (any(!nzchar(ids)) || anyDuplicated(ids) ||
      !setequal(names(nodes[[2L]]), properties) || !setequal(names(nodes[[3L]]), properties) ||
      !setequal(names(nodes[[2L]]$params), c("ddof", "with_mean", "with_std"))) {
    stop("Expected explicit step parameters and distinct node IDs.", call. = FALSE)
  }
  model <- nodes[[3L]]
  library <- switch(model$call, nirs4all_pls = "n4m", "pls::plsr" = "pls")
  if (is.null(library) || !identical(library, model$library) ||
      !identical(model$library_version, versions(library)) ||
      !identical(nodes[[2L]]$library, "n4m") ||
      !identical(nodes[[2L]]$library_version, versions("n4m"))) {
    stop("The installed R libraries differ from the saved recipe versions.", call. = FALSE)
  }
  learner <- switch(model$call,
    nirs4all_pls = {
      supported <- c("algo", "n_components", "center_x", "center_y", "scale_x", "scale_y")
      if (!setequal(names(model$params), supported) || !identical(model$params$algo, "pls_simpls")) {
        stop("Expected explicit n4m SIMPLS parameters.", call. = FALSE)
      }
      do.call(nirs4all::nirs4all_pls, model$params)
    },
    "pls::plsr" = reference_controller(model$params)
  )
  runtime <- list(sdk = "nirs4all", sdk_version = versions("nirs4all"),
                  language_version = as.character(getRversion()),
                  platform = R.version$platform, library = library,
                  library_version = versions(library), n4m = n4m::n4m_version())
  pipeline <- nirs4all::nirs4all_pipeline(
    steps = list(do.call(nirs4all::nirs4all_snv, nodes[[2L]]$params)), learner = learner
  )
  state <- nirs4all::nirs4all_fit(pipeline, fit$x, fit$y, preprocessing = recipe$preprocessing)
  predictions <- as.numeric(nirs4all::nirs4all_predict(state, evaluate$x))
  if (length(predictions) != length(evaluate$ids) || !all(is.finite(predictions))) {
    stop("Expected one finite prediction per held-out sample.", call. = FALSE)
  }
  list(id = alternative$id, role = alternative$role, mode = "in-n4a", recipe = recipe,
       runtime = runtime, outputs = list(list(name = "prediction",
         sample_ids = as.list(evaluate$ids), values = as.list(predictions))),
       metrics = list(rmse = sqrt(mean((predictions - evaluate$y)^2))))
}

result <- list(method_id = args[[3L]], cases = list(list(
  id = args[[4L]], inputs = inputs, runs = lapply(plan, measure)
)))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"), "\n")
