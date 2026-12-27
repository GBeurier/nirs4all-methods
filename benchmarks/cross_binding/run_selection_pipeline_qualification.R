# Execute matched R SDK feature-selection pipelines from one materialized case.
#
# Usage: Rscript run_selection_pipeline_qualification.R PLAN DATASET METHOD SCENARIO
#
# Each alternative fits `input -> model` on the calibration partition and
# reports the fitted column selection, the held-out projection and the
# held-out predictions. The Methods alternative executes a portable n4m role
# recipe through nirs4all_run(). Each reference alternative runs an independent
# R selection policy followed by pls::plsr inside one R SDK controller.
# Core sends the controllers' functions and their environment to other R processes, but not the global environment.
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
if (identical(environment(), globalenv())) {
  sys.source(script, new.env())
  quit(save = "no")
}
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Usage: Rscript run_selection_pipeline_qualification.R PLAN DATASET METHOD SCENARIO",
       call. = FALSE)
}
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
if (!nzchar(sdk_source) || !nzchar(native_path)) {
  stop("Set the pinned R SDK source and Methods library.", call. = FALSE)
}
pkgload::load_all(sdk_source, export_all = FALSE, quiet = TRUE)
source(file.path(dirname(script), "qualification_drivers", "sdk_fit.R"), local = TRUE)
invisible(loadNamespace("n4m"))
entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
mapped <- unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
if (!identical(mapped, normalizePath(native_path, mustWork = TRUE))) {
  stop("The R binding did not load exactly the requested Methods library.", call. = FALSE)
}
versions <- function(package) as.character(utils::packageVersion(package))
provenance <- list(
  sdk = "nirs4all", sdk_version = versions("nirs4all"),
  language_version = as.character(getRversion()), platform = R.version$platform,
  n4m = n4m::n4m_version(), pls = versions("pls"), mdatools = versions("mdatools"),
  native_sha256 = digest::digest(file = mapped, algo = "sha256"),
  sdk_revision = Sys.getenv("N4M_QUALIFICATION_R_SDK_REVISION"),
  sdk_source_sha256 = Sys.getenv("N4M_QUALIFICATION_R_SDK_HASH")
)

plan <- jsonlite::read_json(args[[1L]])
inputs <- jsonlite::read_json(args[[2L]])
run_ids <- vapply(plan, `[[`, character(1), "id")
if (!length(run_ids) || anyDuplicated(run_ids)) {
  stop("The plan must contain distinct alternatives.", call. = FALSE)
}

dataset_partition <- function(partition) {
  ids <- vapply(partition$sample_ids, identity, character(1))
  features <- vapply(partition$feature_names, identity, character(1))
  rows <- partition$x
  if (!length(ids) || anyDuplicated(ids) || length(rows) != length(ids) ||
      any(lengths(rows) != length(features)) || anyDuplicated(features)) {
    stop("The partition must contain one dense row per unique sample ID.", call. = FALSE)
  }
  values <- unlist(rows, use.names = FALSE)
  targets <- unlist(partition$y, use.names = FALSE)
  if (!is.numeric(values) || !all(is.finite(values)) || !is.numeric(targets) ||
      !all(is.finite(targets)) || length(targets) != length(ids)) {
    stop("Expected finite numeric data and one target per sample.", call. = FALSE)
  }
  list(ids = ids, x = matrix(values, nrow = length(ids), byrow = TRUE,
                             dimnames = list(ids, features)), y = targets)
}

fit <- dataset_partition(inputs$fit)
evaluate <- dataset_partition(inputs$evaluate)
if (length(intersect(fit$ids, evaluate$ids)) ||
    !identical(colnames(fit$x), colnames(evaluate$x))) {
  stop("Fit and evaluation samples must be disjoint and share a feature layout.",
       call. = FALSE)
}
features <- colnames(fit$x)

check_library <- function(step, library) {
  if (!identical(step$library, library) ||
      !identical(step$library_version, versions(library))) {
    stop("The installed R library differs from the saved recipe version.", call. = FALSE)
  }
}

# Portable Methods role recipe: n4m:<selector> followed by n4m PLS.
methods_route <- function(model) {
  check_library(model, "n4m")
  steps <- model$steps
  classes <- vapply(steps, `[[`, character(1), "class")
  if (length(steps) != 2L ||
      !(startsWith(classes[[1L]], "n4m:selection.") || startsWith(classes[[1L]], "n4m:filters.")) ||
      !identical(classes[[2L]], "n4m:models.pls.pls_regression")) {
    stop("Expected one n4m selector followed by n4m PLS.", call. = FALSE)
  }
  fitted <- fit_recipe(steps, fit$x, fit$y, fit$ids)
  file <- tempfile(fileext = ".n4a")
  on.exit(unlink(file))
  nirs4all::nirs4all_export(fitted, file)
  states <- fitted_steps(file)
  if (!identical(vapply(states, `[[`, "", "role"), c("selector", "regressor"))) {
    stop("The native recipe did not resolve to a selector and a regressor.", call. = FALSE)
  }
  selector <- n4m::n4m_estimator_import(states[[1L]]$n4me)
  # The fitted state keeps the native rank or pick order; transform is ascending.
  order <- as.integer(n4m::n4m_selected_indices(selector))
  list(
    order = order, selected = sort(order),
    projected = nirs4all::nirs4all_transform(fitted, evaluate$x)[[1L]]$values,
    predictions = nirs4all::nirs4all_predict(fitted, evaluate$x)$y_pred,
    state_sha256 = digest::digest(states[[1L]]$n4me, algo = "sha256", serialize = FALSE)
  )
}

# Execute the same role recipe in the native executable from an R SDK controller.
# The executable owns the fit and receives evaluation features without targets.
cpp_route <- function(model) {
  check_library(model, "n4m")
  runner <- Sys.getenv("N4M_QUALIFICATION_CPP_ROLE_RUNNER")
  if (!nzchar(runner) || file.access(runner, 1L) != 0L) {
    stop("Set N4M_QUALIFICATION_CPP_ROLE_RUNNER to the compiled C++ runner.", call. = FALSE)
  }
  matrix_input <- function(x) {
    list(rows = nrow(x), cols = ncol(x), data = as.list(as.vector(t(x))))
  }
  matrix_output <- function(x) {
    matrix(unlist(x$data), nrow = x$rows, ncol = x$cols, byrow = TRUE)
  }
  steps <- model$steps
  run_native <- function(state, x) {
    if (!identical(dim(x), dim(evaluate$x)) ||
        !identical(as.vector(x), as.vector(evaluate$x))) {
      stop("The R SDK changed the held-out input to the native pipeline.", call. = FALSE)
    }
    request <- list(
      id = "selection-pipeline", op = "selection_pipeline",
      method_id = sub("^n4m:", "", steps[[1L]]$class), params = steps[[1L]]$params,
      learner = list(method_id = sub("^n4m:", "", steps[[2L]]$class), params = steps[[2L]]$params),
      features = as.list(features), inputs = state, eval = list(X = matrix_input(x)))
    response <- system2(runner, stdout = TRUE, input = jsonlite::toJSON(
      request, auto_unbox = TRUE, digits = I(17L)))
    if (!is.null(attr(response, "status")) || length(response) != 2L) {
      stop("The native selection runner did not return a result.", call. = FALSE)
    }
    identity <- jsonlite::fromJSON(response[[1L]])$identity
    result <- jsonlite::fromJSON(response[[2L]])
    if (!identical(normalizePath(identity$library_path, mustWork = TRUE), mapped) ||
        !identical(result$id, request$id) || !identical(result$status, "ok")) {
      detail <- if (is.null(result$message)) "unexpected library or response" else result$message
      stop("Native selection runner: ", detail, call. = FALSE)
    }
    list(outputs = result$outputs, identity = identity)
  }
  # Capture the other observe-only roles from this same execution. The controller runs in another process.
  file <- tempfile(fileext = ".rds")
  on.exit(unlink(file))
  controller <- library_controller(
    fit = function(x, y) {
      if (!identical(dim(x), dim(fit$x)) || !identical(as.vector(x), as.vector(fit$x)) ||
          !identical(as.numeric(y), as.numeric(fit$y))) {
        stop("The R SDK changed the calibration input to the native pipeline.", call. = FALSE)
      }
      list(X = matrix_input(x), Y = matrix_input(matrix(y, ncol = 1L)))
    },
    predict = function(state, x) {
      observed <- run_native(state, x)
      saveRDS(observed, file)
      as.numeric(matrix_output(observed$outputs$predict))
    },
    ids = fit$ids
  )
  fitted <- fit_recipe(list(list(model = controller)), fit$x, fit$y, fit$ids)
  predictions <- nirs4all::nirs4all_predict(fitted, evaluate$x)$y_pred
  observed <- readRDS(file)
  order <- as.integer(observed$outputs$selected_indices) + 1L
  list(order = order, selected = sort(order), projected = matrix_output(observed$outputs$transform),
       predictions = predictions, state_sha256 = NULL,
       runtime = list(evidence_basis = "native-cpp-pipeline-method", implementation_language = "C++",
                      build_profile = "dev-release", library_revision = observed$identity$git_revision,
                      library_version = observed$identity$version,
                      native_probe_sha256 = digest::digest(file = runner, algo = "sha256")))
}

# Independent R selection policy and pls::plsr wrapped as
# one SDK controller.
reference_route <- function(model) {
  steps <- model$steps
  if (length(steps) != 2L || !identical(steps[[2L]]$call, "pls::plsr")) {
    stop("Expected an R selection policy followed by pls::plsr.", call. = FALSE)
  }
  selection <- steps[[1L]]
  learner <- steps[[2L]]
  if (!is.character(selection$library) || !(selection$library %in% c("pls", "mdatools", "plsVarSel"))) {
    stop("The selection policy must use a pinned pls, mdatools or plsVarSel release.", call. = FALSE)
  }
  check_library(selection, selection$library)
  check_library(learner, "pls")
  source <- selection$r_source
  if (!is.character(source) || length(source) != 1L ||
      !identical(digest::digest(source, algo = "sha256", serialize = FALSE),
                 selection$r_source_sha256)) {
    stop("The saved R selection source does not match its digest.", call. = FALSE)
  }
  params <- learner$params
  if (!setequal(names(params), c("ncomp", "center", "scale", "validation", "method")) ||
      !identical(params$method, "simpls") || !identical(params$validation, "none")) {
    stop("Expected explicit SIMPLS reference parameters without validation.", call. = FALSE)
  }
  record <- tempfile(fileext = ".rds")
  on.exit(unlink(record))
  controller <- library_controller(
    fit = function(x, y) {
      scope <- new.env(parent = globalenv())
      scope$X <- unname(x)
      scope$Y <- matrix(y, ncol = 1L)
      eval(parse(text = source), envir = scope)
      order <- as.integer(scope$selected)
      if (!length(order) || anyNA(order) || anyDuplicated(order) ||
          any(order < 1L | order > ncol(x))) {
        stop("The reference policy returned invalid selected columns.", call. = FALSE)
      }
      selected <- sort(order)
      window <- x[, selected, drop = FALSE]
      list(order = order, selected = selected, model = do.call(pls::plsr, c(
        list(formula = y ~ x, data = list(x = window, y = y)), params)))
    },
    predict = function(state, x) {
      window <- x[, state$selected, drop = FALSE]
      as.numeric(stats::predict(state$model, newdata = list(x = window),
                                ncomp = params$ncomp))
    },
    ids = fit$ids, record = record
  )
  fitted <- fit_recipe(list(list(model = controller)), fit$x, fit$y, fit$ids)
  state <- readRDS(record)$state
  list(order = state$order, selected = state$selected,
       projected = evaluate$x[, state$selected, drop = FALSE],
       predictions = nirs4all::nirs4all_predict(fitted, evaluate$x)$y_pred, state_sha256 = NULL)
}

rows <- function(matrix) lapply(seq_len(nrow(matrix)), function(i) as.list(unname(matrix[i, ])))

measure <- function(alternative) {
  recipe <- alternative$recipe
  nodes <- recipe$pipeline
  if (!setequal(names(recipe), c("language", "pipeline")) || !identical(recipe$language, "R") ||
      length(nodes) != 2L || !identical(nodes[[1L]]$kind, "input") ||
      !identical(nodes[[2L]]$kind, "model") ||
      !identical(nodes[[2L]]$inputs, list(nodes[[1L]]$id))) {
    stop("Expected an R input node followed by one selection model node.", call. = FALSE)
  }
  model <- nodes[[2L]]
  entrypoint <- model$entrypoint
  outcome <- switch(entrypoint,
    nirs4all_run = methods_route(model),
    nirs4all_controller = reference_route(model),
    nirs4all_cpp_selection_pipeline = cpp_route(model),
    stop("Unsupported R SDK entrypoint.", call. = FALSE))
  selected <- outcome$selected
  projected <- outcome$projected
  predictions <- as.numeric(outcome$predictions)
  if (!is.matrix(projected) || nrow(projected) != length(evaluate$ids) ||
      ncol(projected) != length(selected) || !all(is.finite(projected)) ||
      length(predictions) != length(evaluate$ids) || !all(is.finite(predictions))) {
    stop("Expected a finite held-out projection and one prediction per sample.", call. = FALSE)
  }
  mask <- integer(length(features))
  mask[selected] <- 1L
  selection <- list(
    name = "selected-spectra", sample_ids = as.list(evaluate$ids), values = rows(projected),
    selected_columns = as.list(selected - 1L), selected_feature_names = as.list(features[selected]),
    selection_mask = as.list(mask), selection_order = as.list(outcome$order - 1L))
  if (!is.null(outcome$state_sha256)) selection$selector_state_sha256 <- outcome$state_sha256
  list(id = alternative$id, role = alternative$role, mode = "in-n4a", recipe = recipe,
       runtime = c(provenance, list(entrypoint = entrypoint), outcome$runtime),
       outputs = list(selection, list(name = "prediction", sample_ids = as.list(evaluate$ids),
                                      values = as.list(predictions))),
       metrics = list(rmse = sqrt(mean((predictions - evaluate$y)^2))))
}

result <- list(method_id = args[[3L]], scenario = args[[4L]], runs = lapply(plan, measure))
# 17 significant digits read every double back exactly.
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = I(17L), null = "null"), "\n")
