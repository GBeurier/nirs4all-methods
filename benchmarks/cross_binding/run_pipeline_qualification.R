# Execute planned R SDK prediction alternatives from one materialized case.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L && !(length(args) == 5L && identical(args[[5L]], "--with-direct"))) {
  stop("Usage: Rscript run_pipeline_qualification.R PLAN DATASET METHOD SCENARIO [--with-direct]",
       call. = FALSE)
}
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
if (nzchar(sdk_source)) {
  pkgload::load_all(sdk_source, export_all = FALSE, quiet = TRUE)
}
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
provenance <- list()
if (nzchar(native_path)) {
  loadNamespace("n4m")
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  mapped <- unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
  if (!identical(mapped, normalizePath(native_path, mustWork = TRUE))) {
    stop("The R binding did not load exactly the requested Methods library.", call. = FALSE)
  }
  provenance <- list(
    native_sha256 = digest::digest(file = mapped, algo = "sha256"),
    sdk_revision = Sys.getenv("N4M_QUALIFICATION_R_SDK_REVISION"),
    sdk_source_sha256 = Sys.getenv("N4M_QUALIFICATION_R_SDK_HASH")
  )
}
profile <- switch(args[[3L]],
  "models.pls.pls_regression" = list(algo = "pls_simpls", call = "pls::plsr", method = "simpls"),
  "models.pls.pcr" = list(algo = "pcr_svd", call = "pls::pcr", method = "svdpc"),
  "models.multiblock.mb_pls_standardized_simpls" = list(
    call = "multiblock::mbpls", native = "n4m_mb_pls_standardized_simpls")
)
if (is.null(profile)) stop("Unsupported R learner profile.", call. = FALSE)
multiblock <- !is.null(profile$native)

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

timing_repeats <- as.integer(Sys.getenv("N4M_QUALIFICATION_R_TIMING_REPEATS", "0"))
if (is.na(timing_repeats) || timing_repeats < 0L) stop("Invalid timing repeat count.")
if (timing_repeats) clock <- microbenchmark::get_nanotime


versions <- function(package) as.character(utils::packageVersion(package))

reference_operations <- function(params) {
  supported <- c("ncomp", "center", "scale", "validation", "method")
  if (!setequal(names(params), supported) || !identical(params$method, profile$method) ||
      !identical(params$validation, "none")) {
    stop("Expected explicit reference parameters and no internal validation.", call. = FALSE)
  }
  fit_reference <- if (profile$method == "simpls") pls::plsr else pls::pcr
  list(
    fit = function(x, y) {
      do.call(fit_reference, c(list(formula = y ~ x, data = list(x = x, y = y)), params))
    },
    predict = function(state, x) {
      as.numeric(stats::predict(state, newdata = list(x = x), ncomp = params$ncomp))
    },
    name = paste0("pls:", profile$method)
  )
}

mbpls_operations <- function(params, native) {
  sizes <- unlist(params$blocks, use.names = FALSE)
  if (length(sizes) < 2L || !is.numeric(sizes) || any(!is.finite(sizes)) ||
      any(sizes <= 0L | sizes != trunc(sizes)) || sum(sizes) != ncol(fit$x)) {
    stop("Expected positive block widths covering the feature layout.", call. = FALSE)
  }
  if (native) {
    if (!setequal(names(params), c("n_components", "blocks"))) {
      stop("Expected explicit standardized MB-PLS component count and blocks.", call. = FALSE)
    }
    return(list(
      fit = function(x, y) n4m::n4m_estimator_fit(
        n4m::n4m_mb_pls_standardized_simpls(n_components = params$n_components),
        x, y, blocks = sizes),
      predict = function(state, x) stats::predict(state, x),
      name = "n4m:standardized-mbpls-simpls"
    ))
  }
  if (!setequal(names(params), c("ncomp", "blocks", "scale", "blockScale", "method")) ||
      !identical(params$method, "simpls") || !identical(params$scale, TRUE) ||
      !identical(params$blockScale, "sqrtnvar")) {
    stop("Expected the standardized multiblock SIMPLS reference profile.", call. = FALSE)
  }
  columns <- split(seq_len(sum(sizes)), rep(seq_along(sizes), sizes))
  list(
    fit = function(x, y) {
      blocks <- lapply(columns, function(i) x[, i, drop = FALSE])
      names(blocks) <- paste0("block", seq_along(blocks))
      model <- multiblock::mbpls(X = blocks, Y = matrix(y, ncol = 1L), ncomp = params$ncomp,
                                 scale = params$scale, blockScale = params$blockScale,
                                 method = params$method)
      list(model = model, calibration = lapply(blocks, scale))
    },
    predict = function(state, x) {
      # Use calibration scales: predict.mbpls recenters the evaluation cohort.
      transformed <- Map(function(calibrated, indices) {
        heldout <- sweep(x[, indices, drop = FALSE], 2L, attr(calibrated, "scaled:center"))
        sweep(heldout, 2L, attr(calibrated, "scaled:scale"), "/") / sqrt(length(indices))
      }, state$calibration, columns)
      model <- state$model
      coefficients <- matrix(model$coefficients[, , params$ncomp], nrow = sum(sizes))
      sweep(sweep(do.call(cbind, transformed), 2L, model$Xmeans) %*% coefficients,
            2L, model$Ymeans, "+")
    },
    name = "multiblock:simpls"
  )
}

measure <- function(alternative) {
  recipe <- alternative$recipe
  nodes <- recipe$pipeline
  expected_kinds <- if (multiblock) c("input", "model") else c("input", "transform", "model")
  if (!setequal(names(recipe), c("language", "pipeline", "preprocessing")) ||
      !identical(recipe$language, "R") || !identical(recipe$preprocessing, "legacy") ||
      !identical(vapply(nodes, `[[`, character(1), "kind"), expected_kinds) ||
      !setequal(names(nodes[[1L]]), c("id", "kind", "inputs")) ||
      length(nodes[[1L]]$inputs)) {
    stop("Expected an R local-controller input and supported learner recipe.", call. = FALSE)
  }
  ids <- vapply(nodes, `[[`, character(1), "id")
  properties <- c("id", "kind", "inputs", "call", "library", "library_version", "params")
  if (any(!nzchar(ids)) || anyDuplicated(ids) ||
      !all(vapply(seq.int(2L, length(nodes)), function(i) {
        setequal(names(nodes[[i]]), properties) && identical(nodes[[i]]$inputs, list(ids[[i - 1L]]))
      }, logical(1)))) {
    stop("Expected a linear recipe with explicit step parameters and distinct node IDs.", call. = FALSE)
  }
  snv <- NULL
  if (!multiblock) {
    transform <- nodes[[2L]]
    if (!identical(transform$call, "nirs4all_snv") || !identical(transform$library, "n4m") ||
        !identical(transform$library_version, versions("n4m")) ||
        !setequal(names(transform$params), c("ddof", "with_mean", "with_std"))) {
      stop("Expected the installed n4m SNV transform with explicit parameters.", call. = FALSE)
    }
    snv <- transform$params
  }
  model <- nodes[[length(nodes)]]
  native_call <- if (multiblock) profile$native else "nirs4all_pls"
  native <- identical(model$call, native_call)
  library <- if (native) "n4m" else if (identical(model$call, profile$call)) {
    if (multiblock) "multiblock" else "pls"
  }
  if (is.null(library) || !identical(library, model$library) ||
      !identical(model$library_version, versions(library))) {
    stop("The installed R libraries differ from the saved recipe versions.", call. = FALSE)
  }
  if (multiblock) {
    operations <- mbpls_operations(model$params, native)
    learner <- nirs4all::nirs4all_controller(operations$fit, operations$predict, operations$name)
  } else if (native) {
    supported <- c("algo", "n_components", "center_x", "center_y", "scale_x", "scale_y")
    if (!setequal(names(model$params), supported) || !identical(model$params$algo, profile$algo)) {
      stop("Expected explicit n4m learner parameters.", call. = FALSE)
    }
    learner <- do.call(nirs4all::nirs4all_pls, model$params)
  } else {
    operations <- reference_operations(model$params)
    learner <- nirs4all::nirs4all_controller(operations$fit, operations$predict, operations$name)
  }
  runtime <- c(list(sdk = "nirs4all", sdk_version = versions("nirs4all"),
                    language_version = as.character(getRversion()),
                    platform = R.version$platform, library = library,
                    library_version = versions(library), n4m = n4m::n4m_version()), provenance)
  observation <- function(predictions, mode, runtime) {
    predictions <- as.numeric(predictions)
    if (length(predictions) != length(evaluate$ids) || !all(is.finite(predictions))) {
      stop("Expected one finite prediction per held-out sample.", call. = FALSE)
    }
    list(id = alternative$id, role = alternative$role, mode = mode, recipe = recipe,
         runtime = runtime, outputs = list(list(name = "prediction",
           sample_ids = as.list(evaluate$ids), values = as.list(predictions))),
         metrics = list(rmse = sqrt(mean((predictions - evaluate$y)^2))))
  }
  steps <- if (is.null(snv)) list() else list(do.call(nirs4all::nirs4all_snv, snv))
  pipeline <- nirs4all::nirs4all_pipeline(steps = steps, learner = learner)
  fit_predict <- function() {
    state <- nirs4all::nirs4all_fit(pipeline, fit$x, fit$y, preprocessing = recipe$preprocessing)
    nirs4all::nirs4all_predict(state, evaluate$x)
  }
  predictions <- fit_predict()
  if (timing_repeats) {
    samples <- vapply(seq_len(timing_repeats), function(index) {
      started <- clock()
      replay <- fit_predict()
      elapsed <- (clock() - started) / 1e6
      if (!identical(replay, predictions)) stop("R timing replay changed the predictions.")
      elapsed
    }, numeric(1))
    runtime$timing_samples_ms <- as.list(samples)
    runtime$timing_clock <- paste("microbenchmark", versions("microbenchmark"), "get_nanotime")
    runtime$r_binding_sha256 <- digest::digest(file = getLoadedDLLs()[["n4m"]][["path"]], algo = "sha256")
  }
  runs <- list(observation(predictions, "in-n4a", runtime))
  if (length(args) == 5L) {
    x_fit <- if (is.null(snv)) fit$x else do.call(n4m::snv_transform, c(list(X = fit$x), snv))
    x_evaluate <- if (is.null(snv)) evaluate$x else do.call(
      n4m::snv_transform, c(list(X = evaluate$x), snv))
    if (native && !multiblock) {
      direct_state <- do.call(n4m::n4m_fit, c(list(X = x_fit, Y = fit$y), model$params))
      direct <- n4m::n4m_predict(direct_state, x_evaluate)
    } else {
      direct_state <- operations$fit(x_fit, fit$y)
      direct <- operations$predict(direct_state, x_evaluate)
    }
    runtime$sdk <- "direct R packages"
    runtime$sdk_version <- NULL
    runs[[2L]] <- observation(direct, "out-n4a", runtime)
  }
  runs
}

result <- list(method_id = args[[3L]], cases = list(list(
  id = args[[4L]], inputs = inputs, runs = unlist(lapply(plan, measure), recursive = FALSE)
)))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"), "\n")
