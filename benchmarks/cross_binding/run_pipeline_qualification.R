# Execute planned R SDK prediction alternatives from one materialized case.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L && !(length(args) == 5L && args[[5L]] %in% c("--with-direct", "--direct-only"))) {
  stop("Usage: Rscript run_pipeline_qualification.R PLAN DATASET METHOD SCENARIO [--with-direct|--direct-only]",
       call. = FALSE)
}
direct_only <- length(args) == 5L && args[[5L]] == "--direct-only"
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
if (nzchar(sdk_source) && !direct_only) {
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
  "models.pls.pls_fit_simple" = list(algo = "pls_simpls", call = "pls::plsr", method = "simpls"),
  "models.pls.pcr" = list(algo = "pcr_svd", call = "pls::pcr", method = "svdpc"),
  "models.local.lw_pls" = list(call = "lwpls::lwpls_fit", library = "lwpls", fit_target_storage = "binary32"),
  "models.sparse.group_sparse_pls" = list(call = "sgPLS::gPLS", library = "sgPLS", fit_target_storage = "binary32"),
  "models.specialized.recursive" = list(call = "pls::plsr", method = "simpls", window = TRUE),
  "models.multiblock.mb_pls" = list(
    call = "multiblock::mbpls", native = "n4m_mb_pls", scale = FALSE,
    block_scale = "sqrtnvar", method = "kernelpls"),
  "models.multiblock.mb_pls_standardized_simpls" = list(
    call = "multiblock::mbpls", native = "n4m_mb_pls_standardized_simpls", scale = TRUE,
    block_scale = "sqrtnvar", method = "simpls"),
  "models.multiblock.rosa" = list(call = "multiblock::rosa", multiblock = TRUE, fit_target_storage = "binary32")
)
if (is.null(profile)) stop("Unsupported R learner profile.", call. = FALSE)
multiblock <- isTRUE(profile$multiblock) || !is.null(profile$native)
check_inputs <- multiblock || !is.null(profile$fit_target_storage)

plan <- jsonlite::read_json(args[[1L]])
inputs <- jsonlite::read_json(args[[2L]])
run_ids <- vapply(plan, `[[`, character(1), "id")
if (!length(run_ids) || anyDuplicated(run_ids)) {
  stop("The plan must contain distinct alternatives.", call. = FALSE)
}

dataset_partition <- function(partition, target_storage = NULL) {
  ids <- vapply(partition$sample_ids, identity, character(1))
  rows <- partition$x
  if (!length(ids) || anyDuplicated(ids) || length(rows) != length(ids) ||
      !length(rows[[1L]]) || any(lengths(rows) != length(rows[[1L]]))) {
    stop("The partition must contain one dense row per unique sample ID.", call. = FALSE)
  }
  values <- unlist(rows, use.names = FALSE)
  # A response matrix arrives as one nested row of targets per sample.
  rows_y <- length(partition$y) && all(vapply(partition$y, is.list, logical(1)))
  responses <- if (rows_y) lengths(partition$y) else 1L
  targets <- unlist(partition$y, use.names = FALSE)
  width <- responses[[1L]]
  if (!is.numeric(values) || !all(is.finite(values)) || !is.numeric(targets) ||
      !all(is.finite(targets)) || width < 1L || any(responses != width) ||
      length(targets) != length(ids) * width) {
    stop("Expected finite numeric data and one target row per sample.", call. = FALSE)
  }
  if (identical(target_storage, "binary32")) {
    stored <- writeBin(as.double(targets), raw(), size = 4L, endian = "little")
    targets <- readBin(stored, "double", n = length(targets), size = 4L, endian = "little")
    if (!all(is.finite(targets))) stop("A calibration target is outside the binary32 range.", call. = FALSE)
  }
  if (rows_y) {
    targets <- matrix(targets, nrow = length(ids), byrow = TRUE, dimnames = list(ids, NULL))
  }
  features <- unlist(partition$feature_names, use.names = FALSE)
  if (!is.null(features) && length(features) != length(rows[[1L]])) {
    stop("Feature names must match the dense row width.", call. = FALSE)
  }
  list(ids = ids, x = matrix(values, nrow = length(ids), byrow = TRUE,
                            dimnames = list(ids, features)), y = targets)
}

fit <- dataset_partition(inputs$fit, profile$fit_target_storage)
evaluate <- dataset_partition(inputs$evaluate)
if (length(intersect(fit$ids, evaluate$ids)) || ncol(fit$x) != ncol(evaluate$x) ||
    !identical(colnames(fit$x), colnames(evaluate$x))) {
  stop("Fit and evaluation samples must be disjoint and share a feature layout.",
       call. = FALSE)
}

timing_repeats <- as.integer(Sys.getenv("N4M_QUALIFICATION_R_TIMING_REPEATS", "0"))
if (is.na(timing_repeats) || timing_repeats < 0L) stop("Invalid timing repeat count.")
if (timing_repeats) clock <- microbenchmark::get_nanotime

record_timing <- function(runtime, fit_predict, predictions) {
  if (!timing_repeats) return(runtime)
  samples <- vapply(seq_len(timing_repeats), function(index) {
    started <- clock()
    replay <- fit_predict()
    elapsed <- (clock() - started) / 1e6
    if (!identical(replay, predictions)) stop("R timing replay changed the predictions.")
    elapsed
  }, numeric(1))
  runtime$timing_samples_ms <- as.list(samples)
  runtime$timing_clock <- paste("microbenchmark", versions("microbenchmark"), "get_nanotime")
  binding <- getLoadedDLLs()[["n4m"]]
  if (!is.null(binding)) {
    runtime$r_binding_sha256 <- digest::digest(file = binding[["path"]], algo = "sha256")
  }
  runtime
}

versions <- function(package) as.character(utils::packageVersion(package))
raw_sha256 <- function(values) {
  digest::digest(writeBin(as.double(values), raw(), size = 8L, endian = "little"),
                 algo = "sha256", serialize = FALSE)
}
# Row-major float64 digests of the matrices handed to the SDK pipeline.
input_digests <- list(x_train = raw_sha256(t(fit$x)),
                      y_train = raw_sha256(if (is.matrix(fit$y)) t(fit$y) else fit$y),
                      x_eval = raw_sha256(t(evaluate$x)))

reference_operations <- function(params) {
  supported <- c("ncomp", "center", "scale", "validation", "method")
  window <- params$window_size
  if (isTRUE(profile$window)) {
    if (!is.integer(window) || length(window) != 1L ||
        window <= params$ncomp || window > nrow(fit$x) ||
        !identical(params$center, TRUE) || !identical(params$scale, TRUE)) {
      stop("Expected a complete final calibration window with scaled, centered PLS.", call. = FALSE)
    }
    params$window_size <- NULL
  }
  if (!setequal(names(params), supported) || !identical(params$method, profile$method) ||
      !identical(params$validation, "none")) {
    stop("Expected explicit reference parameters and no internal validation.", call. = FALSE)
  }
  fit_reference <- if (profile$method == "simpls") pls::plsr else pls::pcr
  list(
    fit = function(x, y) {
      if (isTRUE(profile$window)) {
        rows <- seq.int(nrow(x) - window + 1L, nrow(x))
        x <- x[rows, , drop = FALSE]
        y <- if (is.matrix(y)) y[rows, , drop = FALSE] else y[rows]
      }
      do.call(fit_reference, c(list(formula = y ~ x, data = list(x = x, y = y)), params))
    },
    predict = function(state, x) {
      predicted <- stats::predict(state, newdata = list(x = x), ncomp = params$ncomp)
      if (is.matrix(state$Y) && ncol(state$Y) > 1L) {
        matrix(predicted, nrow = nrow(x))
      } else {
        as.numeric(predicted)
      }
    },
    name = paste0("pls:", profile$method)
  )
}

# Stock mixOmics::pls (regression mode) as a second third-party learner of the PLS regression profile.
mixomics_call <- "mixOmics::pls"
mixomics_operations <- function(params) {
  if (!setequal(names(params), c("ncomp", "scale", "mode")) || !identical(params$mode, "regression") ||
      !is.numeric(params$ncomp) || !is.logical(params$scale)) {
    stop("Expected explicit mixOmics::pls regression parameters.", call. = FALSE)
  }
  # mixOmics matches evaluation variables to calibration variables by name: use the column position.
  named <- function(x) {
    colnames(x) <- paste0("V", seq_len(ncol(x)))
    x
  }
  list(
    fit = function(x, y) mixOmics::pls(named(x), matrix(y, ncol = 1L), ncomp = params$ncomp,
                                       scale = params$scale, mode = params$mode),
    predict = function(state, x) as.numeric(predict(state, newdata = named(x))$predict[, 1L, params$ncomp]),
    name = "mixOmics:pls"
  )
}

cpp_mbpls_operations <- function(params, sizes) {
  runner <- Sys.getenv("N4M_QUALIFICATION_CPP_ROLE_RUNNER")
  if (!nzchar(runner) || file.access(runner, 1L) != 0L || !nzchar(native_path)) {
    stop("Set the C++ role runner and pinned Methods library.", call. = FALSE)
  }
  matrix_input <- function(x) {
    list(rows = nrow(x), cols = ncol(x), data = as.list(as.vector(t(x))))
  }
  identity <- NULL
  list(
    fit = function(x, y) {
      list(X = matrix_input(x), Y = matrix_input(as.matrix(y)), blocks = as.list(sizes))
    },
    predict = function(state, x) {
      request <- list(id = "native-mbpls", op = "fit", method_id = args[[3L]],
                      params = params["n_components"], inputs = state,
                      eval = list(X = matrix_input(x)), roles = list("predict"))
      lines <- system2(runner, stdout = TRUE, input = jsonlite::toJSON(
        request, auto_unbox = TRUE, digits = I(17L)), timeout = 60L)
      if (!is.null(attr(lines, "status")) || length(lines) != 2L) {
        stop("The C++ prediction runner did not return a result.", call. = FALSE)
      }
      identity <<- jsonlite::fromJSON(lines[[1L]])$identity
      result <- jsonlite::fromJSON(lines[[2L]])
      if (!identical(normalizePath(identity$library_path, mustWork = TRUE), mapped)) {
        stop("The C++ prediction runner used a different Methods library.", call. = FALSE)
      }
      if (!identical(result$id, request$id) || !identical(result$status, "ok")) {
        stop("C++ prediction runner failed: ", result$message, call. = FALSE)
      }
      prediction <- result$outputs$predict
      if (prediction$rows != nrow(x) || prediction$cols != 1L) {
        stop("The C++ runner returned an invalid prediction shape.", call. = FALSE)
      }
      as.numeric(prediction$data)
    },
    name = paste0("n4m:cpp-", args[[3L]]),
    provenance = function() list(
      library_revision = identity$git_revision,
      build_capabilities = identity$build_info,
      native_probe_sha256 = digest::digest(file = runner, algo = "sha256")
    )
  )
}

# Stock MBAnalysis::MBPLS (covariance superposition) as a measured MB-PLS variant. The library is one scaling
# profile per method: unscaled for the Westerhuis profile, column and block standardized (response
# unscaled) for the standardized SIMPLS profile.
mbanalysis_call <- "MBAnalysis::MBPLS"
mbanalysis_operations <- function(params, sizes) {
  if (!setequal(names(params), c("ncomp", "blocks", "scale", "scale_block", "scale_y")) ||
      !identical(params$scale, profile$scale) || !identical(params$scale_block, profile$scale) ||
      !identical(params$scale_y, FALSE)) {
    stop("Expected the declared MBAnalysis MB-PLS reference profile.", call. = FALSE)
  }
  # MBAnalysis matches the held-out variables to the calibration variables by name.
  named <- function(x) {
    dimnames(x) <- list(paste0("r", seq_len(nrow(x))), paste0("x", seq_len(ncol(x))))
    as.data.frame(x)
  }
  list(
    fit = function(x, y) {
      MBAnalysis::MBPLS(X = named(x), Y = named(matrix(y, ncol = 1L))[, 1L, drop = FALSE], block = sizes,
                        name.block = paste0("block", seq_along(sizes)), ncomp = params$ncomp,
                        scale = params$scale, scale.block = params$scale_block, scale.Y = params$scale_y)
    },
    predict = function(state, x) as.numeric(predict(state, newdata = named(x), ncomp = params$ncomp)),
    name = "MBAnalysis:MBPLS"
  )
}

# Stock ade4::mbpls (uniform block inertia, covariance weights) as a measured MB-PLS variant. Its fitted
# coefficients act on the calibration-transformed blocks, so the held-out rows are transformed with the
# calibration moments and the per-block inertia that ade4 applies.
ade4_call <- "ade4::mbpls"
ade4_operations <- function(params, sizes) {
  if (!setequal(names(params), c("ncomp", "blocks", "scale", "option")) ||
      !identical(params$option, "uniform") || !identical(params$scale, profile$scale)) {
    stop("Expected the declared ade4 MB-PLS reference profile.", call. = FALSE)
  }
  columns <- split(seq_len(sum(sizes)), rep(seq_along(sizes), sizes))
  list(
    fit = function(x, y) {
      y <- matrix(y, ncol = 1L, dimnames = list(paste0("r", seq_len(nrow(x))), "y"))
      rownames(x) <- rownames(y)
      # ade4 resolves the analysis function of a dudi object by its attached name.
      suppressPackageStartupMessages(library(ade4))
      response <- dudi.pca(as.data.frame(y), center = TRUE, scale = FALSE, scannf = FALSE, nf = 1L)
      tables <- ade4::ktab.list.df(lapply(columns, function(i) as.data.frame(x[, i, drop = FALSE])))
      model <- ade4::mbpls(response, tables, scale = params$scale, option = params$option,
                           scannf = FALSE, nf = params$ncomp)
      if (model$nf < params$ncomp) stop("ade4::mbpls returned fewer components than requested.", call. = FALSE)
      list(model = model, response = response, y_mean = colMeans(y),
           calibration = lapply(columns, function(i) x[, i, drop = FALSE]))
    },
    predict = function(state, x) {
      rows <- nrow(state$calibration[[1L]])
      transformed <- Map(function(training, indices) {
        centers <- colMeans(training)
        centered <- sweep(training, 2L, centers)
        scales <- if (params$scale) sqrt(colMeans(centered^2)) else rep(1, ncol(training))
        inertia <- length(columns) / rows * sum(sweep(centered, 2L, scales, "/")^2)
        sweep(sweep(x[, indices, drop = FALSE], 2L, centers), 2L, scales, "/") / sqrt(inertia)
      }, state$calibration, columns)
      coefficients <- as.matrix(state$model$XYcoef[[1L]][, params$ncomp])
      sweep((do.call(cbind, transformed) %*% coefficients) * sqrt(sum(state$response$eig)),
            2L, state$y_mean, "+")
    },
    name = "ade4:mbpls"
  )
}

lwpls_operations <- function(params) {
  if (!setequal(names(params), c("num_comp", "localization", "neighbors", "similarity", "sparsity", "scale", "robust")) ||
      !is.null(params$neighbors) || !identical(params$similarity, "euclidean") ||
      !isTRUE(params$sparsity == 0) || !identical(params$scale, FALSE) || !identical(params$robust, FALSE)) {
    stop("Expected an unscaled, non-robust Euclidean LW-PLS recipe on all calibration rows.", call. = FALSE)
  }
  features <- paste0("feature", seq_len(ncol(fit$x)))
  list(
    fit = function(x, y) {
      colnames(x) <- features
      do.call(lwpls::lwpls_fit, c(list(x = x, y = matrix(y, ncol = 1L, dimnames = list(NULL, "response"))), params))
    },
    predict = function(state, x) {
      colnames(x) <- features
      as.numeric(as.matrix(stats::predict(state, x)))
    },
    name = "lwpls:lwpls_fit"
  )
}

sgpls_operations <- function(params) {
  if (!setequal(names(params), c("ncomp", "ind.block.x", "keepX", "mode", "scale")) ||
      !identical(params$mode, "regression") || !identical(params$scale, TRUE)) {
    stop("Expected the scaled gPLS regression profile and its declared feature groups.", call. = FALSE)
  }
  params$ind.block.x <- unlist(params$ind.block.x, use.names = FALSE)
  params$keepX <- unlist(params$keepX, use.names = FALSE)
  features <- paste0("feature", seq_len(ncol(fit$x)))
  list(
    fit = function(x, y) {
      colnames(x) <- features
      do.call(sgPLS::gPLS, c(list(X = x, Y = matrix(y, ncol = 1L)), params))
    },
    predict = function(state, x) {
      colnames(x) <- features
      as.numeric(stats::predict(state, x)$predict[, 1L, params$ncomp])
    },
    name = "sgPLS:gPLS"
  )
}

rosa_operations <- function(params) {
  sizes <- unlist(params$blocks, use.names = FALSE)
  if (!setequal(names(params), c("ncomp", "blocks", "canonical")) || !identical(params$canonical, TRUE) ||
      !length(sizes) || !is.numeric(sizes) || any(!is.finite(sizes)) ||
      any(sizes <= 0L | sizes != trunc(sizes)) || sum(sizes) != ncol(fit$x)) {
    stop("Expected a canonical multiblock ROSA recipe with explicit block widths.", call. = FALSE)
  }
  columns <- split(seq_len(sum(sizes)), rep(seq_along(sizes), sizes))
  names(columns) <- paste0("block", seq_along(sizes))
  formula <- stats::reformulate(names(columns), response = "response")
  list(
    fit = function(x, y) {
      data <- data.frame(row.names = seq_len(nrow(x)))
      data$response <- I(matrix(y, ncol = 1L))
      for (block in names(columns)) data[[block]] <- I(x[, columns[[block]], drop = FALSE])
      multiblock::rosa(formula, ncomp = params$ncomp, data = data, validation = "none", canonical = TRUE)
    },
    predict = function(state, x) as.numeric(stats::predict(state, newdata = x, ncomp = params$ncomp)),
    name = "multiblock:rosa"
  )
}

mbpls_operations <- function(params, native, cpp = FALSE, call = NULL) {
  sizes <- unlist(params$blocks, use.names = FALSE)
  if (!length(sizes) || !is.numeric(sizes) || any(!is.finite(sizes)) ||
      any(sizes <= 0L | sizes != trunc(sizes)) || sum(sizes) != ncol(fit$x)) {
    stop("Expected positive block widths covering the feature layout.", call. = FALSE)
  }
  if (!native && identical(call, mbanalysis_call)) return(mbanalysis_operations(params, sizes))
  if (!native && identical(call, ade4_call)) return(ade4_operations(params, sizes))
  if (native) {
    if (!setequal(names(params), c("n_components", "blocks"))) {
      stop("Expected explicit MB-PLS component count and blocks.", call. = FALSE)
    }
    if (cpp) return(cpp_mbpls_operations(params, sizes))
    return(list(
      fit = function(x, y) n4m::n4m_estimator_fit(
        getExportedValue("n4m", profile$native)(n_components = params$n_components),
        x, y, blocks = sizes),
      predict = function(state, x) stats::predict(state, x),
      name = paste0("n4m:", args[[3L]])
    ))
  }
  if (!setequal(names(params), c("ncomp", "blocks", "scale", "blockScale", "method")) ||
      !identical(params$method, profile$method) || !identical(params$scale, profile$scale) ||
      !identical(params$blockScale, profile$block_scale)) {
    stop("Expected the declared multiblock MB-PLS reference profile.", call. = FALSE)
  }
  columns <- split(seq_len(sum(sizes)), rep(seq_along(sizes), sizes))
  list(
    fit = function(x, y) {
      blocks <- lapply(columns, function(i) x[, i, drop = FALSE])
      names(blocks) <- paste0("block", seq_along(blocks))
      model <- multiblock::mbpls(X = blocks, Y = matrix(y, ncol = 1L), ncomp = params$ncomp,
                                 scale = params$scale, blockScale = params$blockScale,
                                 method = params$method)
      list(model = model, calibration = lapply(blocks, scale, scale = params$scale))
    },
    predict = function(state, x) {
      # Use calibration scales: predict.mbpls recenters the evaluation cohort.
      transformed <- Map(function(calibrated, indices) {
        heldout <- sweep(x[, indices, drop = FALSE], 2L, attr(calibrated, "scaled:center"))
        if (params$scale) {
          heldout <- sweep(heldout, 2L, attr(calibrated, "scaled:scale"), "/")
        }
        heldout / sqrt(length(indices))
      }, state$calibration, columns)
      model <- state$model
      coefficients <- matrix(model$coefficients[, , params$ncomp], nrow = sum(sizes))
      sweep(sweep(do.call(cbind, transformed), 2L, model$Xmeans) %*% coefficients,
            2L, model$Ymeans, "+")
    },
    name = paste0("multiblock:", profile$method)
  )
}

measure <- function(alternative) {
  recipe <- alternative$recipe
  nodes <- recipe$pipeline
  kinds <- vapply(nodes, `[[`, character(1), "kind")
  recipe_fields <- c("language", "pipeline", "preprocessing",
                     if (!is.null(profile$fit_target_storage)) "fit_target_storage")
  if (!setequal(names(recipe), recipe_fields) || !identical(recipe$fit_target_storage, profile$fit_target_storage) ||
      !identical(recipe$language, "R") || !identical(recipe$preprocessing, "legacy") ||
      !(identical(kinds, c("input", "model")) ||
        (!check_inputs && identical(kinds, c("input", "transform", "model")))) ||
      !setequal(names(nodes[[1L]]), c("id", "kind", "inputs")) ||
      length(nodes[[1L]]$inputs)) {
    stop("Expected an R local-controller input and supported learner recipe.", call. = FALSE)
  }
  ids <- vapply(nodes, `[[`, character(1), "id")
  model <- nodes[[length(nodes)]]
  cpp <- !is.null(profile$native) && identical(model$call, "n4m_cpp.standalone_fit_predict")
  if (cpp && !identical(model$method, args[[3L]])) {
    stop("The R C++ learner must identify the qualified MB-PLS method.", call. = FALSE)
  }
  properties <- c("id", "kind", "inputs", "call", "library", "library_version", "params")
  if (any(!nzchar(ids)) || anyDuplicated(ids) ||
      !all(vapply(seq.int(2L, length(nodes)), function(i) {
        expected <- if (cpp && i == length(nodes)) c(properties, "method") else properties
        setequal(names(nodes[[i]]), expected) && identical(nodes[[i]]$inputs, list(ids[[i - 1L]]))
      }, logical(1)))) {
    stop("Expected a linear recipe with explicit step parameters and distinct node IDs.", call. = FALSE)
  }
  snv <- NULL
  if (length(nodes) == 3L) {
    transform <- nodes[[2L]]
    if (!identical(transform$call, "nirs4all_snv") || !identical(transform$library, "n4m") ||
        !identical(transform$library_version, versions("n4m")) ||
        !setequal(names(transform$params), c("ddof", "with_mean", "with_std"))) {
      stop("Expected the installed n4m SNV transform with explicit parameters.", call. = FALSE)
    }
    snv <- transform$params
  }
  native_call <- if (check_inputs) profile$native else "nirs4all_pls"
  native <- cpp || identical(model$call, native_call)
  mixomics <- identical(model$call, mixomics_call) && identical(args[[3L]], "models.pls.pls_regression")
  mb_libraries <- c("MBAnalysis::MBPLS" = "MBAnalysis", "ade4::mbpls" = "ade4")
  library <- if (native) "n4m" else if (mixomics) "mixOmics" else if (identical(model$call, profile$call)) {
    if (!is.null(profile$library)) profile$library else if (multiblock) "multiblock" else "pls"
  } else if (!is.null(profile$native) && model$call %in% names(mb_libraries)) {
    mb_libraries[[model$call]]
  }
  if (is.null(library) || !identical(library, model$library) ||
      !identical(model$library_version, versions(library))) {
    stop("The installed R libraries differ from the saved recipe versions.", call. = FALSE)
  }
  if (check_inputs) {
    operations <- switch(model$call,
      "lwpls::lwpls_fit" = lwpls_operations(model$params),
      "sgPLS::gPLS" = sgpls_operations(model$params),
      "multiblock::rosa" = rosa_operations(model$params),
      mbpls_operations(model$params, native, cpp, model$call))
    if (!direct_only) learner <- nirs4all::nirs4all_controller(
      function(x, y) {
        if (!identical(rownames(x), fit$ids) || raw_sha256(t(x)) != input_digests$x_train ||
            raw_sha256(y) != input_digests$y_train) {
          stop("The R SDK changed the calibration data.", call. = FALSE)
        }
        operations$fit(x, y)
      },
      function(state, x) {
        if (!identical(rownames(x), evaluate$ids) || raw_sha256(t(x)) != input_digests$x_eval) {
          stop("The R SDK changed the held-out data.", call. = FALSE)
        }
        operations$predict(state, x)
      },
      operations$name)
  } else if (native) {
    supported <- c("algo", "n_components", "center_x", "center_y", "scale_x", "scale_y")
    if (!setequal(names(model$params), supported) || !identical(model$params$algo, profile$algo)) {
      stop("Expected explicit n4m learner parameters.", call. = FALSE)
    }
    if (!direct_only) learner <- do.call(nirs4all::nirs4all_pls, model$params)
  } else {
    operations <- if (mixomics) mixomics_operations(model$params) else reference_operations(model$params)
    # The SDK must hand the learner the calibration rows only, then the held-out rows.
    if (!direct_only) learner <- nirs4all::nirs4all_controller(
      function(x, y) {
        if (!identical(rownames(x), fit$ids)) {
          stop("The SDK fitted the learner on rows other than the calibration rows.", call. = FALSE)
        }
        operations$fit(x, y)
      },
      function(state, x) {
        if (!identical(rownames(x), evaluate$ids)) {
          stop("The SDK predicted rows other than the held-out rows.", call. = FALSE)
        }
        operations$predict(state, x)
      },
      operations$name)
  }
  responses <- if (is.matrix(fit$y)) ncol(fit$y) else 0L
  if (responses > 1L && (native || check_inputs || !identical(profile$method, "svdpc"))) {
    # PCR scores depend on X only, so its responses fit independently; PLS2 scores do not.
    stop("Only the PCR reference decomposes a response matrix into SDK pipelines.", call. = FALSE)
  }
  runtime <- c(list(
                    language_version = as.character(getRversion()),
                    platform = R.version$platform, library = library,
                    library_version = versions(library),
                    input_raw_f64le_sha256 = input_digests), provenance)
  if (!direct_only) {
    runtime$sdk <- "nirs4all"
    runtime$sdk_version <- versions("nirs4all")
    runtime$n4m <- n4m::n4m_version()
  }
  if (check_inputs) runtime$effective_input_sha256 <- input_digests
  if (responses) runtime$response_pipelines <- responses
  observation <- function(predictions, mode, runtime) {
    width <- max(responses, 1L)
    predictions <- matrix(as.numeric(predictions), nrow = length(evaluate$ids))
    if (ncol(predictions) != width || !all(is.finite(predictions)) ||
        !identical(dim(as.matrix(evaluate$y)), dim(predictions))) {
      stop("Expected one finite prediction per held-out sample and response.", call. = FALSE)
    }
    values <- if (responses) lapply(seq_len(nrow(predictions)), function(i) as.list(predictions[i, ]))
      else as.list(as.numeric(predictions))
    list(id = alternative$id, role = alternative$role, mode = mode, recipe = recipe,
         runtime = runtime, outputs = list(list(name = "prediction",
           sample_ids = as.list(evaluate$ids), values = values)),
         metrics = list(rmse = sqrt(mean((predictions - as.matrix(evaluate$y))^2))))
  }
  runs <- list()
  if (!direct_only) {
    steps <- if (is.null(snv)) list() else list(do.call(nirs4all::nirs4all_snv, snv))
    template <- nirs4all::nirs4all_pipeline(steps = steps, learner = nirs4all::nirs4all_pls())
    executable <- jsonlite::fromJSON(nirs4all::nirs4all_export_pipeline(template, format = "json"),
                                     simplifyVector = FALSE)
    alias <- "r.qualification.reference"
    executable$pipeline[[length(executable$pipeline)]] <- list(
      model = list(class = alias, params = model$params))
    recipe_path <- tempfile(fileext = ".json")
    on.exit(unlink(recipe_path), add = TRUE)
    json <- jsonlite::toJSON(executable, auto_unbox = TRUE, digits = I(17), null = "null")
    writeLines(json, recipe_path, useBytes = TRUE)
    pipeline <- nirs4all::nirs4all_r_pipeline_from_recipe(recipe_path, controllers = setNames(list(
      function(params) {
        if (!identical(params, model$params))
          stop("The R SDK changed the declared learner parameters.", call. = FALSE)
        learner
      }), alias))
    runtime$sdk_execution <- list(
      entry_point = "nirs4all::nirs4all_r_pipeline_from_recipe / nirs4all_fit / nirs4all_predict",
      recipe_format = "json", recipe = paste0(as.character(json), "\n"),
      recipe_sha256 = digest::digest(file = recipe_path, algo = "sha256"))
    fit_predict <- function() {
      # One SDK pipeline per response column; a vector target is a single pipeline.
      columns <- if (responses) lapply(seq_len(responses), function(j) fit$y[, j]) else list(fit$y)
      do.call(cbind, lapply(columns, function(y) {
        state <- nirs4all::nirs4all_fit(pipeline, fit$x, y, preprocessing = recipe$preprocessing)
        nirs4all::nirs4all_predict(state, evaluate$x)
      }))
    }
    predictions <- fit_predict()
    if (cpp) runtime <- c(runtime, operations$provenance())
    runs[[1L]] <- observation(predictions, "in-n4a", record_timing(runtime, fit_predict, predictions))
  }
  if (length(args) == 5L) {
    direct_predict <- function() {
      x_fit <- if (is.null(snv)) fit$x else do.call(n4m::snv_transform, c(list(X = fit$x), snv))
      x_evaluate <- if (is.null(snv)) evaluate$x else do.call(
        n4m::snv_transform, c(list(X = evaluate$x), snv))
      if (native && !multiblock) {
        state <- do.call(n4m::n4m_fit, c(list(X = x_fit, Y = fit$y), model$params))
        return(n4m::n4m_predict(state, x_evaluate))
      }
      operations$predict(operations$fit(x_fit, fit$y), x_evaluate)
    }
    direct <- direct_predict()
    runtime$sdk <- "direct R packages"
    runtime$sdk_version <- NULL
    runs[[length(runs) + 1L]] <- observation(direct, "out-n4a", record_timing(runtime, direct_predict, direct))
  }
  runs
}

result <- list(method_id = args[[3L]], cases = list(list(
  id = args[[4L]], inputs = inputs, runs = unlist(lapply(plan, measure), recursive = FALSE)
)))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = I(17), pretty = TRUE, null = "null"), "\n")
