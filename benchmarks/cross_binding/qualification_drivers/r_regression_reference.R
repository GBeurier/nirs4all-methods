# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Execute the same R learner operations directly and through a public SDK recipe.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(args[[1L]] %in% c("cli", "sdk", "cli-timing", "sdk-operator-timing", "cli-timing-worker", "sdk-timing-worker"))
worker <- args[[1L]] %in% c("cli-timing-worker", "sdk-timing-worker")
# sdk-operator-timing takes a fourth argument, the number of measured pairs after one warm-up pair.
operator_timing <- identical(args[[1L]], "sdk-operator-timing")
stopifnot(length(args) == if (worker) 1L else if (operator_timing) 4L else 3L)
sdk <- args[[1L]] %in% c("sdk", "sdk-timing-worker") || operator_timing
timing <- args[[1L]] %in% c("cli-timing", "cli-timing-worker")
repetitions <- if (operator_timing) as.integer(args[[4L]]) else 0L
stopifnot(!operator_timing || repetitions >= 2L)
if (!worker) jobs <- jsonlite::read_json(args[[2L]])
if (sdk) {
  if (worker) invisible(capture.output(loadNamespace("nirs4all"))) else loadNamespace("nirs4all")
}

matrix_rows <- function(rows) {
  matrix(vapply(unlist(rows, recursive = FALSE), function(v)
    if (is.null(v)) NA_real_ else as.double(v), numeric(1L)),
    nrow = length(rows), byrow = TRUE)
}

mat_digest <- function(matrix) digest::digest(writeBin(as.double(t(matrix)), raw(), size = 8L, endian = "little"),
                                              algo = "sha256", serialize = FALSE)

named_matrix <- function(x) {
  colnames(x) <- paste0("V", seq_len(ncol(x)))
  x
}

fit_native <- function(options, X, Y) {
  params <- options$parameters
  keys <- intersect(names(params), c("blocks", "feature_groups"))
  aux <- lapply(params[keys], unlist)
  params[keys] <- NULL
  steps <- list(list(method_id = options$method, params = lapply(params, unlist)))
  estimator <- n4m::n4m_role_pipeline(steps)
  do.call(n4m::n4m_estimator_fit, c(list(object = estimator, X = X, y = Y), aux))
}

cpp_prediction <- function(runner, options, X, Y, query) {
  mat <- function(x) list(rows = nrow(x), cols = ncol(x), data = as.list(as.double(t(x))))
  parameters <- options$parameters
  keys <- intersect(names(parameters), c("blocks", "feature_groups"))
  inputs <- c(list(X = mat(X), Y = mat(Y)), parameters[keys])
  parameters[keys] <- NULL
  request <- list(id = options$method, op = "fit", method_id = options$method, params = parameters,
                  inputs = inputs, eval = list(X = mat(query)), roles = list("predict"),
                  operator_clock = TRUE)
  file <- tempfile(fileext = ".jsonl")
  on.exit(unlink(file), add = TRUE)
  writeLines(jsonlite::toJSON(request, digits = I(17), auto_unbox = TRUE, na = "null"), file)
  response <- system2(runner$executable, stdin = file, stdout = TRUE, stderr = TRUE)
  if (!is.null(attr(response, "status")) || length(response) != 2L)
    stop("The C++ prediction command refused the fixture.", call. = FALSE)
  identity <- jsonlite::fromJSON(response[[1L]], simplifyVector = FALSE)$identity
  if (!identical(identity$git_revision, runner$revision) ||
      !identical(normalizePath(identity$library_path), normalizePath(runner$library)))
    stop("The C++ prediction command loaded a different library.", call. = FALSE)
  result <- jsonlite::fromJSON(response[[2L]], simplifyVector = FALSE)
  if (!identical(result$status, "ok") || !identical(result$id, options$method))
    stop("C++ prediction refused the fixture: ", result$message, call. = FALSE)
  prediction <- result$outputs$predict
  stopifnot(prediction$rows == nrow(query), prediction$cols == ncol(Y))
  list(values = matrix(as.numeric(unlist(prediction$data)), nrow = nrow(query), byrow = TRUE),
       operator_ns = result$operator_ms * 1e6)
}

fit_gpls_reference <- function(p, X, Y, k) {
  if (!is.null(p$group_lambda))
    stop("GroupSparsePLS replay requires keep_groups in place of group_lambda.", call. = FALSE)
  groups <- unlist(p$feature_groups, use.names = FALSE)
  columns <- seq_len(ncol(X))
  boundaries <- unlist(p$ind.block.x, use.names = FALSE)
  if (length(groups)) {
    stopifnot(length(groups) == ncol(X))
    columns <- order(groups)
    boundaries <- which(diff(groups[columns]) != 0)
  }
  keep <- unlist(if (is.null(p$keepX)) p$keep_groups else p$keepX, use.names = FALSE)
  if (!length(keep)) keep <- 0L
  n_groups <- length(boundaries) + 1L
  stopifnot(length(keep) %in% c(1L, k), all(keep >= 0 & keep <= n_groups))
  keep <- rep_len(keep, k)
  keep[keep == 0L] <- n_groups
  mode <- if (is.null(p$mode)) "regression" else p$mode
  scaled <- !identical(p$scale, FALSE)
  max_iter <- if (is.null(p$max_iter)) 500L else p$max_iter
  tol <- if (is.null(p$tol)) 1e-6 else p$tol
  X <- named_matrix(X[, columns, drop = FALSE])
  Y <- as.matrix(Y)
  model <- sgPLS::gPLS(X, Y, ncomp = k, mode = mode, keepX = as.integer(keep),
                       ind.block.x = as.integer(boundaries), scale = scaled,
                       max.iter = max_iter, tol = tol)
  list(model = model, columns = columns, scaled = scaled,
       x_mean = colMeans(X), y_mean = colMeans(Y))
}

predict_gpls_reference <- function(state, X, k) {
  X <- named_matrix(X[, state$columns, drop = FALSE])
  if (state$scaled)
    return(stats::predict(state$model, X)$predict[, , k, drop = FALSE])
  # predict.gPLS assumes scaled inputs. Apply its formula with unit scales.
  fit <- state$model
  A <- fit$loadings$X
  Tm <- fit$variates$X
  betay <- as.matrix(coef(lm(fit$Y ~ Tm)))[-1L, , drop = FALSE]
  B <- A %*% solve(t(fit$mat.c) %*% A) %*% betay
  sweep(sweep(X, 2L, state$x_mean) %*% B, 2L, state$y_mean, "+")
}

fit_reference <- function(options, affine, X, Y, draws) {
  p <- options$parameters
  k <- as.integer(if (is.null(p$ncomp)) p$n_components else p$ncomp)
  switch(options$symbol,
    "r_reference.PairedPCR" = , "pls::pcr" = {
      pls::pcr(y ~ x, ncomp = k, data = data.frame(y = I(Y), x = I(X)), scale = isTRUE(p$scale),
               center = !identical(p$center, FALSE), validation = "none", method = "svdpc")
    },
    "r_reference.PairedPLS" = , "pls::plsr" = {
      solver <- if (is.null(p$method)) "simpls" else p$method
      pls::plsr(y ~ x, ncomp = k, data = data.frame(y = I(Y), x = I(X)), scale = isTRUE(p$scale),
                center = !identical(p$center, FALSE), validation = "none", method = solver)
    },
    "r_reference.MixOmicsPLS" = , "mixOmics::pls" = mixOmics::pls(named_matrix(X), Y, ncomp = k,
      scale = isTRUE(p$scale), mode = "regression"),
    "r_reference.GroupSparsePLS" = , "sgPLS::gPLS" = fit_gpls_reference(p, X, Y, k),
    "r_reference.MIRPLS" = ,
    "r_reference.FusedSparsePLS" = , "r_reference.BoostingPLS" = affine(X, Y),
    "r_reference.CPPLS" = pls::cppls(y ~ x, ncomp = k, data = data.frame(y = Y[, 1L], x = I(X)), scale = FALSE),
    "r_reference.SparseSIMPLS" = spls::spls(X, Y, K = k, eta = p$sparsity_lambda),
    "r_reference.OPLS" = {
      invisible(capture.output(model <- suppressWarnings(ropls::opls(X, Y[, 1L], predI = k,
        orthoI = p$n_orthogonal, scaleC = "center", crossvalI = 1L, permI = 0L,
        fig.pdfC = "none", info.txtC = "none", plotSubC = "none"))))
      model
    },
    "r_reference.RobustPLS" = chemometrics::prm(X, Y[, 1L], a = k, opt = "median", usesvd = FALSE),
    "r_reference.PLSGLM" = lapply(seq_len(ncol(Y)), function(j)
      plsRglm::plsRglm(Y[, j], X, nt = k, modele = paste0("pls-glm-", p$family), scaleX = FALSE, verbose = FALSE)),
    "r_reference.MeanFilledSIMPLS" = {
      means <- colMeans(X, na.rm = TRUE)
      missing <- which(is.na(X), arr.ind = TRUE)
      X[missing] <- means[missing[, 2L]]
      list(means = means, fit = pls::simpls.fit(X, Y, ncomp = k, center = TRUE, stripped = TRUE))
    },
    "r_reference.BaggingPLS" = , "r_reference.RandomSubspacePLS" = {
      x_mean <- colMeans(X)
      y_mean <- colMeans(Y)
      X <- sweep(X, 2L, x_mean)
      Y <- sweep(Y, 2L, y_mean)
      subspace <- !is.null(p$features_per_subspace)
      members <- lapply(draws, function(sample) {
        rows <- if (subspace) seq_len(nrow(X)) else unlist(sample)
        cols <- if (subspace) unlist(sample) else seq_len(ncol(X))
        components <- min(k, length(rows) - 1L, length(cols))
        model <- pls::simpls.fit(X[rows, cols, drop = FALSE], Y[rows, , drop = FALSE],
                                 ncomp = components, center = FALSE, stripped = TRUE)
        list(columns = cols, coefficients = matrix(model$coefficients[, , components], nrow = length(cols)))
      })
      list(x_mean = x_mean, y_mean = y_mean, members = members)
    },
    "r_reference.StandardizedMBPLS" = , "r_reference.CovarianceMBPLS" = {
      width <- ncol(X) %/% p$n_blocks
      sizes <- c(rep(width, p$n_blocks - 1L), ncol(X) - width * (p$n_blocks - 1L))
      columns <- split(seq_len(ncol(X)), rep(seq_len(p$n_blocks), sizes))
      colnames(X) <- paste0("x", seq_len(ncol(X)))
      colnames(Y) <- paste0("y", seq_len(ncol(Y)))
      blocks <- lapply(columns, function(cols) X[, cols, drop = FALSE])
      names(blocks) <- paste0("block", seq_along(blocks))
      standardize <- isTRUE(p$standardized)
      fit <- multiblock::mbpls(X = blocks, Y = Y, ncomp = k, scale = standardize,
                               blockScale = "sqrtnvar", method = if (standardize) "simpls" else "kernelpls")
      centers <- lapply(blocks, colMeans)
      scales <- lapply(blocks, function(block) {
        column_scale <- if (standardize) apply(block, 2L, stats::sd) else 1
        column_scale * sqrt(ncol(block))
      })
      list(fit = fit, widths = columns, centers = centers, scales = scales)
    },
    "kernlab_pls_reference.KernelPLS" = {
      kernel <- switch(p$kernel, linear = kernlab::vanilladot(),
        rbf = kernlab::rbfdot(sigma = p$gamma),
        polynomial = kernlab::polydot(degree = p$degree, scale = p$gamma, offset = p$coef0),
        sigmoid = kernlab::tanhdot(scale = p$gamma, offset = p$coef0))
      K <- kernlab::kernelMatrix(kernel, X)
      if (p$kernel == "rbf") diag(K) <- 1
      n <- nrow(K)
      J <- matrix(1 / n, n, n)
      K_c <- K - J %*% K - K %*% J + J %*% K %*% J
      k <- if (ncol(Y) == 1L && all(K == diag(n))) 1L else k
      fit <- pls::plsr(y ~ x, data = data.frame(y = I(Y), x = I(K_c)), ncomp = k,
                       scale = FALSE, method = "simpls")
      list(fit = fit, k = k, X = X, K = K, kernel = kernel, J = J)
    },
    stop("No R reference operation for ", options$symbol, call. = FALSE))
}

predict_reference <- function(options, state, X) {
  p <- options$parameters
  k <- as.integer(if (is.null(p$ncomp)) p$n_components else p$ncomp)
  switch(options$symbol,
    "r_reference.PairedPCR" = , "pls::pcr" = , "r_reference.PairedPLS" = , "pls::plsr" =
      stats::predict(state, ncomp = k, newdata = data.frame(x = I(X))),
    "r_reference.MixOmicsPLS" = , "mixOmics::pls" =
      stats::predict(state, newdata = named_matrix(X))$predict[, , k, drop = FALSE],
    "r_reference.GroupSparsePLS" = , "sgPLS::gPLS" = predict_gpls_reference(state, X, k),
    "r_reference.MIRPLS" = ,
    "r_reference.FusedSparsePLS" = , "r_reference.BoostingPLS" =
      sweep(sweep(X, 2L, state$Xmean) %*% state$B, 2L, state$Ymean, "+"),
    "r_reference.CPPLS" = stats::predict(state, ncomp = k, newdata = data.frame(x = I(X))),
    "r_reference.SparseSIMPLS" = stats::predict(state, X),
    "r_reference.OPLS" = ropls::predict(state, X),
    "r_reference.RobustPLS" = X %*% state$coef + state$intercept,
    "r_reference.PLSGLM" = do.call(cbind, lapply(state, function(fit)
      as.numeric(stats::predict(fit, newdata = X, type = "response")))),
    "r_reference.MeanFilledSIMPLS" = {
      missing <- which(is.na(X), arr.ind = TRUE)
      X[missing] <- state$means[missing[, 2L]]
      B <- matrix(state$fit$coefficients[, , k], nrow = ncol(X))
      sweep(sweep(X, 2L, state$fit$Xmeans) %*% B, 2L, state$fit$Ymeans, "+")
    },
    "r_reference.BaggingPLS" = , "r_reference.RandomSubspacePLS" = {
      centered <- sweep(X, 2L, state$x_mean)
      sums <- Reduce("+", lapply(state$members, function(member)
        centered[, member$columns, drop = FALSE] %*% member$coefficients))
      sweep(sums / length(state$members), 2L, state$y_mean, "+")
    },
    "r_reference.StandardizedMBPLS" = , "r_reference.CovarianceMBPLS" = {
      blocks <- Map(function(cols, center, scale)
        sweep(sweep(X[, cols, drop = FALSE], 2L, center), 2L, scale, "/"),
        state$widths, state$centers, state$scales)
      B <- matrix(state$fit$coefficients[, , k], nrow = ncol(X))
      sweep(sweep(do.call(cbind, blocks), 2L, state$fit$Xmeans) %*% B, 2L, state$fit$Ymeans, "+")
    },
    "kernlab_pls_reference.KernelPLS" = {
      cross <- if (p$kernel == "sigmoid") {
        vapply(seq_len(nrow(state$X)), function(j)
          vapply(seq_len(nrow(X)), function(i) as.numeric(state$kernel(X[i, ], state$X[j, ])), numeric(1L)),
          numeric(nrow(X)))
      } else kernlab::kernelMatrix(state$kernel, X, state$X)
      if (p$kernel == "rbf" && identical(X, state$X)) cross <- state$K
      left <- matrix(1 / nrow(state$K), nrow(X), nrow(state$K))
      centered <- cross - left %*% state$K - cross %*% state$J + left %*% state$K %*% state$J
      stats::predict(state$fit, ncomp = state$k, newdata = data.frame(x = I(centered)))
    })
}

measure <- function(job, prepare_only = FALSE) {
  X <- matrix_rows(job$x)
  Y <- matrix_rows(job$y)
  query <- matrix_rows(job$query)
  rownames(X) <- rownames(Y) <- unlist(job$fit_ids)
  rownames(query) <- unlist(job$query_ids)
  options <- job$reference_options
  if (options$symbol %in% c("r_reference.GroupSparsePLS", "sgPLS::gPLS")) {
    options$symbol <- "sgPLS::gPLS"
    options$package <- "sgPLS"
    options$affine_source <- NULL
  }
  library_version <- as.character(utils::packageVersion(options$package))
  suppressPackageStartupMessages(library(options$package, character.only = TRUE))
  affine <- NULL
  if (!is.null(options$affine_source)) {
    stopifnot(identical(digest::digest(file = options$affine_source, algo = "sha256"), options$source_sha256))
    env <- new.env()
    sys.source(options$affine_source, envir = env)
    affine <- env$fit_reference
  }
  allow_missing <- job$method == "models.specialized.missing_aware_nipals"
  arm_names <- if (timing) "reference" else names(job$recipes)
  runners <- lapply(arm_names, function(arm) {
    is_native <- identical(arm, "methods")
    is_cpp <- identical(arm, "cpp")
    paired <- !is.null(job$cpp)
    clock_operation <- !is_cpp && (timing || worker || (paired && !sdk))
    path <- job$recipes[[arm]]
    expected <- if (is_native || is_cpp) job$method_options else options$parameters
    draws <- NULL
    fit <- if (is_cpp) function(x, y) list(X = x, Y = as.matrix(y))
      else if (is_native) function(x, y) fit_native(job$method_options, x, as.matrix(y))
      else function(x, y) fit_reference(options, affine, x, if (timing) y else as.matrix(y), draws)
    operation_ns <- 0
    predict <- if (is_cpp) function(state, x) {
        result <- cpp_prediction(job$cpp, job$method_options, state$X, state$Y, x)
        operation_ns <<- operation_ns + result$operator_ns
        result$values
      }
      else if (is_native) function(state, x) stats::predict(state, x)
      else function(state, x) {
        values <- predict_reference(options, state, x)
        if (timing) values else matrix(as.numeric(values), nrow = nrow(x))
      }
    # Operator clocks: each interval covers exactly one fit or predict callback of the
    # controller; recording the interval and the input shape happens after it closes.
    clock <- new.env()
    reset_clock <- function() {
      clock$fit <- numeric(0)
      clock$predict <- numeric(0)
      clock$fit_shapes <- list()
      clock$predict_shapes <- list()
    }
    reset_clock()
    controller_fit <- if (!operator_timing && (!paired || is_cpp)) fit else function(x, y) {
      started <- microbenchmark::get_nanotime()
      state <- fit(x, y)
      finished <- microbenchmark::get_nanotime()
      clock$fit <- c(clock$fit, finished - started)
      clock$fit_shapes <- c(clock$fit_shapes, list(dim(as.matrix(x))))
      state
    }
    controller_predict <- if (!operator_timing && (!paired || is_cpp)) predict else function(state, x) {
      started <- microbenchmark::get_nanotime()
      values <- predict(state, x)
      finished <- microbenchmark::get_nanotime()
      clock$predict <- c(clock$predict, finished - started)
      clock$predict_shapes <- c(clock$predict_shapes, list(dim(as.matrix(x))))
      values
    }
    if (sdk) {
      factory <- function(params) {
        stopifnot(identical(params, expected))
        nirs4all::nirs4all_controller(controller_fit, controller_predict, name = arm,
                                      allow_missing = allow_missing, multi_output = TRUE)
      }
      pipeline <- nirs4all::nirs4all_r_pipeline_from_recipe(path, setNames(list(factory), paste0("r.qualification.", arm)))
    }
    execute <- function(x, y, test) {
      # Subset the fold rows before the clock: the native arm receives sliced arrays.
      force(x)
      force(y)
      force(test)
      if (clock_operation) started <- microbenchmark::get_nanotime()
      if (sdk) {
        state <- nirs4all::nirs4all_fit(pipeline, x, y)
        values <- nirs4all::nirs4all_predict(state, test)
      } else {
        values <- predict(fit(x, y), test)
      }
      if (clock_operation) operation_ns <<- operation_ns + microbenchmark::get_nanotime() - started
      matrix(as.numeric(values), nrow = nrow(test))
    }
    function() {
      reset_clock()
      operation_ns <<- 0
      start <- microbenchmark::get_nanotime()
      fold_results <- lapply(job$folds, function(fold) {
        fit_rows <- unlist(fold$train)
        validation <- unlist(fold$validation)
        draws <<- fold$draws
        prediction <- execute(X[fit_rows, , drop = FALSE], Y[fit_rows, , drop = FALSE], X[validation, , drop = FALSE])
        stopifnot(all(is.finite(prediction)))
        list(sample_ids = as.list(rownames(X)[validation]),
             values = lapply(seq_len(nrow(prediction)), function(i) as.list(prediction[i, ])))
      })
      draws <<- options$draws
      result <- execute(X, Y, query)
      elapsed <- (microbenchmark::get_nanotime() - start) / 1e6
      if (paired && sdk && !is_cpp) elapsed <- sum(clock$fit, clock$predict) / 1e6
      else if (is_cpp || clock_operation) elapsed <- operation_ns / 1e6
      stopifnot(all(is.finite(result)))
      c(list(values = lapply(seq_len(nrow(result)), function(i) as.list(result[i, ])), folds = fold_results,
             elapsed_ms = elapsed,
             recipe_sha256 = if (sdk) digest::digest(file = path, algo = "sha256") else NULL),
        if (operator_timing) list(fit_ns = clock$fit, predict_ns = clock$predict,
                                  fit_shapes = clock$fit_shapes, predict_shapes = clock$predict_shapes))
    }
  })
  names(runners) <- arm_names
  runtime <- list(language_version = as.character(getRversion()), methods_revision = n4m::n4m_git_revision(),
                  reference_callable = options$symbol, reference_package = options$package,
                  reference_version = library_version,
                  r_sdk_version = if (sdk) as.character(utils::packageVersion("nirs4all")) else NULL,
                  r_sdk_path = if (sdk) find.package("nirs4all") else NULL)
  if (sdk && worker) {
    runtime$r_sdk_code_sha256 <- digest::digest(file = system.file("R", "nirs4all.rdb", package = "nirs4all"),
      algo = "sha256")
  }
  metadata <- list(fit_ids = job$fit_ids, query_ids = job$query_ids, fixture_sha256 = job$fixture_sha256,
                   inputs = list(x_train = mat_digest(X), y_train = mat_digest(Y), x_eval = mat_digest(query)),
                   runtime = runtime)
  if (prepare_only) {
    metadata$na_f64le <- paste(sprintf("%02x", as.integer(writeBin(NA_real_, raw(), size = 8L,
      endian = "little"))), collapse = "")
    return(c(list(runners = runners), metadata))
  }
  arms <- if (!operator_timing) lapply(runners, function(run) run()) else {
    # One warm-up pair, then measured pairs in alternating arm order inside this process.
    first <- list()
    trials <- setNames(lapply(arm_names, function(arm) list()), arm_names)
    for (trial in 0:repetitions) {
      for (arm in if (trial %% 2L) arm_names else rev(arm_names)) {
        observed <- runners[[arm]]()
        if (trial == 0L) {
          first[[arm]] <- observed
          next
        }
        stopifnot(identical(observed$values, first[[arm]]$values),
                  identical(observed$folds, first[[arm]]$folds))
        trials[[arm]] <- c(trials[[arm]], list(observed[c("elapsed_ms", "fit_ns", "predict_ns")]))
      }
    }
    lapply(setNames(arm_names, arm_names), function(arm) c(
      first[[arm]][c("values", "folds", "recipe_sha256", "fit_shapes", "predict_shapes")],
      list(trials = trials[[arm]])))
  }
  c(list(arms = arms), metadata)
}

if (nzchar(Sys.getenv("N4M_ANCHORED_LIBRARY_SHA256"))) {
  stopifnot(is.character(n4m::n4m_git_revision()))
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  mapped <- unique(sub("^.*[[:space:]](/[^[:space:]]+)$", "\\1", entries))
  stopifnot(length(mapped) == 1L,
            identical(digest::digest(file = mapped, algo = "sha256"), Sys.getenv("N4M_ANCHORED_LIBRARY_SHA256")))
}
if (worker) {
  send <- function(result) {
    cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = I(17), null = "null"), "\n", sep = "")
    flush(stdout())
  }
  send(list(identity = list(language_version = as.character(getRversion()),
    methods_revision = n4m::n4m_git_revision())))
  input <- file("stdin", open = "r")
  repeat {
    line <- readLines(input, n = 1L)
    if (!length(line)) break
    request <- jsonlite::fromJSON(line, simplifyVector = FALSE)
    response <- tryCatch({
      if (request$op == "prepare") {
        ignored <- capture.output(prepared <- measure(request$job, prepare_only = TRUE))
        prepared[setdiff(names(prepared), "runners")]
      } else {
        # Some packages write diagnostics to stdout. Keep the protocol stream JSON.
        ignored <- capture.output(observed <- prepared$runners[[request$arm]]())
        observed
      }
    }, error = function(error) list(error = conditionMessage(error)))
    send(response)
  }
  close(input)
  quit(save = "no", status = 0L)
}
out <- setNames(lapply(jobs, function(job) {
  result <- tryCatch(measure(job), error = function(error) list(error = conditionMessage(error)))
  cat(job$method, job$scenario, if (is.null(result$error)) "executed" else result$error, "\n")
  result
}), vapply(jobs, `[[`, "", "id"))
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null"), args[[3L]])
