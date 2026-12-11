# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Execute the same R learner operations directly and through a public SDK recipe.

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 3L, args[[1L]] %in% c("cli", "sdk", "cli-timing"))
sdk <- identical(args[[1L]], "sdk")
timing <- identical(args[[1L]], "cli-timing")
jobs <- jsonlite::read_json(args[[2L]])
if (sdk) loadNamespace("nirs4all")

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
                  inputs = inputs, eval = list(X = mat(query)), roles = list("predict"))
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
  matrix(as.numeric(unlist(prediction$data)), nrow = nrow(query), byrow = TRUE)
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
    "r_reference.MIRPLS" = , "r_reference.GroupSparsePLS" = ,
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
                               blockScale = if (standardize) "sqrtnvar" else "none", method = "simpls")
      centers <- lapply(blocks, colMeans)
      scales <- lapply(blocks, function(block) if (standardize) apply(block, 2L, stats::sd) * sqrt(ncol(block)) else 1)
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
      fit <- pls::plsr(y ~ x, data = data.frame(y = I(Y), x = I(K_c)), ncomp = k, scale = FALSE)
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
    "r_reference.MIRPLS" = , "r_reference.GroupSparsePLS" = ,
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

measure <- function(job) {
  X <- matrix_rows(job$x)
  Y <- matrix_rows(job$y)
  query <- matrix_rows(job$query)
  rownames(X) <- rownames(Y) <- unlist(job$fit_ids)
  rownames(query) <- unlist(job$query_ids)
  options <- job$reference_options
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
  arms <- lapply(arm_names, function(arm) {
    is_native <- identical(arm, "methods")
    is_cpp <- identical(arm, "cpp")
    path <- job$recipes[[arm]]
    expected <- if (is_native || is_cpp) job$method_options else options$parameters
    draws <- NULL
    fit <- if (is_cpp) function(x, y) list(X = x, Y = as.matrix(y))
      else if (is_native) function(x, y) fit_native(job$method_options, x, as.matrix(y))
      else function(x, y) fit_reference(options, affine, x, as.matrix(y), draws)
    predict <- if (is_cpp) function(state, x) cpp_prediction(job$cpp, job$method_options, state$X, state$Y, x)
      else if (is_native) function(state, x) stats::predict(state, x)
      else function(state, x) matrix(as.numeric(predict_reference(options, state, x)), nrow = nrow(x))
    if (sdk) {
      factory <- function(params) {
        stopifnot(identical(params, expected))
        nirs4all::nirs4all_controller(fit, predict, name = arm, allow_missing = allow_missing, multi_output = TRUE)
      }
      pipeline <- nirs4all::nirs4all_r_pipeline_from_recipe(path, setNames(list(factory), paste0("r.qualification.", arm)))
    }
    operation_ns <- 0
    execute <- function(x, y, test) {
      if (timing) started <- microbenchmark::get_nanotime()
      if (sdk) {
        state <- nirs4all::nirs4all_fit(pipeline, x, y)
        values <- nirs4all::nirs4all_predict(state, test)
      } else {
        values <- predict(fit(x, y), test)
      }
      values <- matrix(as.numeric(values), nrow = nrow(test))
      if (timing) operation_ns <<- operation_ns + microbenchmark::get_nanotime() - started
      values
    }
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
    draws <- options$draws
    result <- execute(X, Y, query)
    elapsed <- (microbenchmark::get_nanotime() - start) / 1e6
    stopifnot(all(is.finite(result)))
    list(values = lapply(seq_len(nrow(result)), function(i) as.list(result[i, ])), folds = fold_results,
         elapsed_ms = if (timing) operation_ns / 1e6 else elapsed,
         recipe_sha256 = if (sdk) digest::digest(file = path, algo = "sha256") else NULL)
  })
  names(arms) <- arm_names
  list(arms = arms, fit_ids = job$fit_ids, query_ids = job$query_ids, fixture_sha256 = job$fixture_sha256,
       inputs = list(x_train = mat_digest(X), y_train = mat_digest(Y), x_eval = mat_digest(query)),
       runtime = list(language_version = as.character(getRversion()), methods_revision = n4m::n4m_git_revision(),
                      reference_callable = options$symbol, reference_package = options$package,
                      reference_version = library_version,
                      r_sdk_version = if (sdk) as.character(utils::packageVersion("nirs4all")) else NULL))
}

if (nzchar(Sys.getenv("N4M_ANCHORED_LIBRARY_SHA256"))) {
  stopifnot(is.character(n4m::n4m_git_revision()))
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  mapped <- unique(sub("^.*[[:space:]](/[^[:space:]]+)$", "\\1", entries))
  stopifnot(length(mapped) == 1L,
            identical(digest::digest(file = mapped, algo = "sha256"), Sys.getenv("N4M_ANCHORED_LIBRARY_SHA256")))
}
out <- setNames(lapply(jobs, function(job) {
  result <- tryCatch(measure(job), error = function(error) list(error = conditionMessage(error)))
  cat(job$method, job$scenario, if (is.null(result$error)) "executed" else result$error, "\n")
  result
}), vapply(jobs, `[[`, "", "id"))
writeLines(jsonlite::toJSON(out, auto_unbox = TRUE, digits = I(17), null = "null"), args[[3L]])
