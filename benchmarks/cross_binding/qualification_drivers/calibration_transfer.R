# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

fit_calibration_transfer <- function(source, target, half_width, ridge, center = TRUE) {
  ridge_fit <- function(x, y) {
    if (ridge == 0) {
      # Wide calibration matrices require the minimum-norm solution.
      factors <- base::svd(x)
      keep <- factors$d > max(dim(x)) * .Machine$double.eps * factors$d[1L]
      return(factors$v[, keep, drop = FALSE] %*%
             (crossprod(factors$u[, keep, drop = FALSE], y) / factors$d[keep]))
    }
    p <- ncol(x)
    design <- rbind(x, sqrt(ridge) * diag(p))
    response <- rbind(y, matrix(0, p, ncol(y)))
    base::qr.coef(base::qr(design, tol = 1e-12), response)
  }
  if (is.null(half_width)) {
    source_mean <- if (center) colMeans(source) else numeric(ncol(source))
    target_mean <- if (center) colMeans(target) else numeric(ncol(target))
    return(list(source_mean = source_mean, target_mean = target_mean,
                coefficients = ridge_fit(sweep(source, 2L, source_mean, "-"),
                                         sweep(target, 2L, target_mean, "-"))))
  }
  columns <- lapply(seq_len(ncol(target)), function(j) {
    max(1L, j - half_width):min(ncol(source), j + half_width)
  })
  coefficients <- lapply(seq_along(columns), function(j) {
    ridge_fit(source[, columns[[j]], drop = FALSE], target[, j, drop = FALSE])
  })
  list(columns = columns, coefficients = coefficients)
}

predict_calibration_transfer <- function(fitted, X) {
  if (is.null(fitted$columns)) {
    centered <- sweep(X, 2L, fitted$source_mean, "-")
    return(sweep(centered %*% fitted$coefficients, 2L, fitted$target_mean, "+"))
  }
  do.call(cbind, lapply(seq_along(fitted$columns), function(j) {
    X[, fitted$columns[[j]], drop = FALSE] %*% fitted$coefficients[[j]]
  }))
}

qualify_calibration_transfer <- function(mode, request_path, output_path) {
  request <- jsonlite::fromJSON(request_path)
  data <- request$dataset
  params <- request$params
  train <- data$fit$x
  query <- data$evaluate$x
  donor <- data$target_domain$x
  rownames(train) <- data$fit$sample_ids
  rownames(query) <- data$evaluate$sample_ids
  rownames(donor) <- data$target_domain$source_sample_ids
  features <- as.character(data$fit$axis)
  stopifnot(identical(features, as.character(data$evaluate$axis)),
            identical(features, as.character(data$target_domain$axis)),
            identical(data$fit$axis_unit, data$evaluate$axis_unit),
            identical(data$fit$axis_unit, data$target_domain$axis_unit))
  colnames(train) <- colnames(query) <- colnames(donor) <- features
  if (anyDuplicated(rownames(train)) || anyDuplicated(rownames(donor)) ||
      !setequal(rownames(train), rownames(donor))) stop("Paired calibration sample IDs differ")
  paired <- donor[rownames(train), , drop = FALSE]
  # Core runs these functions in other R processes, which do not receive the global environment.
  fit_calibration_transfer <- fit_calibration_transfer
  predict_calibration_transfer <- predict_calibration_transfer
  fit <- function(X, y) fit_calibration_transfer(X, y, params$half_width, params$ridge)
  start <- proc.time()[["elapsed"]]
  if (identical(mode, "sdk")) {
    # The paired spectra of the target instrument are the targets of the model.
    controller <- nirs4all::nirs4all_controller(fit, predict_calibration_transfer, multi_output = TRUE)
    fitted <- fit_recipe(list(list(model = controller)), train, paired, rownames(train))
    predicted <- nirs4all::nirs4all_predict(fitted, query, rownames(query))
    stopifnot(identical(predicted$sample_ids, data$evaluate$sample_ids))
    rows <- predicted$y_pred
  } else {
    rows <- predict_calibration_transfer(fit(train, paired), query)
  }
  elapsed_ms <- 1000 * (proc.time()[["elapsed"]] - start)
  writeBin(as.double(t(rows)), output_path, size = 8L, endian = "little")
  runtime <- list(R = as.character(getRversion()), elapsed_ms = elapsed_ms)
  if (identical(mode, "sdk")) {
    sdk <- find.package("nirs4all")
    package_digest <- function(extension) {
      digest::digest(file = file.path(sdk, "R", paste0("nirs4all.", extension)), algo = "sha256")
    }
    runtime$sdk_version <- as.character(utils::packageVersion("nirs4all"))
    runtime$sdk_rdb_sha256 <- package_digest("rdb")
    runtime$sdk_rdx_sha256 <- package_digest("rdx")
  }
  cat(jsonlite::toJSON(runtime, auto_unbox = TRUE))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  if (length(args) != 3L || !args[[1L]] %in% c("direct", "sdk"))
    stop("Expected direct or sdk, a request and an output path")
  if (args[[1L]] == "sdk") source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
  qualify_calibration_transfer(args[[1L]], args[[2L]], args[[3L]])
}
