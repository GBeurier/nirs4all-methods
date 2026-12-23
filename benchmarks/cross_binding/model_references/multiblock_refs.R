# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Published multiblock regressions called with their own functions:
#   multiblock::mbpls / rosa / sopls (Liland), OmicsPLS::o2m (Bouhaddani),
#   ade4::mbpls, MBAnalysis::MBPLS. `kind` selects the call; predictions are
#   made on held-out rows with the calibration preprocessing of the fit.
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- as.matrix(job$arrays$X); Y <- as.matrix(job$arrays$Y); Xt <- as.matrix(job$arrays$Xt)
p <- job$params
sizes <- as.integer(unlist(p$blocks))
columns <- split(seq_len(ncol(X)), rep(seq_along(sizes), sizes))
names(columns) <- paste0("block", seq_along(sizes))
split_blocks <- function(M) lapply(columns, function(i) M[, i, drop = FALSE])
ncomp <- as.integer(p$ncomp)
versions <- NULL

if (p$kind %in% c("mbpls", "rosa", "sopls")) {
  suppressMessages(library(multiblock))
  versions <- package_versions("multiblock")
  frame <- function(M, response) {
    d <- data.frame(row.names = seq_len(nrow(M)))
    d$Y <- I(response)
    for (name in names(columns)) d[[name]] <- I(M[, columns[[name]], drop = FALSE])
    d
  }
  formula <- stats::reformulate(names(columns), response = "Y")
  train <- frame(X, Y)
  query <- frame(Xt, matrix(0, nrow(Xt), ncol(Y)))
}

if (p$kind == "mbpls") {
  standardized <- isTRUE(p$standardized)
  block_scale <- if (is.null(p$block_scale)) "sqrtnvar" else p$block_scale
  # The package default for the unscaled profile is blockScale = "sqrtnvar" and
  # pls::plsr's kernelpls; the standardized profile uses scale = TRUE and simpls.
  fit <- if (standardized) {
    multiblock::mbpls(X = split_blocks(X), Y = Y, ncomp = ncomp, scale = TRUE,
                      blockScale = block_scale, method = "simpls")
  } else if (!is.null(p$method)) {
    multiblock::mbpls(X = split_blocks(X), Y = Y, ncomp = ncomp, scale = FALSE,
                      blockScale = block_scale, method = p$method)
  } else {
    multiblock::mbpls(X = split_blocks(X), Y = Y, ncomp = ncomp, scale = FALSE,
                      blockScale = block_scale)
  }
  prediction <- stats::predict(fit, newdata = split_blocks(Xt), ncomp = ncomp)
} else if (p$kind == "rosa") {
  fit <- multiblock::rosa(formula, data = train, ncomp = ncomp, validation = "none",
                          canonical = isTRUE(p$canonical))
  prediction <- stats::predict(fit, newdata = query, ncomp = ncomp)
} else if (p$kind == "sopls") {
  fit <- multiblock::sopls(formula, ncomp = as.integer(unlist(p$ncomp_blocks)), data = train,
                           validation = "none")
  label <- paste(as.integer(unlist(p$ncomp_blocks)), collapse = ",")
  index <- which(dimnames(fit$fitted)[[3L]] == label)
  calibration <- matrix(fit$fitted[, , index], nrow = nrow(X))
  if (isTRUE(p$calibration_only)) {
    write_result(job$dir, list(calibration = calibration), versions)
    quit(save = "no")
  }
  heldout <- stats::predict(fit, newdata = query, ncomp = as.integer(unlist(p$ncomp_blocks)))
  heldout <- matrix(heldout[, , which(dimnames(heldout)[[3L]] == label)], nrow = nrow(Xt))
  write_result(job$dir, list(predictions = heldout, calibration = calibration), versions)
  quit(save = "no")
} else if (p$kind == "rchemo") {
  suppressPackageStartupMessages(library(rchemo))
  versions <- package_versions("rchemo")
  fit <- rchemo::soplsr(split_blocks(X), Y, Xscaling = "none", Yscaling = "none",
                         nlv = as.integer(unlist(p$ncomp_blocks)))
  prediction <- stats::predict(fit, split_blocks(Xt))
} else if (p$kind == "o2m") {
  suppressMessages(library(OmicsPLS))
  versions <- package_versions("OmicsPLS")
  fit <- OmicsPLS::o2m(X, Y, n = as.integer(p$n_predictive), nx = as.integer(p$n_x_orthogonal),
                       ny = as.integer(p$n_y_orthogonal), stripped = TRUE)
  prediction <- stats::predict(fit, Xt, XorY = "X")
  prediction <- matrix(prediction, nrow = nrow(Xt))
} else if (p$kind == "mbanalysis") {
  suppressMessages(library(MBAnalysis))
  versions <- package_versions("MBAnalysis")
  standardized <- isTRUE(p$standardized)
  colnames(X) <- colnames(Xt) <- paste0("x", seq_len(ncol(X)))
  colnames(Y) <- paste0("y", seq_len(ncol(Y)))
  fit <- MBAnalysis::MBPLS(X = as.data.frame(X), Y = as.data.frame(Y), block = sizes,
                           name.block = names(columns), ncomp = ncomp,
                           scale = standardized, scale.block = standardized,
                           scale.Y = isTRUE(p$scale_y))
  prediction <- predict(fit, newdata = as.data.frame(Xt), ncomp = ncomp)
} else stop("unknown kind ", p$kind)
write_result(job$dir, list(predictions = matrix(prediction, nrow = nrow(Xt))), versions)
