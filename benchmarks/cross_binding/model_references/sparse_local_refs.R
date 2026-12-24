# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Published sparse and local PLS called with their own functions:
#   kind = "lwpls":   lwpls::lwpls_fit (locally weighted PLS, Kim et al. 2011)
#   kind = "gpls":    sgPLS::gPLS (group PLS, Liquet et al. 2016)
#   kind = "splsda":  spls::splsda (sparse PLS discriminant analysis)
#   kind = "spls":    spls::spls (sparse PLS regression, Chun & Keles 2010)
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "prm_l1m.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- as.matrix(job$arrays$X); Xt <- as.matrix(job$arrays$Xt)
p <- job$params
colnames(X) <- colnames(Xt) <- paste0("V", seq_len(ncol(X)))

if (p$kind == "lwpls") {
  suppressMessages(library(lwpls))
  y <- as.numeric(job$arrays$y)
  fit <- lwpls::lwpls_fit(X, y, num_comp = as.integer(p$num_comp), localization = p$localization,
                          neighbors = if (is.null(p$neighbors)) NULL else as.integer(p$neighbors),
                          similarity = "euclidean", sparsity = 0, scale = FALSE, robust = FALSE)
  prediction <- predict(fit, Xt)
  write_result(job$dir, list(predictions = as.numeric(prediction[[1L]])),
               package_versions("lwpls"))
} else if (p$kind == "gpls") {
  suppressMessages(library(sgPLS))
  Y <- as.matrix(job$arrays$Y)
  ncomp <- as.integer(p$ncomp)
  boundaries <- as.integer(unlist(p$ind_block_x))
  fit <- sgPLS::gPLS(X, Y, ncomp = ncomp, mode = p$mode, keepX = as.integer(unlist(p$keepX)),
                     ind.block.x = boundaries, scale = isTRUE(p$scale))
  prediction <- predict(fit, Xt)$predict[, , ncomp]
  write_result(job$dir, list(predictions = as.numeric(t(as.matrix(prediction)))),
               package_versions("sgPLS"))
} else if (p$kind == "splsda") {
  suppressMessages(library(spls))
  labels <- as.integer(job$arrays$labels)
  fit <- spls::splsda(X, labels, K = as.integer(p$K), eta = p$eta, kappa = 0.5,
                      classifier = "lda", scale.x = TRUE, eps = 1e-4, maxstep = 100)
  write_result(job$dir, list(classes = as.numeric(as.character(predict(fit, Xt))) - 1L,
                             selected = as.integer(seq_len(ncol(X)) %in% fit$A)),
               package_versions("spls", "pls", "MASS"))
} else if (p$kind == "spls") {
  suppressMessages(library(spls))
  fit <- spls::spls(X, as.matrix(job$arrays$Y), K = as.integer(p$K), eta = p$eta,
                    scale.x = p$scale_x, scale.y = p$scale_y)
  # predict.spls 2.3.2 adds the mean but leaves the response in scaled units:
  # the fitted object gives the standard deviations (1 without scale.y).
  mu <- drop(fit$mu)
  scaled <- sweep(as.matrix(predict(fit, Xt)), 2, mu)
  predictions <- sweep(sweep(scaled, 2, fit$normy, "*"), 2, mu, "+")
  write_result(job$dir, list(predictions = predictions),
               package_versions("spls"))
} else if (p$kind == "batch_simpls") {
  Y <- as.matrix(job$arrays$Y)
  fit <- pls::plsr(Y ~ X, ncomp = as.integer(p$ncomp), method = "simpls", scale = FALSE)
  prediction <- predict(fit, newdata = list(X = Xt), ncomp = as.integer(p$ncomp))
  dim(prediction) <- c(nrow(Xt), ncol(Y))
  write_result(job$dir, list(predictions = prediction), package_versions("pls"))
} else if (p$kind == "jico") {
  suppressMessages(library(JICO))
  Y <- matrix(as.numeric(job$arrays$y), ncol = 1L)
  fit <- JICO::continuum(X, Y, lambda = 0, gam = p$gam, om = as.integer(p$om), verbose = FALSE)
  write_result(job$dir, list(directions = fit$C), package_versions("JICO"))
} else if (p$kind == "prm") {
  grDevices::pdf(file = NULL)
  y <- as.numeric(job$arrays$y)
  a <- as.integer(p$ncomp)
  fit <- if (is.null(p$recycled))
    chemometrics::prm(X, y, a = a, fairct = p$fairct, opt = "median", usesvd = FALSE) else
    prm_l1m(X, y, a, p$fairct, p$recycled)
  write_result(job$dir, list(coefficients = as.numeric(fit$coef),
                            calibration = as.numeric(fit$fitted.values)),
               package_versions("chemometrics", "pcaPP"))
} else stop("unknown kind")
