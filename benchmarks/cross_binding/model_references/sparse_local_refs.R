# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Published sparse and local PLS called with their own functions:
#   kind = "lwpls":   lwpls::lwpls_fit (locally weighted PLS, Kim et al. 2011)
#   kind = "gpls":    sgPLS::gPLS (group PLS, Liquet et al. 2016)
#   kind = "splsda":  spls::splsda (sparse PLS discriminant analysis)
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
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
  if (isTRUE(p$scale)) {
    prediction <- predict(fit, Xt)$predict[, , ncomp]
  } else {
    # predict.gPLS requires scale = TRUE; its formula with unit scales on the package fit.
    A <- fit$loadings$X; C <- fit$mat.c; Tm <- fit$variates$X
    Ys <- scale(Y, center = TRUE, scale = FALSE)
    betay <- as.matrix(coef(lm(Ys ~ Tm)))[-1L, , drop = FALSE]
    B <- A %*% solve(t(C) %*% A) %*% betay
    prediction <- sweep(scale(Xt, center = colMeans(X), scale = FALSE) %*% B, 2L, colMeans(Y), "+")
  }
  write_result(job$dir, list(predictions = as.numeric(t(as.matrix(prediction)))),
               package_versions("sgPLS"))
} else if (p$kind == "splsda") {
  suppressMessages(library(spls))
  labels <- as.integer(job$arrays$labels)
  # `select` is the sparse-direction rule: splsda hard-codes "simpls", spls::spls defaults to "pls2".
  if (p$select == "splsda") {
    fit <- spls::splsda(X, labels, K = as.integer(p$K), eta = p$eta, kappa = 0.5, classifier = "lda",
                        scale.x = TRUE, eps = 1e-4, maxstep = 100)
    scaled <- scale(Xt, fit$meanx, fit$normx)
    scores <- as.matrix(predict(fit$spls.fit, newx = scaled))
    selected <- seq_len(ncol(X)) %in% fit$A
  } else {
    # The same sparse PLS regression on the one-hot response (two classes: the second level).
    groups <- sort(unique(labels))
    onehot <- if (length(groups) > 2L) 1 * outer(labels, groups, "==") else matrix(as.numeric(labels == groups[2L]), ncol = 1L)
    fit <- spls::spls(X, onehot, K = as.integer(p$K), eta = p$eta, kappa = 0.5, select = p$select,
                      fit = "simpls", scale.x = TRUE, scale.y = FALSE, eps = 1e-4, maxstep = 100)
    scores <- as.matrix(predict(fit, newx = Xt))
    selected <- seq_len(ncol(X)) %in% fit$A
  }
  write_result(job$dir, list(scores = scores, selected = as.numeric(selected)),
               package_versions("spls"))
} else if (p$kind == "batch_simpls") {
  Y <- as.matrix(job$arrays$Y)
  fit <- pls::plsr(Y ~ X, ncomp = as.integer(p$ncomp), method = "simpls", scale = FALSE)
  prediction <- predict(fit, newdata = list(X = Xt), ncomp = as.integer(p$ncomp))
  dim(prediction) <- c(nrow(Xt), ncol(Y))
  write_result(job$dir, list(predictions = prediction), package_versions("pls"))
} else if (p$kind == "jico") {
  suppressMessages(library(JICO))
  # JICO::continuum returns the continuum-regression weights C (Stone and Brooks, gam = alpha /
  # (1 - alpha)); the package's own C2beta regresses the response on the scores X C.
  Y <- matrix(as.numeric(job$arrays$y), ncol = 1L)
  x_mean <- colMeans(X); y_mean <- mean(Y)
  Xc <- sweep(X, 2L, x_mean); Yc <- Y - y_mean
  fit <- JICO::continuum(Xc, Yc, lambda = 0, gam = p$gam, om = as.integer(p$om), verbose = FALSE)
  beta <- JICO:::C2beta(Xc, Yc, fit$C, lambda = 0)$beta
  prediction <- sweep(Xt, 2L, x_mean) %*% beta + y_mean
  write_result(job$dir, list(predictions = as.numeric(prediction)),
               package_versions("JICO"))
} else stop("unknown kind")
