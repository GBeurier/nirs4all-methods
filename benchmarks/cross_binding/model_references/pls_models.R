# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# pls::plsr / pls::pcr (Mevik, Wehrens, Liland), the references of
# models.pls.pls_regression, models.pls.pls_fit_simple and models.pls.pcr.
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
suppressMessages(library(pls))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- as.matrix(job$arrays$X)
Y <- as.matrix(job$arrays$Y)
Xt <- as.matrix(job$arrays$Xt)
p <- job$params
ncomp <- as.integer(p$ncomp)
scale <- if (isTRUE(p$scale_x)) TRUE else FALSE
y_scale <- rep(1, ncol(Y))
if (isTRUE(p$scale_y)) y_scale <- apply(Y, 2L, sd)
Ys <- sweep(Y, 2L, y_scale, "/")
data <- data.frame(Y = I(Ys), X = I(X))
fit <- if (p$fun == "pcr") {
  pls::pcr(Y ~ X, ncomp = ncomp, data = data, scale = scale, center = TRUE,
           validation = "none")
} else {
  extra <- if (p$method == "oscorespls") list(tol = .Machine$double.eps^2, maxit = 100000L) else list()
  do.call(pls::plsr, c(list(Y ~ X, ncomp = ncomp, data = data, scale = scale, center = TRUE,
                            method = p$method, validation = "none"), extra))
}
newdata <- data.frame(X = I(Xt))
pred <- predict(fit, newdata = newdata, ncomp = ncomp)[, , 1, drop = FALSE]
pred <- matrix(pred, nrow = nrow(Xt), ncol = ncol(Y))
pred <- sweep(pred, 2L, y_scale, "*")
scores <- predict(fit, newdata = newdata, ncomp = seq_len(ncomp), type = "scores")
write_result(job$dir, list(predictions = pred, scores = matrix(scores, nrow = nrow(Xt))),
             package_versions("pls"))
