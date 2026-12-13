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
if (p$fun == "mdatools") {
  fit <- mdatools::pls(X, Y, ncomp = ncomp, center = TRUE, scale = TRUE, method = "simpls")
  pred <- predict(fit, Xt)$y.pred[, ncomp, , drop = FALSE]
  write_result(job$dir, list(predictions = matrix(pred, nrow = nrow(Xt))), package_versions("mdatools"))
  quit(save = "no")
}
if (isTRUE(p$scale_y)) stop("pls scales predictors only")
data <- data.frame(Y = I(Y), X = I(X))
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
scores <- predict(fit, newdata = newdata, ncomp = seq_len(ncomp), type = "scores")
write_result(job$dir, list(predictions = pred, scores = matrix(scores, nrow = nrow(Xt))),
             package_versions("pls"))
