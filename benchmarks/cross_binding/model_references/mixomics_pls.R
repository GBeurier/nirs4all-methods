# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# mixOmics::pls (regression mode), a secondary reference of the PLS regressors.
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
suppressMessages(library(mixOmics))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- as.matrix(job$arrays$X); Y <- as.matrix(job$arrays$Y); Xt <- as.matrix(job$arrays$Xt)
ncomp <- as.integer(job$params$ncomp)
colnames(X) <- colnames(Xt) <- paste0("V", seq_len(ncol(X)))
options <- list(X = X, Y = Y, ncomp = ncomp,
                scale = isTRUE(job$params$scale), mode = "regression")
if (!is.null(job$params$tol)) options$tol <- job$params$tol
if (!is.null(job$params$max_iter)) options$max.iter <- as.integer(job$params$max_iter)
fit <- do.call(mixOmics::pls, options)
pred <- predict(fit, newdata = Xt)$predict[, , ncomp]
write_result(job$dir, list(predictions = matrix(pred, nrow = nrow(Xt)), iterations = fit$iter), package_versions("mixOmics"))
