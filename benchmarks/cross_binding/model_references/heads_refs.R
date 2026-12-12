# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Published survival and boosting heads called with their own functions:
#   kind = "coxplsDR": plsRcox::coxplsDR (Bastien 2008, deviance-residual PLS-Cox)
#   kind = "glmboost": mboost::glmboost (componentwise linear L2 boosting)
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- as.matrix(job$arrays$X); Xt <- as.matrix(job$arrays$Xt)
p <- job$params
colnames(X) <- colnames(Xt) <- paste0("V", seq_len(ncol(X)))

if (p$kind == "coxplsDR") {
  suppressMessages(library(plsRcox))
  survival_response <- as.matrix(job$arrays$T)
  # Every convergence setting is passed to survival::coxph through `...`: the
  # native Newton iteration stops at tol 1e-10 on the partial likelihood.
  fit <- plsRcox::coxplsDR(X, time = survival_response[, 1L], event = survival_response[, 2L],
                           ncomp = as.integer(p$ncomp), scaleX = TRUE, scaleY = FALSE,
                           modepls = "regression", allres = TRUE, ties = p$ties,
                           eps = 1e-12, toler.chol = 1e-14, iter.max = 200L, timefix = FALSE)
  prediction <- predict(fit, newdata = Xt, type = "lp", reference = "zero")
  write_result(job$dir, list(predictions = as.numeric(prediction),
                             calibration = as.numeric(predict(fit, newdata = X, type = "lp", reference = "zero"))),
               package_versions("plsRcox", "survival", "mixOmics"))
} else if (p$kind == "glmboost") {
  suppressMessages(library(mboost))
  y <- as.numeric(job$arrays$y)
  fit <- mboost::glmboost(x = X, y = y, center = TRUE, family = mboost::Gaussian(),
                          control = mboost::boost_control(mstop = as.integer(p$mstop), nu = p$nu))
  prediction <- as.numeric(predict(fit, newdata = Xt))
  write_result(job$dir, list(predictions = prediction,
                             calibration = as.numeric(predict(fit, newdata = X))),
               package_versions("mboost"))
} else stop("unknown kind")
