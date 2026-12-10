# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Stock pls orthogonal scores and survival Cox fitting for the PLS-Cox witness.
fit_pls_cox_reference <- function(X, times, events, components) {
  means <- colMeans(X)
  centered <- sweep(X, 2L, means, "-")
  scale <- sqrt(colMeans(centered^2))
  scale[scale == 0] <- 1
  X <- sweep(centered, 2L, scale, "/")
  outcome <- survival::Surv(times, events)
  control <- survival::coxph.control(eps = 1e-12, toler.chol = 1e-14, iter.max = 200, timefix = FALSE)
  null <- survival::coxph(outcome ~ 1, ties = "breslow", control = control)
  deviance <- residuals(null, type = "deviance")
  latent <- pls::oscorespls.fit(X, matrix(deviance, ncol = 1L), ncomp = components,
                               center = FALSE, stripped = FALSE)
  scores <- latent$scores
  separation_warning <- FALSE
  fit <- withCallingHandlers(
    survival::coxph(outcome ~ scores, ties = "breslow", control = control),
    warning = function(warning) {
      if (grepl("coefficient may be infinite", conditionMessage(warning), fixed = TRUE)) {
        separation_warning <<- TRUE
        invokeRestart("muffleWarning")
      }
    })
  if (separation_warning) {
    contrasts <- lapply(which(events != 0), function(i) {
      risk <- which(times >= times[i] & seq_along(times) != i)
      -sweep(scores[risk, , drop = FALSE], 2L, scores[i, ], "-")
    })
    contrasts <- do.call(rbind, contrasts)
    if (utils::packageVersion("quadprog") != "1.5.8") stop("Expected quadprog 1.5.8")
    beta <- quadprog::solve.QP(diag(ncol(scores)), rep(0, ncol(scores)),
                               t(contrasts), rep(1, nrow(contrasts)))$solution
    intercept <- 0
  } else {
    beta <- coef(fit)
    beta[is.na(beta)] <- 0
    intercept <- -sum(fit$means * beta)
  }
  list(means = means, scale = scale, projection = latent$projection, beta = beta, intercept = intercept)
}

predict_pls_cox_reference <- function(fitted, X) {
  standardized <- sweep(sweep(X, 2L, fitted$means, "-"), 2L, fitted$scale, "/")
  as.numeric(standardized %*% fitted$projection %*% fitted$beta + fitted$intercept)
}
