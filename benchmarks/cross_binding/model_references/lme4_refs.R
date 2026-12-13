# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# lme4::lmer (Bates, Maechler, Bolker, Walker): REML random-intercept references of
# diagnostics.variance_components and model_selection.mixed_effects. The optimizer
# is bobyqa with the tightest stopping tolerance the package exposes, because the
# comparison budget is 1e-12 absolute plus 1e-10 relative.
suppressPackageStartupMessages(library(lme4))
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
y <- as.numeric(job$arrays$y)
group <- factor(as.integer(job$arrays$groups), levels = sort(unique(as.integer(job$arrays$groups))))
reml <- isTRUE(as.logical(job$params$reml))
control <- lmerControl(optimizer = "bobyqa", check.conv.singular = "ignore",
                       check.conv.grad = .makeCC("ignore", tol = 1e-3),
                       check.conv.hess = .makeCC("ignore", tol = 1e-6),
                       optCtrl = list(maxfun = 1e7, rhobeg = 0.2, rhoend = as.numeric(job$params$rhoend)))
if (is.null(job$arrays$X)) {
  fit <- lmer(y ~ 1 + (1 | group), REML = reml, control = control)
} else {
  X <- as.matrix(job$arrays$X)
  colnames(X) <- paste0("x", seq_len(ncol(X)))
  data <- data.frame(y = y, group = group, X)
  formula <- stats::as.formula(paste("y ~ 0 +", paste(colnames(X), collapse = " + "), "+ (1 | group)"))
  fit <- lmer(formula, data = data, REML = reml, control = control)
}
components <- as.data.frame(VarCorr(fit))
between <- components$vcov[components$grp == "group"]
within <- sigma(fit)^2
outputs <- list(
  between = between, within = within, variances = c(within, between), icc = between / (between + within),
  log_likelihood = as.numeric(logLik(fit)),
  beta = as.numeric(fixef(fit)),
  covariance = as.matrix(vcov(fit)),
  standard_errors = as.numeric(summary(fit)$coefficients[, "Std. Error"])
)
write_result(job$dir, outputs, package_versions("lme4", "Matrix"))
