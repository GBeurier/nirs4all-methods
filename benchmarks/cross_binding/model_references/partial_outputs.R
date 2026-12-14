# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Stock R calls of the partial-output primaries (partial_outputs.py). Each kind
# calls one published function unchanged and returns its own output fields.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
p <- job$params
X <- job$arrays$X

if (p$kind == "wvc") {
  # plsVarSel::WVC_pls without a threshold: cumulative WVC scores, W, P and Q.
  suppressPackageStartupMessages(library(plsVarSel))
  r <- plsVarSel::WVC_pls(as.numeric(job$arrays$y), X, ncomp = as.integer(p$ncomp),
                          normalize = isTRUE(p$normalize))
  write_result(job$dir, list(wvc_scores = r$WVC, final_scores = r$WVC[, ncol(r$WVC)], weights_w = r$W,
                             loadings_p = r$P, y_loadings_q = r$Q),
               package_versions("plsVarSel"))
} else if (p$kind == "jico") {
  # JICO::continuum on caller-centred data (the package does not centre), lambda = 0.
  suppressPackageStartupMessages(library(JICO))
  Y <- matrix(as.numeric(job$arrays$y), ncol = 1L)
  fit <- JICO::continuum(X, Y, lambda = 0, gam = p$gam, om = as.integer(p$om), verbose = FALSE)
  write_result(job$dir, list(directions = fit$C), package_versions("JICO", "nleqslv"))
} else if (p$kind == "gapder") {
  # prospectr::gapDer(m = 2, w = 1, s = 1): the 5-point filter (1, 0, -2, 0, 1) / 4 on
  # the valid interior columns 3..p-2, divided by delta.wav^2.
  suppressPackageStartupMessages(library(prospectr))
  out <- prospectr::gapDer(X, m = 2L, w = 1L, s = 1L, delta.wav = p$delta)
  write_result(job$dir, list(interior = unname(out)), package_versions("prospectr"))
} else if (p$kind == "pca_monitor") {
  # mdatools::pca and predict.pca: per-row T2 and Q of the monitored rows at k components.
  suppressPackageStartupMessages(library(mdatools))
  k <- as.integer(p$ncomp)
  model <- mdatools::pca(X, ncomp = k, center = TRUE, scale = FALSE, method = "svd", info = "")
  new <- stats::predict(model, job$arrays$Xt)
  write_result(job$dir, list(monitored_t2 = as.numeric(new$T2[, k]),
                             monitored_q = as.numeric(new$Q[, k]),
                             eigenvalues = as.numeric(model$eigenvals[seq_len(k)])),
               package_versions("mdatools"))
} else if (p$kind == "coeffrv") {
  # FactoMineR::coeffRV: RV coefficient of the column-centred configurations.
  suppressPackageStartupMessages(library(FactoMineR))
  r <- FactoMineR::coeffRV(X, job$arrays$Z)
  write_result(job$dir, list(cka_similarity = r$rv), package_versions("FactoMineR"))
} else if (p$kind == "plsr") {
  # pls::plsr(method = "simpls", scale = FALSE) on the rows the caller passes.
  suppressPackageStartupMessages(library(pls))
  y <- as.numeric(job$arrays$y)
  k <- as.integer(p$ncomp)
  fit <- pls::plsr(y ~ X, ncomp = k, method = "simpls", scale = FALSE)
  pred <- stats::predict(fit, newdata = list(X = job$arrays$Xt), ncomp = k)
  write_result(job$dir, list(coefficients = as.numeric(stats::coef(fit, ncomp = k)),
                             predictions = as.numeric(pred)),
               package_versions("pls"))
} else if (p$kind == "snv") {
  # prospectr::standardNormalVariate: row centring and division by the row sd (n - 1).
  suppressPackageStartupMessages(library(prospectr))
  write_result(job$dir, list(transformed = unname(prospectr::standardNormalVariate(X))),
               package_versions("prospectr"))
} else {
  stop("unknown kind ", p$kind)
}
