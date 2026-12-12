# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
root <- args[[1L]]
alpha <- as.numeric(args[[2L]])
correction <- as.logical(args[[3L]])
x <- as.matrix(read.csv(file.path(root, "data.csv"), header = FALSE))
starts <- t(as.matrix(read.csv(file.path(root, "starts.csv"), header = FALSE)))
storage.mode(starts) <- "integer"
fit <- robustbase::covMcd(x, alpha = alpha, nsamp = "deterministic", initHsets = starts,
                          use.correction = correction, names = FALSE)
report <- list(
  version = as.character(packageVersion("robustbase")),
  raw_support = fit$best - 1L,
  raw_scatter = fit$raw.cov / prod(fit$raw.cnp2),
  correction_factors = c(fit$raw.cnp2, fit$cnp2),
  reweight_support = which(fit$raw.weights != 0) - 1L,
  scatter = fit$cov,
  distances = sqrt(fit$mah),
  mask = fit$mcd.wt != 0
)
cat(jsonlite::toJSON(report, digits = 17, auto_unbox = TRUE))
