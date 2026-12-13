# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Published reference for the PLS diagnostics and monitoring statistics:
# mdatools::pls (Kucheryavskiy). T^2 and Q come from the package decompositions
# of the calibration rows (diagnostics) or of the monitored rows through
# predict() (monitoring).
suppressPackageStartupMessages(library(mdatools))
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- job$arrays$X
y <- matrix(job$arrays$y, ncol = 1L)
ncomp <- as.integer(job$params$n_components)
limit_type <- if (is.null(job$params$limit_type)) "ddmoments" else job$params$limit_type
fit <- function(alpha) {
  mdatools::pls(X, y, ncomp = ncomp, center = isTRUE(job$params$center),
                scale = isTRUE(job$params$scale), cv = NULL,
                method = "simpls", lim.type = limit_type, alpha = alpha, info = "")
}
if (identical(job$params$mode, "diagnostics")) {
  model <- fit(0.05)
  cal <- model$res$cal$xdecomp
  evaluated <- if (is.null(job$arrays$Xt)) cal else stats::predict(model, job$arrays$Xt)$xdecomp
  outputs <- list(q = as.numeric(evaluated$Q[, ncomp]),
                  t2 = as.numeric(evaluated$T2[, ncomp]))
} else {
  alpha <- as.numeric(job$params$alpha)
  model <- fit(alpha)
  cal <- model$res$cal$xdecomp
  new <- stats::predict(model, job$arrays$Xt)$xdecomp
  outputs <- list(
    t2 = as.numeric(new$T2[, ncomp]), q = as.numeric(new$Q[, ncomp]),
    t2_reference = as.numeric(cal$T2[, ncomp]), q_reference = as.numeric(cal$Q[, ncomp]),
    t2_threshold = as.numeric(model$T2lim["Extremes limits", ncomp]),
    q_threshold = as.numeric(model$Qlim["Extremes limits", ncomp])
  )
}
write_result(job$dir, outputs, package_versions("mdatools"))
