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
  cal_q <- as.numeric(cal$Q[, ncomp])
  q <- as.numeric(evaluated$Q[, ncomp])
  # Convert the package's squared orthogonal distance to the native
  # calibration-normalized DModX convention.
  outputs <- list(q = q, orthogonal = sqrt(q),
                  dmodx = sqrt(q * (nrow(X) - ncomp - 1) / sum(cal_q)),
                  t2 = as.numeric(evaluated$T2[, ncomp]))
} else {
  alpha <- as.numeric(job$params$alpha)
  model <- fit(alpha)
  cal <- model$res$cal$xdecomp
  new <- stats::predict(model, job$arrays$Xt)$xdecomp
  cal_t2 <- as.numeric(cal$T2[, ncomp])
  cal_q <- as.numeric(cal$Q[, ncomp])
  t2 <- as.numeric(new$T2[, ncomp])
  q <- as.numeric(new$Q[, ncomp])
  # Empirical (1 - alpha) limits: sample quantile type 7 of the package statistics
  # of the calibration rows. The stock mdatools limits are moment based.
  limit <- function(v) as.numeric(stats::quantile(v, 1 - alpha, type = 7L))
  stock_t2 <- as.numeric(model$T2lim["Extremes limits", ncomp])
  stock_q <- as.numeric(model$Qlim["Extremes limits", ncomp])
  outputs <- list(
    t2 = t2, q = q, t2_reference = cal_t2, q_reference = cal_q,
    t2_threshold = limit(cal_t2), q_threshold = limit(cal_q),
    t2_alarms = as.numeric(t2 > limit(cal_t2)), q_alarms = as.numeric(q > limit(cal_q)),
    any_alarms = as.numeric(t2 > limit(cal_t2) | q > limit(cal_q)),
    t2_threshold_stock = stock_t2, q_threshold_stock = stock_q,
    t2_alarms_stock = as.numeric(t2 > stock_t2),
    q_alarms_stock = as.numeric(q > stock_q),
    any_alarms_stock = as.numeric(t2 > stock_t2 | q > stock_q)
  )
}
write_result(job$dir, outputs, package_versions("mdatools"))
