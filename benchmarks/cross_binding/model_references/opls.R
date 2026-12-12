# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- job$arrays$X
Y <- job$arrays$Y
Xt <- job$arrays$Xt
p <- job$params
k <- as.integer(p$n_components)

suppressPackageStartupMessages(library(ropls))
invisible(capture.output(
  fit <- ropls::opls(X, Y[, 1L], predI = 1L, orthoI = k - 1L,
                      scaleC = if (isTRUE(p$scale)) "standard" else "center",
                      crossvalI = 7L, permI = 0L,
                      fig.pdfC = "none", info.txtC = "none", plotSubC = "none")
))
outputs <- list(predictions = as.numeric(predict(fit, Xt)))
versions <- package_versions("ropls")
write_result(job$dir, outputs, versions)
