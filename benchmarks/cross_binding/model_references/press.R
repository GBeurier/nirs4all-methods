# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- job$arrays$X
Y <- job$arrays$Y
p <- job$params
k <- as.integer(p$n_components)

suppressPackageStartupMessages(library(pls))
fit <- pls::plsr(Y ~ X, ncomp = k, validation = "LOO", method = "simpls",
                 center = TRUE, scale = FALSE)
press <- colSums(fit$validation$PRESS)
outputs <- list(press_per_component = press,
                rmse_per_component = sqrt(press / length(Y)),
                selected_n_components = which.min(press))
versions <- package_versions("pls")
write_result(job$dir, outputs, versions)
