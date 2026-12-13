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
# In this scalar-response check, the package returns one PRESS value per rank.
outputs <- list(press_per_component = as.numeric(fit$validation$PRESS[1L, ]))
write_result(job$dir, outputs, package_versions("pls"))
