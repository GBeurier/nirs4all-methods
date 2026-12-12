# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# dbscan::lof (Hahsler, Piekenbrock, Doran): the local outlier factor of the rows
# of X. dbscan counts the point itself in minPts, so n_neighbors = minPts - 1.
suppressPackageStartupMessages(library(dbscan))
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))), "common.R"))
job <- read_job(commandArgs(trailingOnly = TRUE)[[1L]])
X <- as.matrix(job$arrays$X)
k <- as.integer(job$params$n_neighbors)
write_result(job$dir, list(lof = as.numeric(dbscan::lof(X, minPts = k + 1L))),
             package_versions("dbscan"))
