# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
data <- as.matrix(read.csv(file.path(args[[1]], "data.csv"), header = FALSE))
starts <- t(as.matrix(read.csv(file.path(args[[1]], "starts.csv"), header = FALSE)))
storage.mode(starts) <- "integer"
distance <- function(correction) {
    fit <- robustbase::covMcd(data, nsamp = "deterministic", initHsets = starts,
                              use.correction = correction, names = FALSE)
    sqrt(stats::mahalanobis(data, fit$center, fit$cov))
}
cat(jsonlite::toJSON(list(version = as.character(packageVersion("robustbase")),
                         corrected = distance(TRUE), uncorrected = distance(FALSE)),
                     digits = 17, auto_unbox = TRUE))
