# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Calibration retention through the R SDK: one case JSON written by
# run_retention_hosts.py is fitted with nirs4all_fit_role_recipe on the fit
# partition, and the result is nirs4all_calibration_retention (the Methods ABI
# 2.27 fit keep mask of that fit, mapped to the fit sample IDs).
#
# usage: Rscript r_host.R CASE_JSON
suppressPackageStartupMessages({
  library(jsonlite)
  library(nirs4all)
})
case_path <- commandArgs(trailingOnly = TRUE)[[1]]
spec <- fromJSON(case_path, simplifyVector = FALSE)
fit <- spec$fit
num <- function(v) if (is.null(v)) NA_real_ else as.numeric(v)
X <- do.call(rbind, lapply(fit$x, function(row) vapply(row, num, numeric(1))))
y <- vapply(fit$y, function(row) {
  if (length(row) != 1L) stop("one target per row is expected")
  num(row[[1]])
}, numeric(1))
ids <- vapply(fit$sample_ids, as.character, character(1))
fitted <- nirs4all_fit_role_recipe(list(pipeline = spec$steps), X, y, sample_ids = ids)
result <- nirs4all_calibration_retention(fitted)
out <- list(
  output = list(name = result$name, input_partition = result$input_partition,
                sample_ids = I(result$sample_ids), values = I(result$values),
                retained_ids = I(result$retained_ids)),
  api = "nirs4all R SDK nirs4all_fit_role_recipe/nirs4all_calibration_retention",
  runtime = list(r = R.version.string, nirs4all = as.character(packageVersion("nirs4all")),
                 n4m = as.character(packageVersion("n4m")), methods_version = n4m::n4m_version(),
                 methods_revision = n4m::n4m_git_revision())
)
cat(toJSON(out, auto_unbox = TRUE, digits = NA), "\n", sep = "")
