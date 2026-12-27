# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Calibration retention through the R SDK: one case JSON written by
# run_retention_hosts.py runs in nirs4all_run() on the fit partition. The result
# is the keep mask that the fitted filter reports for its rows, by sample ID.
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
recipe_path <- paste0(case_path, ".pipeline.json")
step <- spec$steps[[1L]]
write_json(list(steps = list(list(method_id = sub("^n4m:", "", step$class), role = "sample_filter", params = step$params)),
                candidates = list(structure(list(), names = character()))), recipe_path, auto_unbox = TRUE, digits = NA)
started <- microbenchmark::get_nanotime()
run <- nirs4all_run(recipe_path, nirs4all_dataset(X, y, ids), save_artifacts = FALSE, save_charts = FALSE)
mask <- run$blocks[[length(run$blocks)]]$mask
keep <- unlist(mask$keep)[match(ids, unlist(mask$sample_ids))]
elapsed_ms <- (microbenchmark::get_nanotime() - started) / 1e6
out <- list(
  output = list(name = "calibration-keep-mask", input_partition = "fit", sample_ids = I(ids), values = I(keep),
                retained_ids = I(ids[keep])),
  api = "nirs4all R SDK nirs4all_run",
  runtime = list(r = R.version.string, nirs4all = as.character(packageVersion("nirs4all")),
                 n4m = as.character(packageVersion("n4m")), methods_version = n4m::n4m_version(),
                 methods_revision = n4m::n4m_git_revision(), elapsed_ms = elapsed_ms,
                 sdk_recipe_sha256 = digest::digest(file = recipe_path, algo = "sha256"))
)
cat(toJSON(out, auto_unbox = TRUE, digits = NA), "\n", sep = "")
