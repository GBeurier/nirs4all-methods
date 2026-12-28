# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Row inputs and component scores through the R SDK: one case JSON written by
# run_row_input_hosts.py is fitted in nirs4all_run() on the fit partition (EPO
# reads the measured D of those rows by sample ID; its fitted projection needs no
# D for new rows), then
# nirs4all_transform() gives the evaluate rows as they enter the terminal model:
# spectra, or the component scores of an encoder.
#
# usage: Rscript r_host.R CASE_JSON
suppressPackageStartupMessages({
  library(jsonlite)
  library(nirs4all)
})
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "..",
                 "qualification_drivers", "sdk_fit.R"))
case_path <- commandArgs(trailingOnly = TRUE)[[1]]
spec <- fromJSON(case_path, simplifyVector = FALSE)
matrix_of <- function(rows) do.call(rbind, lapply(rows, function(row) vapply(row, as.numeric, numeric(1))))
ids_of <- function(ids) vapply(ids, as.character, character(1))
fit <- spec$fit
measured <- spec$external_parameter$fit
y <- vapply(fit$y, function(row) as.numeric(row[[1]]), numeric(1))
if (!is.null(measured)) {
  spec$steps[[1L]]$fit_inputs <- list(external_parameter = list(metadata = "external_d"))
  measured <- list(metadata = list(external_d = stats::setNames(measured$values, measured$sample_ids)))
}
fitted <- fit_recipe(spec$steps, matrix_of(fit$x), y, ids_of(fit$sample_ids),
                     operands = measured)
evaluate <- spec$evaluate
X <- matrix_of(evaluate$x)
ids <- ids_of(evaluate$sample_ids)
axis <- vapply(evaluate$axis, as.numeric, numeric(1))
values <- unname(nirs4all_transform(fitted, list(X = X, sample_ids = ids))[[1L]]$values)
output <- list(name = spec$output, sample_ids = I(ids), values = lapply(seq_len(nrow(values)), function(i) I(values[i, ])))
if (identical(spec$output, "component_scores")) {
  output <- c(output, list(axis = I(seq_len(ncol(values))), axis_unit = "component",
                           axis_provenance = "One-based component index"))
} else {
  # EPO is column aligned: its output axis is the input axis.
  stopifnot(ncol(values) == length(axis))
  output <- c(output, list(axis = I(axis), axis_unit = evaluate$axis_unit))
}
api <- "nirs4all R SDK nirs4all_run/nirs4all_transform"
maps <- grep("/libn4m\\.so", readLines("/proc/self/maps"), value = TRUE)
libraries <- unique(sub("^.*? (/)", "/", maps, perl = TRUE))
stopifnot(length(libraries) == 1L)
out <- list(
  output = output, api = api, case_sha256 = digest::digest(file = case_path, algo = "sha256"),
  runtime = list(r = R.version.string, nirs4all = as.character(packageVersion("nirs4all")),
                 n4m = as.character(packageVersion("n4m")), methods_version = n4m::n4m_version(),
                 methods_revision = n4m::n4m_git_revision(),
                 native_library_sha256 = digest::digest(file = libraries[[1L]], algo = "sha256"))
)
cat(toJSON(out, auto_unbox = TRUE, digits = NA), "\n", sep = "")
