# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Row inputs and component scores through the R SDK: one case JSON written by
# run_row_input_hosts.py is fitted with nirs4all_fit_role_recipe on the fit
# partition (EPO receives its measured D as row_inputs$external_parameter,
# keyed by sample ID), then the evaluate partition is transformed:
# nirs4all_preprocess (spectra) or nirs4all_component_scores (component_scores).
#
# usage: Rscript r_host.R CASE_JSON
suppressPackageStartupMessages({
  library(jsonlite)
  library(nirs4all)
})
case_path <- commandArgs(trailingOnly = TRUE)[[1]]
spec <- fromJSON(case_path, simplifyVector = FALSE)
matrix_of <- function(rows) do.call(rbind, lapply(rows, function(row) vapply(row, as.numeric, numeric(1))))
ids_of <- function(ids) vapply(ids, as.character, character(1))
row_inputs <- function(part) {
  d <- spec$external_parameter
  if (is.null(d)) return(list())
  list(external_parameter = list(sample_ids = ids_of(d[[part]]$sample_ids),
                                 values = vapply(d[[part]]$values, as.numeric, numeric(1))))
}
fit <- spec$fit
y <- vapply(fit$y, function(row) as.numeric(row[[1]]), numeric(1))
fitted <- nirs4all_fit_role_recipe(list(pipeline = spec$steps), matrix_of(fit$x), y,
                                   sample_ids = ids_of(fit$sample_ids), row_inputs = row_inputs("fit"))
evaluate <- spec$evaluate
X <- matrix_of(evaluate$x)
ids <- ids_of(evaluate$sample_ids)
axis <- vapply(evaluate$axis, as.numeric, numeric(1))
if (identical(spec$output, "component_scores")) {
  scores <- nirs4all_component_scores(fitted, X, sample_ids = ids, row_inputs = row_inputs("evaluate"))
  output <- list(name = scores$name, sample_ids = I(scores$sample_ids),
                 values = lapply(seq_len(nrow(scores$values)), function(i) I(scores$values[i, ])),
                 axis = I(scores$axis), axis_unit = scores$axis_unit,
                 axis_provenance = scores$axis_provenance)
  api <- "nirs4all R SDK nirs4all_fit_role_recipe(row_inputs)/nirs4all_component_scores"
} else {
  values <- nirs4all_preprocess(fitted, X, sample_ids = ids, row_inputs = row_inputs("evaluate"))
  # The output axis is the input axis only when n4m declares every preprocessing step column
  # aligned (manifest `column_aligned`, as in Core). nirs4all_spectral_axis() refuses to certify
  # a declared axis that no fitted step publishes as its fit axis, which is the case here.
  steps <- n4m::n4m_role_pipeline_steps(fitted$role_pipeline)
  aligned <- steps$column_aligned[-nrow(steps)]
  if (is.null(aligned) || !length(aligned) || !all(aligned))
    stop("the preprocessing output axis is not the input axis", call. = FALSE)
  coordinates <- list(values = axis, unit = evaluate$axis_unit)
  stopifnot(ncol(values) == length(axis), nrow(values) == length(ids))
  output <- list(name = "spectra", sample_ids = I(ids),
                 values = lapply(seq_len(nrow(values)), function(i) I(unname(values[i, ]))),
                 axis = I(coordinates$values), axis_unit = coordinates$unit)
  api <- "nirs4all R SDK nirs4all_fit_role_recipe(row_inputs)/nirs4all_preprocess(row_inputs)"
}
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
