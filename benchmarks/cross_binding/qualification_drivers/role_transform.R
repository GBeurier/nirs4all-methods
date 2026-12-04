# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Fit archived spectral role recipes through the nirs4all R SDK and return the
# held-out spectra after the tested transform.
#
# nirs4all_fit_role_recipe() parses each recipe file and fits it as an n4m role
# pipeline on the calibration rows. The R SDK has no transform verb, so the
# spectra are read from the SDK-fitted owner pipeline (fitted$role_pipeline,
# also used by nirs4all_predict) with n4m_estimator_transform(): the input of
# the terminal learner. The SDK's trained-pipeline envelope is then exported
# and imported in memory and must reproduce those spectra exactly.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript role_transform.R PLAN", call. = FALSE)
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
if (!nzchar(sdk_source) || !nzchar(native_path)) {
  stop("The R SDK source and Methods library must be given explicitly.", call. = FALSE)
}
pkgload::load_all(sdk_source, export_all = FALSE, quiet = TRUE)
invisible(loadNamespace("n4m"))
mapped_libraries <- function() {
  entries <- grep("/libn4m[.]so([.][0-9]+)*$", readLines("/proc/self/maps"), value = TRUE)
  unique(normalizePath(sub("^[^/]*", "", entries), mustWork = TRUE))
}
mapped <- mapped_libraries()
if (!identical(mapped, normalizePath(native_path, mustWork = TRUE))) {
  stop("The R binding did not load exactly the requested Methods library.", call. = FALSE)
}
version_of <- function(package) as.character(utils::packageVersion(package))
runtime <- list(
  sdk = "nirs4all", sdk_version = version_of("nirs4all"),
  sdk_revision = Sys.getenv("N4M_QUALIFICATION_R_SDK_REVISION"),
  sdk_source_sha256 = Sys.getenv("N4M_QUALIFICATION_R_SDK_HASH"),
  execution_api = paste("nirs4all::nirs4all_fit_role_recipe;",
                        "n4m::n4m_estimator_transform(fitted$role_pipeline)"),
  language_version = as.character(getRversion()), platform = R.version$platform,
  n4m_r_version = version_of("n4m"), native_version = n4m::n4m_version(),
  loaded_libn4m = mapped, native_sha256 = digest::digest(file = mapped, algo = "sha256"),
  methods_binding_linkage = "dynamic")

raw_sha256 <- function(values) {
  digest::digest(writeBin(as.double(values), raw(), size = 8L, endian = "little"),
                 algo = "sha256", serialize = FALSE)
}
partition <- function(part) {
  rows <- part$x
  ids <- vapply(part$sample_ids, identity, character(1))
  if (!length(ids) || anyDuplicated(ids) || length(rows) != length(ids) ||
      any(lengths(rows) != length(rows[[1L]]))) {
    stop("Expected one dense row per unique sample ID.", call. = FALSE)
  }
  x <- matrix(unlist(rows, use.names = FALSE), nrow = length(ids), byrow = TRUE)
  if (!is.double(x) || !all(is.finite(x))) stop("Expected finite binary64 spectra.", call. = FALSE)
  list(ids = ids, x = x, y = unlist(part$y, use.names = FALSE))
}
decimal <- function(values) sprintf("%.17g", values)

measure <- function(item) {
  data <- jsonlite::read_json(item$dataset)
  fit <- partition(data$fit)
  evaluate <- partition(data$evaluate)
  if (length(fit$y) != length(fit$ids) || !is.double(fit$y) || !all(is.finite(fit$y))) {
    stop("Expected one finite calibration target per sample.", call. = FALSE)
  }
  fitted <- nirs4all::nirs4all_fit_role_recipe(item$recipe, fit$x, fit$y)
  steps <- n4m::n4m_role_pipeline_steps(fitted$role_pipeline)
  spectra <- n4m::n4m_estimator_transform(fitted$role_pipeline, evaluate$x)
  prediction <- nirs4all::nirs4all_predict(fitted, evaluate$x)
  envelope <- nirs4all::nirs4all_export_trained_pipeline(fitted)
  restored <- nirs4all::nirs4all_import_trained_pipeline(envelope)
  if (!identical(dim(spectra), dim(evaluate$x)) || !all(is.finite(spectra)) ||
      length(prediction) != length(evaluate$ids) || !all(is.finite(prediction))) {
    stop("Expected finite same-axis held-out spectra and one prediction per sample.", call. = FALSE)
  }
  list(
    id = item$id,
    effective_input_raw_f64le_sha256 = list(
      x_train = raw_sha256(t(fit$x)), y_train = raw_sha256(fit$y),
      x_eval = raw_sha256(t(evaluate$x))),
    effective_input_shapes = list(x_train = dim(fit$x), y_train = c(length(fit$y), 1L),
                                  x_eval = dim(evaluate$x)),
    steps = lapply(seq_len(nrow(steps)), function(k) list(
      method_id = steps$method_id[k], role = steps$role[k],
      n_features_in = steps$n_features_in[k], n_features_out = steps$n_features_out[k])),
    preprocessing_owner = fitted$preprocessing_owner,
    fitted_envelope_sha256 = digest::digest(as.character(envelope), algo = "sha256",
                                            serialize = FALSE),
    fitted_state_replay_exact = identical(
      n4m::n4m_estimator_transform(restored$role_pipeline, evaluate$x), spectra) &&
      identical(nirs4all::nirs4all_predict(restored, evaluate$x), prediction),
    terminal_prediction_raw_f64le_sha256 = raw_sha256(prediction),
    sample_ids = as.list(evaluate$ids),
    shape = dim(spectra),
    values = decimal(t(spectra)))
}

plan <- jsonlite::read_json(args[[1L]])
results <- lapply(plan, measure)
if (!identical(mapped_libraries(), mapped)) {
  stop("Another Methods library was mapped during the run.", call. = FALSE)
}
cat(jsonlite::toJSON(list(runtime = runtime, results = results), auto_unbox = TRUE,
                     null = "null"), "\n")
