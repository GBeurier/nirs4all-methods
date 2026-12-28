# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Fit archived selector role recipes through the nirs4all R SDK.
#
# nirs4all_run() reads the steps of each recipe file (one Methods selector, then a terminal learner) and fits
# them on the calibration rows. The optional `fold_ids` fit input is the archived calibration fold vector when the
# plan item says the selector declares it. The selected columns are read from the Methods N4ME state of the fitted
# selector step in the exported model (n4m_estimator_import, n4m_selected_indices). nirs4all_transform() returns the
# held-out spectra the selector emits and nirs4all_predict() the terminal predictions. The exported model must
# reproduce the spectra and the predictions exactly.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript role_selection.R PLAN", call. = FALSE)
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
if (!nzchar(sdk_source) || !nzchar(native_path)) {
  stop("The R SDK source and Methods library must be given explicitly.", call. = FALSE)
}
pkgload::load_all(sdk_source, export_all = FALSE, quiet = TRUE)
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
plan <- jsonlite::read_json(args[[1L]])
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
  execution_api = paste("nirs4all::nirs4all_run; nirs4all::nirs4all_transform; nirs4all::nirs4all_predict;",
                        "nirs4all::nirs4all_export; n4m::n4m_estimator_import; n4m::n4m_selected_indices"),
  language_version = as.character(getRversion()), platform = R.version$platform,
  n4m_r_version = version_of("n4m"), native_version = n4m::n4m_version(),
  loaded_libn4m = mapped, native_sha256 = digest::digest(file = mapped, algo = "sha256"),
  methods_binding_linkage = "dynamic")

raw_sha256 <- function(values, size = 8L) {
  digest::digest(writeBin(as.double(values), raw(), size = size, endian = "little"),
                 algo = "sha256", serialize = FALSE)
}
partition <- function(part) {
  rows <- part$x
  ids <- vapply(part$sample_ids, identity, character(1))
  if (!length(ids) || anyDuplicated(ids) || length(rows) != length(ids) ||
      any(lengths(rows) != length(rows[[1L]]))) {
    stop("Expected one dense row per unique sample ID.", call. = FALSE)
  }
  values <- unlist(rows, use.names = FALSE)
  if (length(values) != length(ids) * length(rows[[1L]]) || !is.numeric(values) ||
      any(!is.finite(values))) {
    stop("Expected finite binary64 spectra.", call. = FALSE)
  }
  x <- matrix(values, nrow = length(ids), byrow = TRUE)
  storage.mode(x) <- "double"
  list(ids = ids, x = x, y = unlist(part$y, use.names = FALSE))
}
decimal <- function(values) sprintf("%.17g", values)
selected_order <- function(step) {
  list(order = as.integer(n4m::n4m_selected_indices(n4m::n4m_estimator_import(step$n4me))) - 1L,
       state_sha256 = digest::digest(step$n4me, algo = "sha256", serialize = FALSE),
       method_id = step$method_id)
}

measure <- function(item) {
  data <- jsonlite::read_json(item$dataset)
  fit <- partition(data$fit)
  evaluate <- partition(data$evaluate)
  if (!is.numeric(fit$y) || !all(is.finite(fit$y)) || length(fit$y) != length(fit$ids)) {
    stop("Expected one finite calibration target per sample.", call. = FALSE)
  }
  fit_inputs <- list()
  if (isTRUE(item$fold_ids)) {
    folds <- unlist(data$fit$fold_ids, use.names = FALSE)
    if (length(folds) != length(fit$ids)) stop("Expected one fold ID per calibration row.", call. = FALSE)
    fit_inputs$fold_ids <- as.integer(folds)
  }
  recipe <- jsonlite::read_json(item$recipe)$pipeline
  if (length(fit_inputs)) recipe[[1L]]$fit_inputs <- list(fold_ids = list(metadata = "fold_ids"))
  exported <- tempfile(fileext = ".n4a")
  on.exit(unlink(exported), add = TRUE)
  query <- list(X = evaluate$x, sample_ids = evaluate$ids)
  started <- proc.time()[["elapsed"]]
  fitted <- fit_recipe(recipe, fit$x, fit$y, fit$ids,
                       operands = if (length(fit_inputs)) list(metadata = list(
                         fold_ids = stats::setNames(as.list(fit_inputs$fold_ids), fit$ids))))
  nirs4all::nirs4all_export(fitted, exported)
  steps <- fitted_steps(exported)
  selection <- selected_order(steps[[1L]])
  prediction <- as.matrix(nirs4all::nirs4all_predict(fitted, query)$y_pred)
  output <- unname(nirs4all::nirs4all_transform(fitted, query)[[1L]]$values)
  elapsed_ms <- 1000 * (proc.time()[["elapsed"]] - started)
  exact <- identical(as.matrix(nirs4all::nirs4all_predict(exported, query)$y_pred), prediction) &&
    identical(unname(nirs4all::nirs4all_transform(exported, query)[[1L]]$values), output)
  widths <- c(ncol(fit$x), ncol(output), 1L)
  columns <- sort(selection$order)
  if (!identical(dim(output), c(nrow(evaluate$x), length(columns))) || !all(is.finite(output)) ||
      !identical(dim(prediction), c(nrow(evaluate$x), 1L))) {
    stop("Expected finite held-out spectra on the selected columns and one prediction per row.", call. = FALSE)
  }
  fingerprint <- list(x_train = raw_sha256(t(fit$x)), y_train = raw_sha256(fit$y), x_eval = raw_sha256(t(evaluate$x)))
  shapes <- list(x_train = dim(fit$x), y_train = c(length(fit$ids), 1L), x_eval = dim(evaluate$x))
  if (length(fit_inputs)) {
    fingerprint$fold_ids <- raw_sha256(fit_inputs$fold_ids)
    shapes$fold_ids <- I(length(fit_inputs$fold_ids))
  }
  list(
    id = item$id, elapsed_ms = elapsed_ms,
    recipe_sha256 = digest::digest(file = item$recipe, algo = "sha256"),
    effective_input_raw_f64le_sha256 = fingerprint, effective_input_shapes = shapes,
    fit_inputs_passed = I(as.character(names(fit_inputs))),
    steps = lapply(seq_along(steps), function(k) list(
      method_id = steps[[k]]$method_id, role = steps[[k]]$role,
      n_features_in = widths[[k]], n_features_out = widths[[k + 1L]])),
    selection_order = I(selection$order), selector_state_sha256 = selection$state_sha256,
    selector_method_id = selection$method_id,
    fitted_envelope_sha256 = digest::digest(file = exported, algo = "sha256"),
    fitted_state_replay_exact = exact,
    terminal_prediction_raw_f64le_sha256 = raw_sha256(t(prediction)),
    sample_ids = as.list(evaluate$ids), shape = dim(output),
    values = decimal(t(output)), prediction = decimal(t(prediction)))
}

results <- lapply(plan, function(item) {
  if (!isTRUE(item$record_refusal)) return(measure(item))
  tryCatch(measure(item), error = function(error) list(id = item$id, refusal = conditionMessage(error)))
})
if (!identical(mapped_libraries(), mapped)) {
  stop("Another Methods library was mapped during the run.", call. = FALSE)
}
cat(jsonlite::toJSON(list(runtime = runtime, results = results), auto_unbox = TRUE,
                     null = "null"), "\n")
