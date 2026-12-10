# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Fit archived spectral role recipes through the nirs4all R SDK and return the
# held-out spectra after the tested transform, or predictions for a regression plan.
#
# nirs4all_fit_role_recipe() parses each recipe file and fits it as an n4m role
# pipeline on the calibration rows. nirs4all_preprocess() returns the spectra
# entering the terminal learner. The SDK's trained-pipeline envelope is then
# exported and imported in memory and must reproduce those spectra exactly.
#
# A plan item with `axis_profile` fits through the typed R SDK route instead: the
# archived calibration axis and its declared unit are the `axis` fit input and
# `axis_unit` of nirs4all_fit_role_recipe(). nirs4all_spectral_axis() then checks
# the held-out axis and unit against the fitted n4m states and states the
# coordinates and unit of the nirs4all_preprocess() columns; the driver labels
# nothing itself. The imported envelope must state the same output axis.
#
# A plan item with `positional_profile` compares the held-out rows of a width-changing transform or of component
# scores: the output has the width the owner reports for the transformer step (`n_features_out`) and no axis, and
# the driver labels nothing.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript role_transform.R PLAN", call. = FALSE)
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
if (!nzchar(sdk_source) || !nzchar(native_path)) {
  stop("The R SDK source and Methods library must be given explicitly.", call. = FALSE)
}
pkgload::load_all(sdk_source, export_all = FALSE, quiet = TRUE)
plan <- jsonlite::read_json(args[[1L]])
prediction_only <- all(vapply(plan, function(item) identical(item$operation, "predict"), logical(1)))
if (!prediction_only && !"nirs4all_preprocess" %in% getNamespaceExports("nirs4all")) {
  stop("The R SDK must export nirs4all_preprocess for transform qualification.", call. = FALSE)
}
axis_plan <- any(vapply(plan, function(item) isTRUE(item$axis_profile), logical(1)))
if (axis_plan && (prediction_only || !"nirs4all_spectral_axis" %in% getNamespaceExports("nirs4all"))) {
  stop("Named-axis transforms need an R SDK that exports nirs4all_spectral_axis.", call. = FALSE)
}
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
  execution_api = if (prediction_only) "nirs4all::nirs4all_fit_role_recipe / nirs4all::nirs4all_predict" else
    if (axis_plan) paste("nirs4all::nirs4all_fit_role_recipe(fit_inputs = list(axis), axis_unit);",
                         "nirs4all::nirs4all_preprocess; nirs4all::nirs4all_spectral_axis") else
    "nirs4all::nirs4all_fit_role_recipe; nirs4all::nirs4all_preprocess",
  language_version = as.character(getRversion()), platform = R.version$platform,
  n4m_r_version = version_of("n4m"), native_version = n4m::n4m_version(),
  loaded_libn4m = mapped, native_sha256 = digest::digest(file = mapped, algo = "sha256"),
  methods_binding_linkage = "dynamic")

raw_sha256 <- function(values) {
  digest::digest(writeBin(as.double(values), raw(), size = 8L, endian = "little"),
                 algo = "sha256", serialize = FALSE)
}
partition <- function(part, allow_missing = FALSE) {
  rows <- part$x
  ids <- vapply(part$sample_ids, identity, character(1))
  if (!length(ids) || anyDuplicated(ids) || length(rows) != length(ids) ||
      any(lengths(rows) != length(rows[[1L]]))) {
    stop("Expected one dense row per unique sample ID.", call. = FALSE)
  }
  if (allow_missing) {
    rows <- lapply(rows, function(row) lapply(row, function(value) if (is.null(value)) NaN else value))
  }
  values <- unlist(rows, use.names = FALSE)
  if (length(values) != length(ids) * length(rows[[1L]]) || !is.numeric(values) ||
      any(is.infinite(values)) || (!allow_missing && anyNA(values))) {
    stop("Expected finite binary64 spectra.", call. = FALSE)
  }
  x <- matrix(values, nrow = length(ids), byrow = TRUE)
  storage.mode(x) <- "double"
  list(ids = ids, x = x, y = unlist(part$y, use.names = FALSE))
}
decimal <- function(values) sprintf("%.17g", values)
# The declared axis of one archived partition: one coordinate per column and one unit label.
declared_axis <- function(part, width) {
  values <- unlist(part$axis, use.names = FALSE)
  unit <- part$axis_unit
  if (!is.numeric(values) || length(values) != width || any(!is.finite(values)) ||
      !is.character(unit) || length(unit) != 1L || is.na(unit) || !nzchar(unit)) {
    stop("Expected one finite axis coordinate per column and one declared axis unit.", call. = FALSE)
  }
  list(values = as.double(values), unit = unit)
}

measure <- function(item) {
  data <- jsonlite::read_json(item$dataset)
  allow_missing <- isTRUE(item$allow_missing)
  fit <- partition(data$fit, allow_missing)
  evaluate <- partition(data$evaluate, allow_missing)
  if (isTRUE(item$terminal_row_targets)) {
    if (length(fit$y)) stop("Archived targets must take precedence.", call. = FALSE)
    fit$y <- seq_len(nrow(fit$x)) - 1L
  }
  if (isTRUE(item$binary32_targets)) {
    fit$y <- readBin(writeBin(as.double(fit$y), raw(), size = 4L, endian = "little"),
                     double(), length(fit$y), size = 4L, endian = "little")
  }
  if (!is.numeric(fit$y) || !all(is.finite(fit$y)) || length(fit$y) %% length(fit$ids) != 0L) {
    stop("Expected finite, rectangular calibration targets.", call. = FALSE)
  }
  target_count <- as.integer(length(fit$y) %/% length(fit$ids))
  if (target_count < 1L || (!prediction_only && target_count != 1L)) {
    stop("The transform qualification requires one calibration target per sample.", call. = FALSE)
  }
  target <- if (target_count == 1L) fit$y else matrix(fit$y, nrow = length(fit$ids), byrow = TRUE)
  fit_inputs <- lapply(item$fit_inputs, unlist, use.names = FALSE)
  named <- isTRUE(item$axis_profile)
  if (named) {
    if (length(fit_inputs)) stop("A named-axis transform takes only the axis fit input.", call. = FALSE)
    axes <- list(fit = declared_axis(data$fit, ncol(fit$x)), evaluate = declared_axis(data$evaluate, ncol(evaluate$x)))
  }
  if (!is.null(item$fit_inputs$X_target)) {
    domain <- partition(data$target_domain)
    if (length(intersect(domain$ids, c(fit$ids, evaluate$ids))) || ncol(domain$x) != ncol(fit$x))
      stop("Target-domain inputs must have distinct sample IDs and the same feature width.", call. = FALSE)
    if (isTRUE(item$paired_target)) {
      paired_ids <- vapply(data$target_domain$source_sample_ids, identity, character(1))
      if (anyDuplicated(paired_ids) || !setequal(fit$ids, paired_ids) || length(paired_ids) != nrow(domain$x))
        stop("The paired target domain must name exactly one row for each calibration ID.", call. = FALSE)
      fit_inputs$X_target <- domain$x[match(fit$ids, paired_ids), , drop = FALSE]
    } else {
      fit_inputs$X_target <- domain$x
    }
  }
  started <- microbenchmark::get_nanotime()
  fitted <- if (named)
    nirs4all::nirs4all_fit_role_recipe(item$recipe, fit$x, target, fit_inputs = list(axis = axes$fit$values),
                                       axis_unit = axes$fit$unit) else if (length(fit_inputs))
    nirs4all::nirs4all_fit_role_recipe(item$recipe, fit$x, target, fit_inputs = fit_inputs) else
    nirs4all::nirs4all_fit_role_recipe(item$recipe, fit$x, target)
  fitted_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  steps <- n4m::n4m_role_pipeline_steps(fitted$role_pipeline)
  started <- microbenchmark::get_nanotime()
  prediction <- nirs4all::nirs4all_predict(fitted, evaluate$x)
  elapsed_ms <- fitted_ms + (microbenchmark::get_nanotime() - started) / 1e6
  envelope <- nirs4all::nirs4all_export_trained_pipeline(fitted, allow_training_rows = prediction_only)
  restored <- nirs4all::nirs4all_import_trained_pipeline(envelope)
  predicted <- as.matrix(prediction)
  if (!identical(dim(predicted), c(length(evaluate$ids), target_count)) || !all(is.finite(predicted))) {
    stop("Expected one finite held-out prediction per sample and target.", call. = FALSE)
  }
  output <- predicted
  exact <- identical(nirs4all::nirs4all_predict(restored, evaluate$x), prediction)
  if (!prediction_only) {
    started <- microbenchmark::get_nanotime()
    output <- nirs4all::nirs4all_preprocess(fitted, evaluate$x)
    elapsed_ms <- fitted_ms + (microbenchmark::get_nanotime() - started) / 1e6
    width <- ncol(evaluate$x)
    if (isTRUE(item$positional_profile)) {
      if (named || nrow(steps) != 2L || steps$role[[1L]] != "transformer" || steps$role[[2L]] != "regressor")
        stop("The positional profile requires one transformer before the terminal learner.", call. = FALSE)
      width <- as.integer(steps$n_features_out[[1L]])
    }
    if (named) {
      # The held-out rows' declared axis and unit, checked by the owner against the fitted states.
      typed <- nirs4all::nirs4all_spectral_axis(fitted, axes$evaluate$values, axes$evaluate$unit)
      if (is.null(typed$output)) stop("n4m defines no coordinates for the transformed spectra.", call. = FALSE)
      width <- typed$width
      if (length(typed$output$values) != width) stop("The stated axis differs from the output width.", call. = FALSE)
      replayed <- nirs4all::nirs4all_spectral_axis(restored, axes$evaluate$values, axes$evaluate$unit)
      exact <- exact && identical(replayed$output, typed$output) && identical(replayed$steps, typed$steps)
    }
    if (!identical(dim(output), c(nrow(evaluate$x), width)) || !all(is.finite(output))) {
      stop(if (named) "Expected finite held-out spectra on the stated axis." else
        if (isTRUE(item$positional_profile)) "Expected finite held-out rows of the width the owner states." else
        "Expected finite same-axis held-out spectra.", call. = FALSE)
    }
    exact <- exact && identical(nirs4all::nirs4all_preprocess(restored, evaluate$x), output)
  }
  inputs <- list(
    effective_input_raw_f64le_sha256 = list(
      x_train = raw_sha256(t(fit$x)), y_train = raw_sha256(fit$y),
      x_eval = raw_sha256(t(evaluate$x))),
    effective_input_shapes = list(x_train = dim(fit$x), y_train = c(length(fit$ids), target_count),
                                  x_eval = dim(evaluate$x)))
  stated <- NULL
  if (named) {
    inputs$effective_input_raw_f64le_sha256$axis <- raw_sha256(axes$fit$values)
    inputs$effective_input_shapes$axis <- I(length(axes$fit$values))
    stated <- list(
      axis = decimal(typed$output$values), axis_unit = typed$output$unit,
      axis_unit_basis = I(typed$unit_basis), axis_defined_by = typed$defined_by,
      axis_steps = lapply(seq_len(nrow(typed$steps)), function(k) list(
        method_id = typed$steps$method_id[k], basis = typed$steps$basis[k],
        fit_axis_verified = typed$steps$fit_axis_verified[k],
        fit_axis_unit = if (is.na(typed$steps$fit_axis_unit[k])) NULL else typed$steps$fit_axis_unit[k])))
  }
  c(list(id = item$id), inputs, stated, list(
    elapsed_ms = elapsed_ms,
    sdk_recipe_sha256 = digest::digest(file = item$recipe, algo = "sha256"),
    fit_input_raw_f64le_sha256 = lapply(fit_inputs, function(input) raw_sha256(if (is.matrix(input)) t(input) else input)),
    steps = lapply(seq_len(nrow(steps)), function(k) list(
      method_id = steps$method_id[k], role = steps$role[k],
      n_features_in = steps$n_features_in[k], n_features_out = steps$n_features_out[k])),
    preprocessing_owner = fitted$preprocessing_owner,
    fitted_envelope_sha256 = digest::digest(as.character(envelope), algo = "sha256",
                                            serialize = FALSE),
    fitted_state_replay_exact = exact,
    terminal_prediction_raw_f64le_sha256 = raw_sha256(t(predicted)),
    sample_ids = as.list(evaluate$ids),
    shape = dim(output),
    values = decimal(t(output))))
}

results <- lapply(plan, function(item) {
  if (!prediction_only && !isTRUE(item$record_refusal)) return(measure(item))
  tryCatch(measure(item), error = function(error) list(id = item$id, refusal = conditionMessage(error)))
})
if (!identical(mapped_libraries(), mapped)) {
  stop("Another Methods library was mapped during the run.", call. = FALSE)
}
cat(jsonlite::toJSON(list(runtime = runtime, results = results), auto_unbox = TRUE,
                     null = "null"), "\n")
