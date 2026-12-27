# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Fit archived spectral role recipes through the nirs4all R SDK and return the
# held-out spectra after the tested transform, or predictions for a regression plan.
#
# nirs4all_run() reads the steps of each recipe file and fits them on the calibration rows. nirs4all_transform()
# returns the spectra entering the terminal learner. The model is then exported, and the exported file must
# reproduce those spectra exactly.
#
# A plan item with `axis_profile` is refused: the R SDK gives the coordinates of the transformed columns, but it does
# not state which fitted step verified the held-out axis and unit.
#
# A plan item with `positional_profile` compares the held-out rows of a width-changing transform or of component
# scores: the output has the width of the rows after the transformer step (`n_features_out`) and no axis, and
# the driver labels nothing.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript role_transform.R PLAN", call. = FALSE)
sdk_source <- Sys.getenv("N4M_QUALIFICATION_R_SDK_SOURCE")
native_path <- Sys.getenv("N4M_QUALIFICATION_R_NATIVE_LIBRARY")
if (!nzchar(sdk_source) || !nzchar(native_path)) {
  stop("The R SDK source and Methods library must be given explicitly.", call. = FALSE)
}
pkgload::load_all(sdk_source, export_all = FALSE, quiet = TRUE)
source(file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "sdk_fit.R"))
plan <- jsonlite::read_json(args[[1L]])
prediction_only <- all(vapply(plan, function(item) identical(item$operation, "predict"), logical(1)))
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
  execution_api = if (prediction_only) "nirs4all::nirs4all_run / nirs4all::nirs4all_predict" else
    "nirs4all::nirs4all_run; nirs4all::nirs4all_transform",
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
# Whether the fitted state of a Methods role holds training rows, which its export must allow.
methods_manifest <- jsonlite::parse_json(n4m::n4m_manifest_json())$methods
retains_rows <- function(class) "retains_training_rows" %in% unlist(Filter(
  function(method) paste0("n4m:", method$method_id) == class, methods_manifest)[[1L]]$capabilities)
# The fit inputs of a step in the recipe language, and the operands of the dataset that they name.
step_inputs <- function(inputs, ids, features, paired) {
  sources <- list(
    blocks = inputs$blocks,
    feature_groups = if (!is.null(inputs$feature_groups))
      list(features = stats::setNames(as.list(inputs$feature_groups), features)),
    sample_weight = if (!is.null(inputs$sample_weight)) list(metadata = "sample_weight"),
    target_domain = if (!is.null(inputs$X_target)) "reference")
  domain <- if (!is.null(inputs$X_target)) list(domains = list(reference = list(
    mode = if (paired) "paired" else "independent", feature_ids = features,
    rows = stats::setNames(lapply(seq_len(nrow(inputs$X_target)), function(i) inputs$X_target[i, ]),
                           if (paired) ids else sprintf("target:%d", seq_len(nrow(inputs$X_target)))))))
  unmapped <- setdiff(names(inputs), c("blocks", "feature_groups", "sample_weight", "X_target"))
  if (length(unmapped)) stop("Unmapped fit inputs: ", toString(unmapped), call. = FALSE)
  list(step = Filter(Negate(is.null), sources), operands = c(domain,
       if (!is.null(inputs$sample_weight)) list(metadata = list(
         sample_weight = stats::setNames(as.list(inputs$sample_weight), ids)))))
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
  if (isTRUE(item$axis_profile))
    stop("The R SDK does not state which fitted step verified the held-out axis.", call. = FALSE)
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
  features <- sprintf("x%d", seq_len(ncol(fit$x)))
  X <- structure(fit$x, dimnames = list(NULL, features))
  query <- structure(evaluate$x, dimnames = list(NULL, features))
  recipe <- jsonlite::read_json(item$recipe)$pipeline
  inputs <- step_inputs(fit_inputs, fit$ids, features, isTRUE(item$paired_target))
  if (length(inputs$step)) recipe[[1L]]$fit_inputs <- inputs$step
  if (prediction_only && retains_rows(recipe[[1L]]$class)) recipe[[1L]]$allow_training_rows_in_artifact <- TRUE
  started <- microbenchmark::get_nanotime()
  fitted <- fit_recipe(recipe, X, target, fit$ids, operands = inputs$operands)
  fitted_ms <- (microbenchmark::get_nanotime() - started) / 1e6
  started <- microbenchmark::get_nanotime()
  prediction <- nirs4all::nirs4all_predict(fitted, query, evaluate$ids)
  elapsed_ms <- fitted_ms + (microbenchmark::get_nanotime() - started) / 1e6
  exported <- tempfile(fileext = ".n4a")
  on.exit(unlink(exported), add = TRUE)
  nirs4all::nirs4all_export(fitted, exported)
  steps <- fitted_steps(exported)
  rows_after <- function(model, step = NULL) unname(nirs4all::nirs4all_transform(
    model, list(X = query, sample_ids = evaluate$ids), step)[[1L]]$values)
  widths <- c(ncol(fit$x), vapply(steps[-length(steps)], function(step) ncol(rows_after(fitted, step$node)), 1L),
              target_count)
  predicted <- as.matrix(prediction$y_pred)
  if (!identical(dim(predicted), c(length(evaluate$ids), target_count)) || !all(is.finite(predicted))) {
    stop("Expected one finite held-out prediction per sample and target.", call. = FALSE)
  }
  output <- predicted
  exact <- identical(nirs4all::nirs4all_predict(exported, query, evaluate$ids)$y_pred, prediction$y_pred)
  if (!prediction_only) {
    started <- microbenchmark::get_nanotime()
    output <- rows_after(fitted)
    elapsed_ms <- fitted_ms + (microbenchmark::get_nanotime() - started) / 1e6
    width <- ncol(evaluate$x)
    if (isTRUE(item$positional_profile)) {
      if (length(steps) != 2L || steps[[1L]]$role != "transformer" || steps[[2L]]$role != "regressor")
        stop("The positional profile requires one transformer before the terminal learner.", call. = FALSE)
      width <- widths[[2L]]
    }
    if (!identical(dim(output), c(nrow(evaluate$x), width)) || !all(is.finite(output))) {
      stop(if (isTRUE(item$positional_profile)) "Expected finite held-out rows of the width of the transformer output." else
        "Expected finite same-axis held-out spectra.", call. = FALSE)
    }
    exact <- exact && identical(rows_after(exported), output)
  }
  inputs <- list(
    effective_input_raw_f64le_sha256 = list(
      x_train = raw_sha256(t(fit$x)), y_train = raw_sha256(fit$y),
      x_eval = raw_sha256(t(evaluate$x))),
    effective_input_shapes = list(x_train = dim(fit$x), y_train = c(length(fit$ids), target_count),
                                  x_eval = dim(evaluate$x)))
  c(list(id = item$id), inputs, list(
    elapsed_ms = elapsed_ms,
    sdk_recipe_sha256 = digest::digest(file = item$recipe, algo = "sha256"),
    fit_input_raw_f64le_sha256 = lapply(fit_inputs, function(input) raw_sha256(if (is.matrix(input)) t(input) else input)),
    steps = lapply(seq_along(steps), function(k) list(
      method_id = steps[[k]]$method_id, role = steps[[k]]$role,
      n_features_in = widths[[k]], n_features_out = widths[[k + 1L]])),
    fitted_envelope_sha256 = digest::digest(file = exported, algo = "sha256"),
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
