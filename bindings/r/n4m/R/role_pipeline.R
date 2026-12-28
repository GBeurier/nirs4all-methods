# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

# Native role pipelines (ABI 2.14): a trained linear recipe of catalog
# estimators. Recipe validation, fit-input routing, the feature-name check and
# the per-step N4ME states are native (n4m_role_pipeline_*); this file only
# converts R objects, strictly (no recycling, the same conversions as the
# estimators), and keeps the class label table (shared label contract).

.n4m_role_names <- c(`1` = "transformer", `2` = "regressor", `4` = "classifier",
                     `8` = "selector", `16` = "sample_filter")

# list(method_id, params) from "id", "n4m:id", list(method_id =, params =) or
# list(class = "n4m:id", params =) (the recipe tokens of the v8 envelopes).
.n4m_role_step <- function(step) {
  if (is.character(step) && length(step) == 1L) {
    return(list(method_id = sub("^n4m:", "", step), params = list()))
  }
  if (!is.list(step)) stop("a role pipeline step is a method id or a list", call. = FALSE)
  id <- if (!is.null(step$method_id)) step$method_id else step$class
  if (!is.character(id) || length(id) != 1L) {
    stop("a role pipeline step needs one method id", call. = FALSE)
  }
  params <- if (is.null(step$params)) list() else as.list(step$params)
  id <- sub("^n4m:", "", id)
  if (length(params) && id %in% names(.n4m_method_constructors)) {
    .n4m_check_keys(names(params), names(formals(n4m_constructor(id))), "unknown parameter")
  }
  list(method_id = id, params = params[!vapply(params, is.null, logical(1))])
}

.n4m_role_ids <- function(steps) vapply(steps, `[[`, "", "method_id")
.n4m_role_params <- function(steps) lapply(steps, `[[`, "params")

# Numeric matrix and its column names (NULL: positional).
.n4m_role_x <- function(X) {
  names <- colnames(X)
  if (is.data.frame(X)) {
    if (!all(vapply(X, is.numeric, logical(1)))) stop("X columns must be numeric", call. = FALSE)
    X <- as.matrix(X)
  }
  if (!is.matrix(X) || !is.numeric(X)) stop("X must be a numeric matrix or data frame", call. = FALSE)
  storage.mode(X) <- "double"
  dimnames(X) <- NULL
  list(X = X, names = if (is.null(names)) NULL else as.character(names))
}

# Responses: a numeric vector with one value per row, or a matrix with one row
# per row of X. Anything else is refused (R would otherwise recycle it).
.n4m_role_y <- function(y, n) {
  if (is.matrix(y) && is.numeric(y)) {
    if (nrow(y) != n) stop(sprintf("y has %d rows; X has %d", nrow(y), n), call. = FALSE)
    storage.mode(y) <- "double"
    return(y)
  }
  if (!is.numeric(y) || !is.null(dim(y))) {
    stop("y must be a numeric vector or matrix", call. = FALSE)
  }
  if (length(y) != n) stop(sprintf("y has %d values; X has %d rows", length(y), n), call. = FALSE)
  matrix(as.double(y), ncol = 1L)
}

# Class ids for the core and the label table (NULL for integer labels).
# Strings sort in C-locale order, as the other bindings do.
.n4m_role_labels <- function(y, n) {
  if (!is.null(dim(y)) || length(y) != n) {
    stop(sprintf("class labels must be a vector of %d values", n), call. = FALSE)
  }
  .n4m_encode_labels(y, function(y) sort(unique(as.character(y)), method = "radix"))
}

# An imported label table (class_names) checked against the shared label
# contract: a non-empty vector (or list of scalars) of unique strings or
# finite numbers, not both. Positions are reported 1-based.
.n4m_label_table <- function(class_names) {
  values <- if (is.factor(class_names)) as.character(class_names) else class_names
  if (length(values) == 0L) stop("class_names must not be empty", call. = FALSE)
  missing <- function(v) if (is.double(v)) is.na(v) & !is.nan(v) else is.na(v)
  if (is.list(values)) {
    for (i in seq_along(values)) {
      v <- values[[i]]
      if (is.null(v) || (length(v) == 1L && missing(v))) {
        stop(sprintf("class_names has a missing entry at %d", i), call. = FALSE)
      }
      if (length(v) != 1L || !(is.character(v) || is.numeric(v))) {
        stop(sprintf("class_names entries must be strings or numbers; entry %d is %s", i,
                     paste(deparse(v), collapse = "")), call. = FALSE)
      }
    }
    if (length(unique(vapply(values, is.character, logical(1)))) > 1L) {
      stop("class_names mixes strings and numbers", call. = FALSE)
    }
    values <- unlist(values)
  }
  if (!(is.character(values) || is.numeric(values)) || !is.null(dim(values))) {
    stop("class_names entries must be strings or numbers", call. = FALSE)
  }
  if (any(missing(values))) {
    stop(sprintf("class_names has a missing entry at %d", which(missing(values))[1]), call. = FALSE)
  }
  if (is.numeric(values) && !all(is.finite(values))) {
    i <- which(!is.finite(values))[1]
    stop(sprintf("class_names has a non-finite entry at %d: %s", i, values[i]), call. = FALSE)
  }
  if (is.numeric(values) && any(values == floor(values) & abs(values) > 2^53)) {
    v <- values[values == floor(values) & abs(values) > 2^53][1]
    stop(sprintf("numeric class_names must be exactly representable as float64; %s is beyond +-2^53",
                 format(v, scientific = FALSE)), call. = FALSE)
  }
  dup <- anyDuplicated(values)
  if (dup > 0L) stop(sprintf("class_names has duplicate label '%s'", values[dup]), call. = FALSE)
  unname(values)
}

.n4m_role_state <- function(object, pointer, names, levels, y_vector, keep = NULL) {
  object$state <- list2env(list(
    pointer = pointer, release = n4m_version(),
    # Training keep mask of the fit (a fit fact): NULL for an imported pipeline.
    keep = keep,
    # Kept so saveRDS()/readRDS() rehydrate without refitting (a local
    # checkpoint; n4m_role_pipeline_export() refuses training rows by default).
    n4me = .Call("r_n4m_role_pipeline_export", pointer, TRUE, PACKAGE = "n4m"),
    feature_names = names, levels = levels, y_vector = y_vector,
    info = .Call("r_n4m_role_pipeline_info", pointer, PACKAGE = "n4m")))
  object
}

# The steps with the former defaults that states of release 1.10 hold for unset parameters.
.n4m_role_former_defaults <- function(object) {
  index <- object$state$info$steps$state_index
  for (i in which(index >= 0L)) {
    step <- object$steps[[i]]
    # A refused state says to fit again: its step then takes the present defaults.
    used <- tryCatch(n4m_estimator_import(object$state$n4me[[index[i] + 1L]]),
                     error = function(e) NULL)
    if (is.null(used) || used$method_id != step$method_id) next
    default <- .Call("r_n4m_method_info", step$method_id, step$params, PACKAGE = "n4m")$params
    former <- !(names(default) %in% names(step$params)) & !mapply(identical, used$params, default)
    object$steps[[i]]$params <- c(step$params, used$params[former])
  }
  object$steps
}

.n4m_role_pointer <- function(object) {
  state <- object$state
  if (is.null(state)) stop("n4m role pipeline is not fitted", call. = FALSE)
  if (!isTRUE(.Call("r_n4m_estimator_alive", state$pointer, PACKAGE = "n4m"))) {
    state$pointer <- .Call("r_n4m_role_pipeline_import", .n4m_role_ids(object$steps),
                           .n4m_role_params(object$steps), state$n4me, state$feature_names,
                           PACKAGE = "n4m")
  }
  state$pointer
}

.n4m_role_classifier <- function(object) {
  roles <- object$state$info$steps$role
  roles[length(roles)] == 4L
}

.n4m_role_op <- function(object, newdata, kind, external_parameter = NULL) {
  x <- .n4m_role_x(newdata)
  inputs <- .n4m_fit_inputs(x$X, list(external_parameter = external_parameter))
  .Call("r_n4m_role_pipeline_op", .n4m_role_pointer(object), x$X, x$names, kind, inputs,
        PACKAGE = "n4m")
}

#' Native role pipelines
#'
#' \code{n4m_role_pipeline()} builds a trained linear recipe of catalog
#' estimators: sample filters (training rows only), transformers and selectors,
#' then an optional regressor or classifier. The recipe is validated natively (role
#' order, final step, parameters). \code{n4m_estimator_fit()} fits every step
#' natively: \code{y} holds responses for a final regressor (a vector or a
#' matrix, one row per sample) or class labels for a final classifier; steps
#' that require \code{y} receive every response column (or the class ids),
#' sample filters drop training rows of every row-aligned input, and inputs
#' no step uses are refused. Column names of \code{X} are stored and checked
#' at every later call (a reordered, renamed or missing column is refused);
#' matrices without column names are positional. The fitted state is one N4ME
#' payload per stateful step: \code{n4m_role_pipeline_export()} refuses states
#' that embed training rows unless \code{allow_training_rows = TRUE}, and
#' \code{n4m_role_pipeline_import()} refuses states that contradict the recipe
#' (method, parameters, widths). The same states are read by the Python,
#' JS/WASM and Rust bindings.
#'
#' @param steps A list of steps: method ids (\code{"models.pls.cppls"} or
#'   \code{"n4m:models.pls.cppls"}), \code{list(method_id =, params = list())}
#'   or recipe tokens \code{list(class = "n4m:<id>", params = list())}.
#' @param object A role pipeline.
#' @param X,newdata Numeric matrix or data frame (rows are samples).
#' @param y Responses (regression) or class labels (classification).
#' @param sample_weight,groups,feature_groups,blocks,axis,X_target,fold_ids
#'   Optional fit inputs, routed natively to the steps that declare them.
#' @param external_parameter Optional measured value per row (ABI 2.28; the
#'   external d of EPO), routed to the steps that declare it: at fit one per
#'   row of \code{X}; at \code{n4m_estimator_transform()} one per new row.
#'   Regression-mode EPO applies the same fitted projection in either case,
#'   so prediction takes no row inputs.
#' @param draws Optional recorded random draws (ABI 2.29): a list of numeric
#'   vectors, one record per random call, routed to the one step that
#'   declares the \code{draws} input (the core refuses draws reaching more
#'   than one step).
#' @param type For a final classifier: \code{"class"}, \code{"prob"} or
#'   \code{"decision"}.
#' @param allow_training_rows Export states that embed training rows.
#' @param states List of N4ME raw vectors, one per stateful step (or the list
#'   returned by \code{n4m_role_pipeline_export()}).
#' @param feature_names Optional input column names of the imported pipeline.
#' @param class_names Optional label table of an imported classifier (index =
#'   class id): a non-empty vector, or list of scalars, of unique strings or
#'   finite numbers with an entry for every class id of the fitted state.
#' @param x A role pipeline to print.
#' @param ... Unused.
#' @details A recipe may also hold sample filters only (a retention recipe,
#'   ABI 2.27): its fit keeps no state and it has no predict-time operation.
#'   \code{n4m_role_pipeline_fit_keep_mask()} returns the training keep mask of
#'   the fit, one logical per row of \code{X} (\code{TRUE} when every sample
#'   filter kept the row); it is recorded at fit and refused for an imported
#'   pipeline. Hosts map it to their own sample identifiers.
#'
#'   \code{n4m_role_pipeline_input_affine()} returns the fitted raw-input
#'   affine map as a list with a coefficient matrix and an intercept vector.
#'   The native pipeline refuses a recipe with a non-affine predictive step.
#' @return \code{n4m_role_pipeline()} an unfitted pipeline;
#'   \code{n4m_estimator_fit()} and \code{n4m_role_pipeline_import()} a fitted
#'   one; \code{predict()} and \code{n4m_estimator_transform()} numeric results
#'   (class labels for \code{type = "class"}); \code{n4m_role_pipeline_export()}
#'   a list of \code{list(method_id, n4me, contains_training_rows)};
#'   \code{n4m_role_pipeline_steps()} a data frame describing each step,
#'   with the native step traits \code{affine} (exact-affine at predict time)
#'   and \code{column_aligned} (output column j is the spectral position of
#'   input column j; also \code{TRUE} for a sample filter and \code{FALSE}
#'   for the terminal step); \code{n4m_role_pipeline_fit_result()} the
#'   named fit-result entries of one step, as \code{n4m_fit_result()} returns
#'   them for that step's estimator (for example the spectral coordinates of a
#'   resampler), or \code{NULL} for a step without state or a method that
#'   publishes none. Only that step's state is read, in native memory; a step
#'   whose state embeds training rows is refused.
#' @name n4m_role_pipeline
NULL

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline <- function(steps) {
  if (!is.list(steps) && !is.character(steps)) stop("steps must be a list", call. = FALSE)
  steps <- lapply(steps, .n4m_role_step)
  .Call("r_n4m_role_pipeline_validate", .n4m_role_ids(steps), .n4m_role_params(steps),
        PACKAGE = "n4m")
  structure(list(steps = steps, state = NULL), class = "n4m_role_pipeline")
}

#' @rdname n4m_role_pipeline
#' @export
n4m_estimator_fit.n4m_role_pipeline <- function(object, X, y = NULL, sample_weight = NULL,
                                                groups = NULL, feature_groups = NULL,
                                                blocks = NULL, axis = NULL, X_target = NULL,
                                                fold_ids = NULL, external_parameter = NULL,
                                                draws = NULL, ...) {
  if (...length()) stop("unexpected fit input", call. = FALSE)
  # An object that readRDS() read from an earlier release.
  if (!is.null(object$state) && !identical(object$state$release, n4m_version())) {
    object$steps <- .n4m_role_former_defaults(object)
  }
  x <- .n4m_role_x(X)
  n <- nrow(x$X)
  labels <- NULL
  levels <- NULL
  y_matrix <- NULL
  if (!is.null(y) && .n4m_role_final_classifier(object$steps)) {
    encoded <- .n4m_role_labels(y, n)
    labels <- encoded$ids
    levels <- encoded$levels
  } else if (!is.null(y)) {
    y_matrix <- .n4m_role_y(y, n)
  }
  # The same strict conversions as the estimators: a matrix or array where a
  # vector is expected is refused, never flattened into another length.
  inputs <- .n4m_fit_inputs(x$X, list(
    labels = labels, sample_weight = sample_weight, groups = groups,
    feature_groups = feature_groups, blocks = blocks, axis = axis,
    X_target = if (is.null(X_target)) NULL else .n4m_role_x(X_target)$X, fold_ids = fold_ids,
    external_parameter = external_parameter, draws = draws))
  pointer <- .Call("r_n4m_role_pipeline_fit", .n4m_role_ids(object$steps),
                   .n4m_role_params(object$steps), x$X, y_matrix, inputs, x$names,
                   PACKAGE = "n4m")
  keep <- .Call("r_n4m_role_pipeline_fit_keep_mask", pointer, n, PACKAGE = "n4m")
  .n4m_role_state(object, pointer, x$names, levels, !is.null(y) && is.null(dim(y)), keep)
}

# TRUE when the final step plays the classifier role (as the core decides it).
.n4m_role_final_classifier <- function(steps) {
  roles <- .n4m_method_roles[[steps[[length(steps)]]$method_id]]
  "classifier" %in% roles && !("regressor" %in% roles)
}

#' @rdname n4m_role_pipeline
#' @export
predict.n4m_role_pipeline <- function(object, newdata, type = c("class", "prob", "decision"),
                                      ...) {
  if (...length()) .n4m_check_dots("unexpected prediction input", "type", ...)
  .n4m_role_pointer(object)
  if (!.n4m_role_classifier(object)) {
    out <- .n4m_role_op(object, newdata, 0L)
    return(if (isTRUE(object$state$y_vector) && ncol(out) == 1L) out[, 1L] else out)
  }
  type <- match.arg(type)
  if (type == "class") {
    labels <- .n4m_role_op(object, newdata, 4L)
    return(.n4m_label_values(labels, object$state$levels))
  }
  out <- .n4m_role_op(object, newdata, if (type == "prob") 3L else 2L)
  classes <- object$state$info$classes
  colnames(out) <- .n4m_label_text(
    if (is.null(object$state$levels)) classes else object$state$levels[classes + 1])
  out
}

#' @rdname n4m_role_pipeline
#' @export
n4m_estimator_transform.n4m_role_pipeline <- function(object, X, external_parameter = NULL, ...) {
  if (...length()) .n4m_check_dots("unexpected transform input", "external_parameter", ...)
  .n4m_role_op(object, X, 1L, external_parameter)
}

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline_input_affine <- function(object) {
  .Call("r_n4m_role_pipeline_input_affine", .n4m_role_pointer(object), PACKAGE = "n4m")
}

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline_fit_keep_mask <- function(object) {
  if (is.null(object$state)) stop("n4m role pipeline is not fitted", call. = FALSE)
  keep <- object$state$keep
  if (is.null(keep)) {
    stop("the training keep mask is recorded by fit; a pipeline imported from states has none",
         call. = FALSE)
  }
  keep
}

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline_export <- function(object, allow_training_rows = FALSE) {
  if (!is.logical(allow_training_rows) || length(allow_training_rows) != 1L ||
      is.na(allow_training_rows)) {
    stop("allow_training_rows must be TRUE or FALSE", call. = FALSE)
  }
  states <- .Call("r_n4m_role_pipeline_export", .n4m_role_pointer(object),
                  allow_training_rows, PACKAGE = "n4m")
  steps <- object$state$info$steps
  stateful <- which(steps$state_index >= 0L)
  Map(function(bytes, k) list(method_id = steps$method_id[k], n4me = bytes,
                              contains_training_rows = steps$contains_training_rows[k]),
      states, stateful)
}

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline_import <- function(steps, states, feature_names = NULL, class_names = NULL) {
  object <- n4m_role_pipeline(steps)
  payloads <- lapply(states, function(s) if (is.raw(s)) s else s$n4me)
  names <- if (is.null(feature_names)) NULL else as.character(feature_names)
  pointer <- .Call("r_n4m_role_pipeline_import", .n4m_role_ids(object$steps),
                   .n4m_role_params(object$steps), payloads, names, PACKAGE = "n4m")
  levels <- if (!is.null(class_names)) .n4m_label_table(class_names)
  object <- .n4m_role_state(object, pointer, names, levels, FALSE)
  object$steps <- .n4m_role_former_defaults(object)
  if (!is.null(levels)) {
    if (!.n4m_role_classifier(object)) {
      stop("class_names are given but the final step is not a classifier", call. = FALSE)
    }
    ids <- object$state$info$classes
    outside <- ids[ids < 0 | ids >= length(levels)]
    if (length(outside) > 0L) {
      stop(sprintf("class id %s has no entry in class_names (%d entries)",
                   format(outside[1], scientific = FALSE), length(levels)), call. = FALSE)
    }
  }
  # N4ME does not record the caller's target shape: one output is a vector.
  widths <- object$state$info$steps$n_features_out
  object$state$y_vector <- widths[length(widths)] == 1
  object
}

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline_steps <- function(object) {
  .n4m_role_pointer(object)
  steps <- object$state$info$steps
  data.frame(method_id = steps$method_id,
             role = unname(.n4m_role_names[as.character(steps$role)]),
             state_index = steps$state_index,
             contains_training_rows = steps$contains_training_rows,
             n_features_in = steps$n_features_in, n_features_out = steps$n_features_out,
             affine = steps$affine, column_aligned = steps$column_aligned,
             stringsAsFactors = FALSE)
}

#' @rdname n4m_role_pipeline
#' @param step Index (1-based) of a pipeline step.
#' @export
n4m_role_pipeline_fit_result <- function(object, step) {
  pointer <- .n4m_role_pointer(object)
  n <- length(object$state$info$steps$method_id)
  if (!is.numeric(step) || length(step) != 1L || is.na(step) || step != floor(step) ||
      step < 1L || step > n) {
    stop("step must be the index of one pipeline step", call. = FALSE)
  }
  .Call("r_n4m_role_pipeline_step_fit_result", pointer, as.integer(step) - 1L, PACKAGE = "n4m")
}

#' @rdname n4m_role_pipeline
#' @export
n4m_role_pipeline_info <- function(object) {
  .n4m_role_pointer(object)
  state <- object$state
  classes <- if (.n4m_role_classifier(object)) {
    ids <- state$info$classes
    if (is.null(state$levels)) ids else state$levels[ids + 1]
  }
  list(n_features = as.integer(state$info$n_features),
       feature_names = state$feature_names,
       classes = classes,
       label_names = state$levels,
       steps = n4m_role_pipeline_steps(object))
}

#' @rdname n4m_role_pipeline
#' @export
n4m_classes.n4m_role_pipeline <- function(object) n4m_role_pipeline_info(object)$classes

#' @rdname n4m_role_pipeline
#' @export
print.n4m_role_pipeline <- function(x, ...) {
  state <- if (is.null(x$state)) "unfitted" else "fitted"
  cat("<n4m role pipeline (", state, "): ", paste(.n4m_role_ids(x$steps), collapse = " -> "),
      ">\n", sep = "")
  invisible(x)
}
