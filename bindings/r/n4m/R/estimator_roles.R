# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

# Generic native estimator roles (ABI 2.13). Each constructor generated in
# estimator_roles_generated.R returns an unfitted specification whose S3
# classes are its role interfaces (n4m_regressor, n4m_transformer, ...).
# Parameters, defaults, required inputs, fitting and the N4ME fitted state
# are native; this file only marshals R objects.

.n4m_role_classes <- c(regressor = "n4m_regressor", classifier = "n4m_classifier",
                       transformer = "n4m_transformer", selector = "n4m_selector",
                       sample_filter = "n4m_sample_filter", splitter = "n4m_splitter",
                       augmenter = "n4m_augmenter", generic = "n4m_procedure")
.n4m_procedure_roles <- c("splitter", "augmenter", "generic")

.n4m_cap_serializable <- 128L  # N4M_CAP_SERIALIZABLE

.n4m_estimator <- function(method_id, roles, params) {
  structure(
    list(method_id = method_id, params = lapply(params, .n4m_formula_text), state = NULL),
    class = c(unname(.n4m_role_classes[roles]),
              if (!any(roles %in% .n4m_procedure_roles)) "n4m_estimator", "n4m_method")
  )
}

.n4m_as_matrix <- function(X, name = "X") {
  if (!is.null(dim(X)) && length(dim(X)) > 2L) {
    stop(name, " must be a matrix; got an array with ", length(dim(X)), " dimensions",
         call. = FALSE)
  }
  X <- as.matrix(X)
  if (!is.numeric(X)) stop(name, " must be numeric", call. = FALSE)
  storage.mode(X) <- "double"
  X
}

# Inputs are matched to the rows (or columns) of X exactly: R recycling and
# reshaping never apply, so a target of the wrong length is an error, not a
# different problem.

# A vector (a one-column matrix is accepted) of exactly `n` entries.
.n4m_vector <- function(v, name, n, what) {
  if (!is.null(dim(v))) {
    if (length(dim(v)) != 2L || ncol(v) != 1L) {
      stop(name, " must be a vector (", what, "); got dimensions ",
           paste(dim(v), collapse = " x "), call. = FALSE)
    }
    v <- v[, 1L]
  }
  if (length(v) != n) {
    stop(sprintf("%s must have length %d (%s); got %d", name, n, what, length(v)),
         call. = FALSE)
  }
  v
}

# Integer-valued numbers (class ids, groups, fold ids, block sizes), within
# int64 (the native type): nothing is truncated or wrapped.
.n4m_integers <- function(v, name) {
  if (is.factor(v)) v <- as.integer(v)
  if (!is.numeric(v) || anyNA(v) || any(!is.finite(v)) || any(v != round(v))) {
    stop(name, " must contain finite integers", call. = FALSE)
  }
  if (any(v < -2^63 | v >= 2^63)) stop(name, " must fit int64", call. = FALSE)
  v
}

# Class ids for the core and the label table they index (the shared label
# contract). Integer labels are the ids (no table) and must fit int64; other
# numbers, and strings (tabled by `string_levels`), become a table whose
# positions are the ids. Missing and non-finite labels are refused.
.n4m_encode_labels <- function(y, string_levels) {
  if (is.factor(y) || is.character(y)) {
    if (anyNA(y)) stop("class labels must not be missing (NA)", call. = FALSE)
    levels <- string_levels(y)
    return(list(ids = match(as.character(y), levels) - 1, levels = levels))
  }
  if (!is.numeric(y)) stop("class labels must be a factor, characters or numbers", call. = FALSE)
  if (any(is.na(y) & !is.nan(y))) stop("class labels must not be missing (NA)", call. = FALSE)
  if (!all(is.finite(y))) stop("class labels must be finite (no NaN or infinity)", call. = FALSE)
  if (all(y == round(y))) {
    if (any(y < -2^63 | y >= 2^63)) stop("class labels must fit int64", call. = FALSE)
    return(list(ids = as.double(y), levels = NULL))
  }
  levels <- sort(unique(as.double(y)))
  list(ids = match(y, levels) - 1, levels = levels)
}

# Predicted labels: a factor over string labels. Numeric labels stay numbers:
# a factor prints them with 15 digits, which merges close fractions.
.n4m_label_values <- function(ids, levels) {
  if (is.null(levels)) ids
  else if (is.character(levels)) factor(levels[ids + 1], levels = levels)
  else levels[ids + 1]
}

# Class labels as column names, with enough digits to keep numbers distinct.
.n4m_label_text <- function(labels) {
  text <- as.character(labels)
  if (is.numeric(labels) && anyDuplicated(text)) text <- formatC(labels, digits = 17, format = "g")
  text
}

# Targets as an n x q double matrix: a vector of length n is one column, a
# matrix must have n rows.
.n4m_targets <- function(y, n) {
  if (is.data.frame(y)) y <- as.matrix(y)
  if (!is.null(dim(y))) {
    if (length(dim(y)) != 2L) {
      stop("y must be a vector or a matrix; got an array with ", length(dim(y)),
           " dimensions", call. = FALSE)
    }
    if (nrow(y) != n || ncol(y) < 1L) {
      stop(sprintf("y must have %d rows (one per row of X); got %d x %d", n, nrow(y),
                   ncol(y)), call. = FALSE)
    }
  } else if (length(y) != n) {
    stop(sprintf("y must have length %d (one per row of X); got %d", n, length(y)),
         call. = FALSE)
  }
  if (!is.numeric(y) && !is.logical(y)) stop("y must be numeric", call. = FALSE)
  matrix(as.double(y), nrow = n)
}

# Recorded random draws (ABI 2.29): a list of numeric records, one per random
# call of the method; the native core checks each record's length and domain.
.n4m_draws <- function(draws) {
  if (!is.list(draws) || is.data.frame(draws)) {
    stop("draws must be a list of numeric vectors, one record per random call",
         call. = FALSE)
  }
  lapply(seq_along(draws), function(k) {
    record <- draws[[k]]
    if (!is.null(dim(record)) || (!is.numeric(record) && !is.logical(record))) {
      stop(sprintf("draws record %d must be a numeric vector", k), call. = FALSE)
    }
    as.double(record)
  })
}

.n4m_check_keys <- function(given, known, what) {
  unknown <- setdiff(given, known)
  if (length(unknown)) {
    stop(what, " '", unknown[[1L]], "', known names: ",
         if (length(known)) paste(known, collapse = ", ") else "none", call. = FALSE)
  }
}

.n4m_check_dots <- function(what, known, ...) {
  given <- ...names()
  if (is.null(given) || any(!nzchar(given))) stop(what, " without a name", call. = FALSE)
  .n4m_check_keys(given, known, what)
}

# Optional fit inputs checked against X; NULL entries are dropped.
.n4m_named <- function(factors, covariates, tables, kernels, precisions = NULL) {
  groups <- list(factors, covariates, tables, kernels, precisions)
  out <- list()
  for (kind in seq_along(groups)) {
    group <- groups[[kind]]
    if (!length(group)) next
    if (!is.list(group) || is.null(names(group)) || anyDuplicated(names(group)))
      stop("expected a named list or data frame with unique names")
    for (name in names(group)) {
      v <- group[[name]]
      rows <- cols <- character()
      if (kind == 1L) {
        if (anyNA(v)) stop("missing level in ", name)
        rows <- if (is.factor(v)) levels(v) else sort(unique(enc2utf8(as.character(v))), method = "radix")
        v <- matrix(as.double(match(as.character(v), rows) - 1L))
      } else {
        # Entries as ainverse() and hinverse() give them, counted from 1.
        if (kind == 5L && is.matrix(v) && !is.null(attr(v, "rowNames")))
          v <- list(attr(v, "rowNames"), cbind(v[, 1L] - 1, v[, 2L] - 1, v[, 3L]))
        if (kind >= 3L && is.list(v) && !is.data.frame(v)) {
          rows <- v[[1L]]
          if (length(v) == 3L) cols <- v[[2L]]
          v <- v[[length(v)]]
        } else if (kind >= 3L && !is.null(rownames(v))) {
          rows <- rownames(v)
          cols <- colnames(v)
        }
        if (!is.numeric(v) || is.factor(v)) stop(name, " must be numeric")
        v <- as.matrix(v)
        storage.mode(v) <- "double"
      }
      out[[length(out) + 1L]] <- list(kind, name, v, as.character(rows), as.character(cols))
    }
  }
  out
}

.n4m_fit_inputs <- function(X, inputs, n = nrow(X)) {
  .n4m_check_keys(names(inputs), c("labels", "sample_weight", "groups", "feature_groups",
                                  "blocks", "axis", "X_target", "fold_ids",
                                  "external_parameter", "draws", "named"), "unknown fit input")
  inputs <- inputs[!vapply(inputs, is.null, logical(1))]
  p <- ncol(X)
  rows <- "one per row of X"
  for (name in intersect(c("labels", "groups", "fold_ids"), names(inputs))) {
    value <- .n4m_vector(inputs[[name]], name, n, rows)
    inputs[[name]] <- if (is.character(value)) value else .n4m_integers(value, name)
  }
  if (!is.null(inputs$sample_weight)) {
    inputs$sample_weight <- as.double(.n4m_vector(inputs$sample_weight, "sample_weight", n, rows))
  }
  if (!is.null(inputs$external_parameter)) {
    inputs$external_parameter <- as.double(
      .n4m_vector(inputs$external_parameter, "external_parameter", n, rows))
  }
  if (!is.null(inputs$draws)) inputs$draws <- .n4m_draws(inputs$draws)
  if (!is.null(inputs$feature_groups)) {
    inputs$feature_groups <- .n4m_integers(
      .n4m_vector(inputs$feature_groups, "feature_groups", p, "one per column of X"),
      "feature_groups")
  }
  if (!is.null(inputs$axis)) {
    inputs$axis <- as.double(.n4m_vector(inputs$axis, "axis", p, "one per column of X"))
  }
  if (!is.null(inputs$blocks)) {
    blocks <- inputs$blocks
    inputs$blocks <- .n4m_integers(.n4m_vector(blocks, "blocks", length(blocks), "block sizes"),
                                   "blocks")
  }
  if (!is.null(inputs$X_target)) inputs$X_target <- .n4m_as_matrix(inputs$X_target, "X_target")
  inputs
}

# The external pointer does not survive saveRDS(); the N4ME bytes do.
.n4m_pointer <- function(object) {
  state <- object$state
  if (is.null(state)) stop("n4m estimator is not fitted", call. = FALSE)
  if (!isTRUE(.Call("r_n4m_estimator_alive", state$pointer, PACKAGE = "n4m"))) {
    if (is.null(state$n4me)) {
      stop("this estimator's state is not serializable; refit it after readRDS()",
           call. = FALSE)
    }
    state$pointer <- .Call("r_n4m_estimator_import", state$n4me, PACKAGE = "n4m")
  }
  state$pointer
}

#' Generic native estimator roles
#'
#' Constructors such as \code{n4m_pls_regression()} or \code{n4m_cppls()}
#' return an unfitted estimator whose classes are its role interfaces:
#' \code{n4m_regressor} (\code{predict}), \code{n4m_classifier}
#' (\code{predict} with \code{type = "class"}, \code{"prob"} or
#' \code{"decision"}, \code{n4m_classes}), \code{n4m_transformer}
#' (\code{n4m_estimator_transform}, and for the column scalers
#' \code{n4m_estimator_inverse_transform}, which returns the input of the
#' transform) and \code{n4m_selector}
#' (\code{n4m_estimator_transform}, \code{n4m_selected_indices}) and
#' \code{n4m_sample_filter} (\code{n4m_sample_mask}, train-only). Fit with
#' \code{n4m_estimator_fit()}. The fitted state is kept
#' as portable N4ME bytes, so \code{saveRDS()}/\code{readRDS()} and the Python
#' and JS/WASM bindings reuse it without refitting.
#'
#' @param object An estimator from one of the generated constructors.
#' @param X Numeric matrix (rows are samples).
#' @param y Numeric response vector (one value per row of \code{X}) or matrix
#'   (one row per row of \code{X}) for regressors; class labels (factor,
#'   character or numeric vector, one per row) for classifiers: integer labels
#'   are the class ids (within int64), strings and other finite numbers become
#'   a label table; missing (NA) and non-finite labels are refused. Nothing is
#'   recycled: another length is an error.
#' @param sample_weight,groups,feature_groups,blocks,axis,X_target,fold_ids,external_parameter,draws
#'   Optional fit inputs; each method declares which ones it requires and the
#'   native core refuses the others. \code{external_parameter} (ABI 2.28) is
#'   one finite measured value per row of \code{X} (the external d of EPO).
#'   \code{draws} (ABI 2.29) is a list of numeric vectors, one record per
#'   random call of a stochastic method in call order, replayed instead of
#'   the method's own seeded draws; the core refuses a record of the wrong
#'   length or domain, a missing record and an unconsumed one.
#'   EPO requires \code{y} in regression mode and uses univariate \code{y}
#'   as d when \code{external_parameter} is absent. Groups mode requires
#'   \code{groups} and can omit \code{y}.
#' @param newdata Numeric matrix of new samples.
#' @param type For classifiers: \code{"class"} (labels), \code{"prob"}
#'   (class probabilities, for methods that define them) or \code{"decision"}
#'   (method-defined class scores).
#' @param allow_training_rows \code{n4m_estimator_export()} refuses a state
#'   that embeds training rows (\code{n4m_contains_training_rows()}, e.g.
#'   kernel PLS, GPR-PLS, LW-PLS) unless this is \code{TRUE}: sharing the
#'   export shares those rows. \code{saveRDS()} keeps them, as a checkpoint of
#'   the in-process object.
#' @param bytes Raw vector produced by \code{n4m_estimator_export()}.
#' @param ... Unused.
#' @return \code{n4m_estimator_fit()} returns the fitted estimator (a failed fit
#'   leaves the object passed in unchanged); \code{predict()} and
#'   \code{n4m_estimator_transform()} return numeric results; \code{n4m_estimator_export()} a raw
#'   vector; \code{n4m_fit_result()} the named diagnostics of the last fit
#'   (\code{NULL} when the method keeps none, including after import; for
#'   example the converted axis of \code{n4m_axis_unit_conversion()});
#'   \code{n4m_estimator_import()} a fitted estimator.
#' @name n4m_estimator_roles
NULL

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_fit <- function(object, X = NULL, y = NULL, ...) {
  # Check names before S3 dispatch would partially match a fit input.
  # The native declaration determines which inputs the selected method uses.
  fit <- if (inherits(object, "n4m_estimator")) {
    n4m_estimator_fit.n4m_estimator
  } else if (inherits(object, "n4m_role_pipeline")) {
    n4m_estimator_fit.n4m_role_pipeline
  }
  if (!is.null(fit)) {
    given <- names(match.call(expand.dots = FALSE)$...)
    .n4m_check_keys(given[nzchar(given)], setdiff(names(formals(fit)), "..."), "unknown fit input")
  }
  UseMethod("n4m_estimator_fit")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_fit.n4m_estimator <- function(object, X = NULL, y = NULL, sample_weight = NULL, groups = NULL,
                                  feature_groups = NULL, blocks = NULL, axis = NULL,
                                  X_target = NULL, fold_ids = NULL,
                                  external_parameter = NULL, draws = NULL, factors = NULL,
                                  covariates = NULL, tables = NULL, kernels = NULL, precisions = NULL, ...) {
  if (...length()) stop("unexpected fit input", call. = FALSE)
  if (!is.null(X)) X <- .n4m_as_matrix(X)
  n <- if (is.null(X)) max(NROW(y), length(sample_weight)) else nrow(X)
  levels <- NULL
  labels <- NULL
  if (inherits(object, "n4m_classifier") && !is.null(y)) {
    # The core works on integer class ids; other labels are encoded here.
    y <- .n4m_vector(y, "class labels", nrow(X), "one per row of X")
    encoded <- .n4m_encode_labels(
      y, function(y) if (is.factor(y)) levels(droplevels(y)) else sort(unique(y)))
    labels <- encoded$ids
    levels <- encoded$levels
    y <- NULL
  }
  y_matrix <- if (is.null(y)) NULL else .n4m_targets(y, n)
  named <- .n4m_named(factors, covariates, tables, kernels, precisions)
  inputs <- .n4m_fit_inputs(X, list(named = named, labels = labels, sample_weight = sample_weight,
                                    groups = groups, feature_groups = feature_groups,
                                    blocks = blocks, axis = axis, X_target = X_target,
                                    fold_ids = fold_ids,
                                    external_parameter = external_parameter,
                                    draws = draws), n)
  params <- object$params[!vapply(object$params, is.null, logical(1))]
  pointer <- .Call("r_n4m_estimator_fit", object$method_id, params, X, y_matrix,
                   inputs, PACKAGE = "n4m")
  caps <- .Call("r_n4m_estimator_info", pointer, PACKAGE = "n4m")$capabilities
  serializable <- bitwAnd(as.integer(caps), .n4m_cap_serializable) != 0
  # The object is replaced only here, after a successful fit: a failed refit
  # leaves the caller's fitted object (state, levels) untouched. The N4ME
  # bytes kept in the object are the saveRDS() checkpoint of this in-process
  # object, so they keep training rows like the object does;
  # n4m_estimator_export() is the explicit, shareable export.
  object$state <- list2env(list(
    pointer = pointer,
    n4me = if (serializable) .Call("r_n4m_estimator_export", pointer, TRUE, PACKAGE = "n4m"),
    # One prediction column comes back as a vector unless y was a one-column
    # matrix (a survival (time, event) response gives one risk column).
    y_vector = !is.null(y) && !identical(ncol(y), 1L),
    levels = levels
  ))
  object
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_query <- function(object, operation, X = NULL, factors = NULL,
                                covariates = NULL, tables = NULL, kernels = NULL, precisions = NULL,
                                classify = NULL, formula = NULL, levels = NULL,
                                sed = FALSE, vcov = FALSE) {
  if (!is.null(classify)) factors[[".classify"]] <- classify
  if (!is.null(formula)) factors[[".formula"]] <- .n4m_formula_text(formula)
  for (name in names(levels)) {
    v <- levels[[name]]
    if (is.numeric(v)) covariates[[name]] <- v else factors[[name]] <- v
  }
  if (!is.null(X)) X <- .n4m_as_matrix(X)
  named <- .n4m_named(factors, covariates, tables, kernels, precisions)
  .Call("r_n4m_estimator_query", .n4m_pointer(object), operation, X,
        list(named = named), PACKAGE = "n4m")
}

predict.n4m_regressor <- function(object, newdata = NULL, ...) {
  if (is.null(newdata)) {
    args <- list(...)
    out <- n4m_estimator_query(object, "predict", ...)
    if (is.null(args$classify)) return(drop(out$mean))
    out$pvals <- data.frame(level = out$levels, predicted.value = drop(out$mean),
                            std.error = drop(out$std_error), status = out$status)
    return(out)
  }
  if (...length()) .n4m_check_dots("unexpected prediction input", character(), ...)
  out <- .Call("r_n4m_estimator_predict", .n4m_pointer(object), .n4m_as_matrix(newdata),
               PACKAGE = "n4m")
  if (isTRUE(object$state$y_vector) && ncol(out) == 1L) out[, 1L] else out
}

#' @rdname n4m_estimator_roles
#' @export
predict.n4m_classifier <- function(object, newdata, type = c("class", "prob", "decision"),
                                   ...) {
  if (...length()) .n4m_check_dots("unexpected prediction input", "type", ...)
  type <- match.arg(type)
  pointer <- .n4m_pointer(object)
  X <- .n4m_as_matrix(newdata)
  if (type == "class") {
    ids <- .Call("r_n4m_estimator_predict_labels", pointer, X, PACKAGE = "n4m")
    return(.n4m_label_values(ids, object$state$levels))
  }
  entry <- if (type == "prob") "r_n4m_estimator_predict_proba" else
    "r_n4m_estimator_decision_function"
  out <- .Call(entry, pointer, X, PACKAGE = "n4m")
  colnames(out) <- .n4m_label_text(n4m_classes(object))
  out
}

#' @rdname n4m_estimator_roles
#' @export
n4m_sample_mask <- function(object, X, y = NULL) UseMethod("n4m_sample_mask")

#' @rdname n4m_estimator_roles
#' @export
n4m_sample_mask.n4m_sample_filter <- function(object, X, y = NULL) {
  X <- .n4m_as_matrix(X)
  y_matrix <- if (is.null(y)) NULL else .n4m_targets(y, nrow(X))
  .Call("r_n4m_estimator_apply_mask", .n4m_pointer(object), X, y_matrix, PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_classes <- function(object) UseMethod("n4m_classes")

#' @rdname n4m_estimator_roles
#' @export
n4m_classes.n4m_classifier <- function(object) {
  ids <- .Call("r_n4m_estimator_classes", .n4m_pointer(object), PACKAGE = "n4m")
  levels <- object$state$levels
  if (is.null(levels)) ids else levels[ids + 1]
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_transform <- function(object, X, ...) UseMethod("n4m_estimator_transform")

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_transform.n4m_transformer <- function(object, X, ...) {
  if (...length()) .n4m_check_dots("unexpected transform input", character(), ...)
  .Call("r_n4m_estimator_transform", .n4m_pointer(object), .n4m_as_matrix(X), PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_inverse_transform <- function(object, X, ...) {
  UseMethod("n4m_estimator_inverse_transform")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_inverse_transform.n4m_transformer <- function(object, X, ...) {
  if (...length()) .n4m_check_dots("unexpected transform input", character(), ...)
  .Call("r_n4m_estimator_inverse_transform", .n4m_pointer(object), .n4m_as_matrix(X),
        PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_transform.n4m_selector <- function(object, X, ...) {
  if (...length()) .n4m_check_dots("unexpected transform input", character(), ...)
  .Call("r_n4m_estimator_transform", .n4m_pointer(object), .n4m_as_matrix(X), PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_selected_indices <- function(object) UseMethod("n4m_selected_indices")

#' @rdname n4m_estimator_roles
#' @export
n4m_selected_indices.n4m_selector <- function(object) {
  .Call("r_n4m_estimator_selected_indices", .n4m_pointer(object), PACKAGE = "n4m") + 1
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_export <- function(object, allow_training_rows = FALSE) {
  if (is.null(object$state)) stop("n4m estimator is not fitted", call. = FALSE)
  if (is.null(object$state$n4me)) {
    stop("this estimator's state is not serializable", call. = FALSE)
  }
  .Call("r_n4m_estimator_export", .n4m_pointer(object), isTRUE(allow_training_rows),
        PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_contains_training_rows <- function(object) {
  .Call("r_n4m_estimator_contains_training_rows", .n4m_pointer(object), PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_output_columns <- function(object, n_columns) {
  params <- object$params[!vapply(object$params, is.null, logical(1))]
  out <- .Call("r_n4m_method_output_columns", object$method_id, params, n_columns, PACKAGE = "n4m")
  form <- c("unknown", "exact", "at_most")[out[1] + 1]
  list(form = form, columns = if (form == "unknown") NULL else out[2])
}

#' @rdname n4m_estimator_roles
#' @export
n4m_fit_result <- function(object) {
  if (is.null(object$state)) stop("n4m estimator is not fitted", call. = FALSE)
  .Call("r_n4m_estimator_fit_result", .n4m_pointer(object), PACKAGE = "n4m")
}

#' @rdname n4m_estimator_roles
#' @export
n4m_estimator_import <- function(bytes) {
  pointer <- .Call("r_n4m_estimator_import", bytes, PACKAGE = "n4m")
  info <- .Call("r_n4m_estimator_info", pointer, PACKAGE = "n4m")
  roles <- .n4m_method_roles[[info$method_id]]
  if (is.null(roles)) stop("no R role mapping for ", info$method_id, call. = FALSE)
  object <- .n4m_estimator(info$method_id, roles, info$params)
  object$state <- list2env(list(pointer = pointer, n4me = bytes,
                                y_vector = info$n_outputs == 1))
  object
}

#' @export
print.n4m_method <- function(x, ...) {
  roles <- sub("^n4m_", "", setdiff(class(x), c("n4m_estimator", "n4m_method")))
  state <- if (!inherits(x, "n4m_estimator")) "" else if (is.null(x$state)) ", unfitted" else ", fitted"
  cat("<n4m ", x$method_id, " (", paste(roles, collapse = ", "), ")", state, ">\n", sep = "")
  invisible(x)
}

.n4m_procedure_run <- function(object, X = NULL, y = NULL, inputs = list(), typed = FALSE) {
  if (!is.null(X)) X <- .n4m_as_matrix(X)
  y_matrix <- if (is.null(y)) NULL else .n4m_targets(y, nrow(X))
  kinds <- c("factors", "covariates", "tables", "kernels", "precisions")
  if (any(kinds %in% names(inputs))) {
    inputs$named <- .n4m_named(inputs$factors, inputs$covariates, inputs$tables, inputs$kernels,
                               inputs$precisions)
    inputs <- inputs[!names(inputs) %in% kinds]
  }
  inputs <- .n4m_fit_inputs(X, inputs)
  params <- object$params[!vapply(object$params, is.null, logical(1))]
  entry <- if (typed) "r_n4m_procedure_run_typed" else "r_n4m_procedure_run"
  .Call(entry, object$method_id, params, X, y_matrix, inputs, PACKAGE = "n4m")
}

#' Generic native procedures
#'
#' Constructors such as \code{n4m_kennard_stone()}, \code{n4m_gaussian_noise()}
#' or \code{n4m_regression_metrics()} return a procedure: a catalog method run
#' once, without fitted state. Its class is its role:
#' \code{n4m_splitter} (\code{n4m_split}), \code{n4m_augmenter}
#' (\code{n4m_augment}, train-only) or \code{n4m_procedure}
#' (\code{n4m_run}). Parameters, seeds included, are native and shared with
#' the Python and JS/WASM bindings.
#'
#' @param object A procedure from one of the generated constructors.
#' @param X Numeric matrix (rows are samples).
#' @param y Optional target vector or matrix, when the method uses it.
#' @param groups Optional sample groups for group-aware splitters.
#' @param axis Optional spectral axis for axis-dependent augmenters
#'   (wavelengths in nm for the augmenters with nanometre constants).
#' @param draws Optional recorded random draws (methods declaring the
#'   \code{draws} input): a list of numeric vectors, one record per random
#'   call, replayed instead of the seeded stream.
#' @param ... Further named inputs (\code{X_target}, \code{fold_ids}, ...).
#' @return \code{n4m_split()} a list of folds, each \code{list(train, test)}
#'   of 1-based row indices; \code{n4m_augment()} the augmented matrix, or
#'   \code{list(X, Y)} for the augmenters that mix rows (mixup; \code{y}
#'   required, mixed with the same draw and returned with its shape).
#'   With \code{return_lineage = TRUE}, the list also contains
#'   \code{lineage} with 1-based \code{partner_indices} and numeric
#'   \code{primary_weights}.
#'   \code{n4m_run()} returns a named list of the native outputs; int32
#'   and int64 vectors are doubles (an int64 beyond 2^53 is rounded) and a
#'   scalar is not told apart from a one-element vector.
#'
#'   \code{n4m_run_typed()} returns every native output in native order, as
#'   a list of class \code{n4m_procedure_result} named by output. Each
#'   element is \code{list(name, kind, value)}, where \code{kind} is the
#'   native result kind and \code{value} keeps its type and shape:
#'   \code{"double_matrix"}, a double matrix with the native rows and
#'   columns (none included); \code{"scalar"}, one double without
#'   \code{dim}; \code{"int_vector"}, an integer vector (an int32 minimum,
#'   which is \code{NA_integer_} in R, is refused); \code{"int64_vector"},
#'   the exact decimal text of each int64 (R has no int64 type; use
#'   \code{bit64::as.integer64()} for arithmetic); \code{"string_vector"},
#'   UTF-8 strings. Its parameters must have the R storage of their
#'   native type, without coercion: integer or double numbers, one logical
#'   for a boolean, one string for an enum.
#'   Integer role inputs such as \code{labels} and \code{groups} also accept
#'   a character vector of signed decimal integers for the full int64 range.
#' @name n4m_procedures
NULL

#' @rdname n4m_procedures
#' @export
n4m_split <- function(object, X, y = NULL, groups = NULL, draws = NULL) UseMethod("n4m_split")

#' @rdname n4m_procedures
#' @export
n4m_split.n4m_splitter <- function(object, X, y = NULL, groups = NULL, draws = NULL) {
  out <- .n4m_procedure_run(object, X, y, list(groups = groups, draws = draws))
  lapply(out[[".folds"]], function(f) list(train = f[[1L]] + 1, test = f[[2L]] + 1))
}

#' @rdname n4m_procedures
#' @export
n4m_augment <- function(object, X, y = NULL, axis = NULL, draws = NULL) UseMethod("n4m_augment")

#' @rdname n4m_procedures
#' @export
n4m_augment.n4m_augmenter <- function(object, X, y = NULL, axis = NULL, draws = NULL) {
  out <- .n4m_procedure_run(object, X, y, list(axis = axis, draws = draws))
  if (is.null(out[["Y"]])) return(out[["X"]])
  Y <- out[["Y"]]
  if (is.null(dim(y))) Y <- as.vector(Y)
  result <- list(X = out[["X"]], Y = Y)
  if (!is.null(out[["partner_indices"]])) {
    result$lineage <- list(partner_indices = out[["partner_indices"]] + 1,
                           primary_weights = as.vector(out[["primary_weights"]]))
  }
  result
}

#' @rdname n4m_procedures
#' @export
n4m_run <- function(object, X = NULL, y = NULL, ...) UseMethod("n4m_run")

#' @rdname n4m_procedures
#' @export
n4m_run.n4m_procedure <- function(object, X = NULL, y = NULL, ...) {
  .n4m_procedure_run(object, X, y, list(...))
}

#' @rdname n4m_procedures
#' @export
n4m_run_typed <- function(object, X = NULL, y = NULL, ...) UseMethod("n4m_run_typed")

#' @rdname n4m_procedures
#' @export
n4m_run_typed.n4m_procedure <- function(object, X = NULL, y = NULL, ...) {
  .n4m_procedure_run(object, X, y, list(...), typed = TRUE)
}

#' Native manifest and method lookup
#'
#' \code{n4m_manifest_json()} returns the native manifest (every catalog
#' method's roles, DAG-ML node kinds, fit inputs, conditional input
#' requirements (\code{required_when}) and typed parameters with defaults) as
#' a JSON string, the same document every n4m binding reads.
#' \code{n4m_constructor()} returns the generated constructor of a catalog
#' method id, so pipelines can be built from method ids.
#'
#' @param method_id Catalog method id, for example \code{"models.pls.cppls"}.
#' @return A JSON string, or a constructor function.
#' @name n4m_manifest
NULL

#' @rdname n4m_manifest
#' @export
n4m_manifest_json <- function() .Call("r_n4m_manifest_json", PACKAGE = "n4m")

#' @rdname n4m_manifest
#' @export
n4m_constructor <- function(method_id) {
  name <- .n4m_method_constructors[method_id]
  if (is.na(name)) stop("no n4m role class for '", method_id, "'", call. = FALSE)
  get(name, envir = asNamespace("n4m"))
}


n4m_explain_linear <- function(est_or_pipeline, X, background, feature_group = NULL) {
  pipeline <- inherits(est_or_pipeline, "n4m_role_pipeline")
  ptr <- if (pipeline) .n4m_role_pointer(est_or_pipeline) else .n4m_pointer(est_or_pipeline)
  X <- .n4m_as_matrix(X)
  count <- if (is.null(feature_group)) ncol(X) else max(feature_group) + 1
  result <- .Call("r_n4m_explain_linear", ptr, pipeline, X, .n4m_as_matrix(background),
                  feature_group, count, PACKAGE = "n4m")
  list(attributions = aperm(result[[1]], c(3, 2, 1)), expected = t(result[[2]]),
       predictions = t(result[[3]]))
}

.n4m_formula_text <- function(x) {
  if (inherits(x, "formula")) paste(deparse(x, width.cutoff = 500L), collapse = " ") else x
}

# Resolve bare matrix names in a formula's environment. Never evaluate a call
# in the formula. Its syntax and all design decisions belong to the native parser.
.n4m_formula_estimator <- function(id, roles, params, data, kernels, weights, tables,
                                   knot.points = NULL) {
  object <- .n4m_estimator(id, roles, lapply(params, .n4m_formula_text))
  if (is.null(data)) return(object)
  contrasts <- list()
  visit <- function(node, env, depth = 0L) {
    if (depth > 48L) stop("formula nesting too deep")
    if (!is.call(node)) return()
    fun <- node[[1L]]
    args <- as.list(node)[-1L]
    vm <- identical(fun, as.name("vm"))
    if (vm || identical(fun, as.name("C"))) {
      arg <- args[[if (vm) "source" else "contr"]]
      if (is.null(arg) && length(args) >= 2L &&
          (is.null(names(args)) || !nzchar(names(args)[2L])))
        arg <- args[[2L]]
      if (is.symbol(arg)) {
        key <- as.character(arg)
        source <- env
        while (!identical(source, emptyenv()) && !exists(key, source, inherits = FALSE))
          source <- parent.env(source)
        if (!identical(source, emptyenv()) && !bindingIsActive(key, source)) {
          if (vm && is.null(kernels[[key]]))
            kernels[[key]] <<- get(key, source, inherits = FALSE)
          if (!vm) contrasts[[key]] <<- get(key, source, inherits = FALSE)
        }
      }
    }
    for (a in args) visit(a, env, depth + 1L)
  }
  for (f in list(params$fixed, params$random))
    if (inherits(f, "formula")) visit(f, environment(f))
  # An inverse by its entries, as ainverse() gives it.
  sparse <- vapply(kernels, function(K) is.matrix(K) && !is.null(attr(K, "rowNames")), logical(1))
  precisions <- kernels[sparse]
  kernels <- kernels[!sparse]
  for (i in seq_along(kernels)) {
    if (isTRUE(attr(kernels[[i]], "INVERSE")))
      names(kernels)[i] <- paste0(".inverse.", names(kernels)[i])
  }
  if (is.character(weights)) {
    if (length(weights) != 1L || !weights %in% names(data)) stop("unknown weights column")
    weights <- data[[weights]]
  }
  knots <- as.list(knot.points)
  if (length(knots)) {
    if (is.null(names(knots)) || !all(names(knots) %in% names(data)))
      stop("knot.points needs the names of data columns")
    names(knots) <- paste0("knot.points.", names(knots))
  }
  numeric <- vapply(data, is.numeric, logical(1))
  names(data) <- paste0(".data.", names(data))
  n4m_estimator_fit(object, factors = data[!numeric], covariates = c(as.list(data[numeric]), contrasts, knots),
                    kernels = kernels, precisions = precisions, tables = tables,
                    sample_weight = weights)
}

#' Sparse inverse of a pedigree relationship, to use as vm(id, ainv).
#'
#' The three columns Row, Column and Ainverse give the nonzero entries of the
#' lower triangle, counted from 1. The attributes rowNames and inbreeding follow
#' the individuals. The full relationship is never built.
#' @param pedigree Data frame whose columns are the individual, its father and its mother, or
#'   its maternal grandsire with mgs.
#' @param selfed Selfed generations of each individual, Inf for a doubled haploid.
#' @param groups,mgs,selfing Options of n4m_pedigree: groups, maternal_grandsire, selfing.
#' @export
ainverse <- function(pedigree, selfed = NULL, groups = 0L, mgs = FALSE, selfing = 0) {
  if (!is.data.frame(pedigree) || ncol(pedigree) < 3L)
    stop("expected a data frame with the columns individual, father and mother")
  parents <- lapply(pedigree[1:3], function(v) { v <- as.character(v); v[is.na(v)] <- "0"; v })
  names(parents) <- c("id", "father", "mother")
  method <- n4m_pedigree(relationship = FALSE, inverse = TRUE, groups = groups,
                         maternal_grandsire = mgs, selfing = selfing)
  out <- n4m_run(method, factors = parents,
                 covariates = if (!is.null(selfed)) list(selfed = as.double(selfed)))
  .n4m_ginverse(out, inbreeding = drop(out$inbreeding))
}

.n4m_ginverse <- function(out, ...) {
  entries <- out$inverse + rep(c(1, 1, 0), each = nrow(out$inverse))
  dimnames(entries) <- list(NULL, c("Row", "Column", "Ainverse"))
  structure(entries, rowNames = out$ids, INVERSE = TRUE, ...)
}

#' Sparse inverse of a pedigree relationship joined with markers, to use as vm(id, hinv).
#'
#' The single-step inverse in the same form as ainverse(), without the full relationship.
#' @param ainv Result of ainverse().
#' @param G Genomic relationship of the genotyped individuals, with their names.
#' @param weight,align,tau,omega Options of n4m_single_step().
#' @export
hinverse <- function(ainv, G, weight = 0.05, align = TRUE, tau = 1, omega = 1) {
  if (is.null(attr(ainv, "rowNames"))) stop("expected the result of ainverse()")
  method <- n4m_single_step(weight = weight, align = align, tau = tau, omega = omega)
  .n4m_ginverse(n4m_run(method, kernels = list(G = G), precisions = list(A = ainv)))
}

#' Estimate a function of fitted variances with its delta standard error.
#' @export
vpredict <- function(object, formula) {
  out <- n4m_estimator_query(object, "vpredict", formula = formula)
  data.frame(Estimate = out$estimate, SE = out$se, row.names = out$name)
}
