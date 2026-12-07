# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
# Supplemental diagnostic adapters of run_r_diagnostic_cohort.R.
#
# Each adapter returns the named fields of the Python field layout
# (benchmarks/cross_binding/sdk_diagnostic_supplements.py, evaluate()) from the
# rows the R SDK delivered: supplemental_fields() with the typed n4m R API and
# supplemental_reference() with an independent base R implementation. Lists are
# indexed with [[ ]] (see run_r_diagnostic_cohort.R). The helpers scalar(),
# vec() and flag() come from the driver.

# n4m R raises n4m_status_to_string(status) for a native failure
# (cpp/src/core/common/status.cpp); the Python binding reports the status code.
native_status <- c("invalid argument" = 1)

# The declared host predictors of the Python profiles, written in R.
shap_predictor <- function(model, d) {
  switch(model,
    "three-feature" = function(rows) rows[, 1L] * rows[, 2L] + 2 * rows[, 3L],
    "nonlinear" = function(rows)
      rows[, 1L] * rows[, 2L] + sin(rows[, 3L]) * rows[, 4L] + rows[, 5L]^2,
    "ridge" = {
      # sklearn.linear_model.Ridge(alpha = 1): normal equations on centered data.
      train <- d[["train_x"]]
      target <- d[["train_y"]]
      means <- colMeans(train)
      centered <- sweep(train, 2L, means)
      coefficients <- solve(crossprod(centered) + diag(ncol(train)),
                            crossprod(centered, target - mean(target)))
      intercept <- mean(target) - sum(means * coefficients)
      function(rows) as.vector(rows %*% coefficients) + intercept
    },
    stop("Unknown SHAP predictor ", model, call. = FALSE))
}

# Permutation SHAP is sampled only for the nonlinear profile; the Python layout
# then adds the standard error.
shap_sampled <- function(params) {
  identical(params[["model"]], "nonlinear") &&
    identical(params[["method"]], "permutation_shap")
}

shap_fields <- function(d, params) {
  X <- d[["X"]]
  call <- list(X, d[["background"]], shap_predictor(params[["model"]], d),
               method = params[["method"]])
  for (name in c("n_permutations", "seed")) {
    if (!is.null(params[[name]])) call[[name]] <- params[[name]]
  }
  result <- do.call(n4m::model_agnostic_shap, call)
  if (params[["method"]] %in% c("exact_shap", "kernel_shap") && !is.null(result$std_error)) {
    stop("A fully enumerated explanation reported a sampling error", call. = FALSE)
  }
  fields <- list(attributions = matrix(result$attributions[, , 1L], nrow(X)),
                 expected = result$expected[, 1L], predictions = result$predictions[, 1L])
  if (shap_sampled(params)) {
    fields$attribution_standard_error <- matrix(result$std_error[, , 1L], nrow(X))
  }
  fields
}

hdbscan_fields <- function(X, params) {
  result <- n4m::hdbscan(X, params[["min_cluster_size"]], params[["min_samples"]],
                         selection = if (flag(params[["selection_method"]])) "leaf" else "eom",
                         allow_single_cluster = flag(params[["allow_single_cluster"]]))
  tree <- c("parent", "size", "label", "lambda_birth", "lambda_death", "stability")
  c(result[c("labels", "membership", "outlier_scores", "persistence")],
    stats::setNames(result$tree[tree], paste0("tree_", tree)))
}

aom_fields <- function(d, params) {
  object <- do.call(n4m::n4m_constructor("aom_pop.aom_chain_scores"),
                    lapply(params, function(value) if (is.list(value)) vec(value) else value))
  result <- n4m::n4m_run(object, d[["X"]], d[["Y"]], fold_ids = d[["fold_ids"]])
  scores <- result$candidate_scores
  list(candidate_indices = scores[, 1:3, drop = FALSE], ridge_lambdas = scores[, 4L],
       cv_rmse = scores[, 5L], score_only = scalar(result$score_only),
       fitted_elements = scalar(sum(lengths(result[c("input_coefficients", "predictions",
                                                      "oof_predictions")]))))
}

supplemental_fields <- function(entry, d, params) {
  X <- d[["X"]]
  generic <- function(method, ...) {
    call <- list(do.call(n4m::n4m_constructor(method), list(...)), X)
    if (!is.null(d[["axis"]])) call$axis <- d[["axis"]]
    do.call(n4m::n4m_run, call)
  }
  switch(entry,
    "aom_pop.aom_chain_scores" = aom_fields(d, params),
    "aom_pop.linear_ridge_grid" = {
      result <- n4m::n4m_run(n4m::n4m_constructor(entry)(), X)
      list(scale = scalar(result$scale), alphas = result$alphas)
    },
    "diagnostics.explain.model_agnostic" = shap_fields(d, params),
    "diagnostics.explain.linear_shap" = {
      groups <- as.integer(unlist(params[["feature_group"]]))
      intercept <- as.numeric(unlist(params[["intercept"]]))
      reference <- colMeans(d[["target_domain"]])
      result <- if (length(groups)) {
        n4m::linear_shap(X, d[["target"]], reference, intercept, groups, params[["n_groups"]])
      } else {
        n4m::linear_shap(X, d[["target"]], reference, intercept)
      }
      result[c("attributions", "expected", "predictions")]
    },
    "diagnostics.hdbscan" = hdbscan_fields(X, params),
    "model_selection.normalize_loss" = tryCatch(
      list(loss_ratios = n4m::normalize_loss(X[, 1L], d[["baselines"]])),
      error = function(error) {
        message <- conditionMessage(error)
        if (!flag(params[["invalid"]]) || !message %in% names(native_status)) stop(error)
        structure(list(status = scalar(native_status[[message]])), native_message = message)
      }),
    "utilities.finite_column_quantiles" = {
      result <- generic(entry, probabilities = vec(params[["probabilities"]]))
      list(quantiles = result$quantiles, finite_counts = result$finite_counts)
    },
    "utilities.signal_type_detector" = {
      result <- generic(entry, confidence_threshold = params[["confidence_threshold"]])
      list(signal_type = scalar(result$signal_type), confidence = scalar(result$confidence))
    },
    stop("No R binding route for ", entry, call. = FALSE))
}

# ---- independent base R references -------------------------------------------

# Interventional Shapley values by exhaustive coalition enumeration: the value of
# a coalition is the mean prediction over the background rows with the query's
# coalition features substituted.
shapley_enumeration <- function(predict, X, background) {
  p <- ncol(X)
  masks <- lapply(seq_len(2^p) - 1L, function(code) bitwAnd(code, as.integer(2^(seq_len(p) - 1L))) > 0)
  weights <- factorial(0:(p - 1L)) * factorial((p - 1L):0) / factorial(p)
  attributions <- t(apply(X, 1L, function(row) {
    value <- vapply(masks, function(mask) {
      rows <- background
      rows[, mask] <- rep(row[mask], each = nrow(background))
      mean(predict(rows))
    }, numeric(1))
    vapply(seq_len(p), function(feature) {
      bit <- 2^(feature - 1L)
      without <- which(!vapply(masks, `[`, logical(1), feature))
      sum(weights[lengths(lapply(masks[without], which)) + 1L] *
            (value[without + bit] - value[without]))
    }, numeric(1))
  }))
  list(attributions = matrix(attributions, nrow(X)),
       expected = rep(mean(predict(background)), nrow(X)), predictions = predict(X))
}

# Fold-local centered ridge over the declared identity and zero-padded central
# difference chains (op_kinds 0 and 15).
aom_reference <- function(d, params) {
  if (!identical(vec(params[["op_kinds"]]), c(0, 15))) {
    stop("The R reference covers the identity and first-difference chains only", call. = FALSE)
  }
  X <- d[["X"]]
  y <- d[["Y"]]
  folds <- d[["fold_ids"]]
  padded <- cbind(0, X, 0)
  views <- list(X, (padded[, -(1:2), drop = FALSE] - padded[, seq_len(ncol(X))]) / 2)
  rows <- list()
  for (chain in seq_along(views)) {
    values <- views[[chain]]
    for (strength in vec(params[["ridge_lambdas"]])) {
      residuals <- numeric(length(y))
      for (fold in seq_len(params[["cv"]]) - 1L) {
        train <- folds != fold
        means <- colMeans(values[train, , drop = FALSE])
        centered <- sweep(values[train, , drop = FALSE], 2L, means)
        coefficients <- solve(crossprod(centered) + strength * diag(ncol(X)),
                              crossprod(centered, y[train] - mean(y[train])))
        held <- sweep(values[!train, , drop = FALSE], 2L, means)
        residuals[!train] <- y[!train] - (held %*% coefficients + mean(y[train]))
      }
      rows[[length(rows) + 1L]] <- c(length(rows), chain - 1L, 0, strength,
                                     sqrt(mean(residuals^2)))
    }
  }
  scores <- do.call(rbind, rows)
  list(candidate_indices = scores[, 1:3, drop = FALSE], ridge_lambdas = scores[, 4L],
       cv_rmse = scores[, 5L], score_only = scalar(1), fitted_elements = scalar(0))
}

supplemental_reference <- function(entry, d, params) {
  X <- d[["X"]]
  switch(entry,
    "aom_pop.aom_chain_scores" = aom_reference(d, params),
    "aom_pop.linear_ridge_grid" = {
      # Sum of the population column variances, floored, times a log-spaced grid.
      scale <- max(sum(colMeans(sweep(X, 2L, colMeans(X))^2)), 1e-12)
      list(scale = scalar(scale), alphas = matrix(scale * 10^seq(-6, 6, length.out = 50), 1L))
    },
    "diagnostics.explain.model_agnostic" = {
      fields <- shapley_enumeration(shap_predictor(params[["model"]], d), X,
                                    d[["background"]])
      if (shap_sampled(params)) fields$attribution_standard_error <- 0 * fields$attributions
      fields
    },
    "model_selection.normalize_loss" = {
      # Documented domain: finite nonnegative losses, finite positive baselines and
      # finite ratios; anything else is an invalid argument.
      losses <- X[, 1L]
      baselines <- d[["baselines"]]
      ratios <- losses / baselines
      valid <- all(is.finite(losses) & losses >= 0 & is.finite(baselines) & baselines > 0 &
                     is.finite(ratios))
      if (valid) list(loss_ratios = ratios) else list(status = scalar(native_status[["invalid argument"]]))
    },
    "utilities.finite_column_quantiles" = {
      probabilities <- vec(params[["probabilities"]])
      quantiles <- vapply(seq_len(ncol(X)), function(column) {
        valid <- X[is.finite(X[, column]), column]
        if (!length(valid)) return(rep(NaN, length(probabilities)))
        vapply(probabilities, function(q) {
          if (q == 0) min(valid) else if (q == 1) max(valid) else
            stats::quantile(valid, q, type = 7L, names = FALSE)
        }, numeric(1))
      }, numeric(length(probabilities)))
      list(quantiles = matrix(quantiles, length(probabilities)),
           finite_counts = colSums(is.finite(X)))
    },
    stop("No independent R reference for ", entry, call. = FALSE))
}
