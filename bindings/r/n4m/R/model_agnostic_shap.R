# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

model_agnostic_shap <- function(
    x, background, predict_batch,
    method = c("permutation_shap", "exact_shap", "kernel_shap"),
    baseline = c("background", "mean", "interpolate"),
    feature_group = NULL, n_outputs = 1L, n_permutations = 10L,
    n_coalitions = 0L, max_batch_rows = 4096L, seed = 0) {
  x <- preflight_matrix(x)
  if (is.null(background)) background <- matrix(numeric(), 0L, ncol(x))
  background <- preflight_matrix(background)
  if (!is.function(predict_batch)) stop("Expected a batch predictor function", call. = FALSE)
  n_outputs <- preflight_count(n_outputs, 1L)
  if (!is.null(feature_group)) {
    feature_group <- diagnostic_numeric_vector(feature_group)
    if (length(feature_group) != ncol(x) ||
        any(!is.finite(feature_group) | feature_group != trunc(feature_group) |
            feature_group < 0 | feature_group >= ncol(x))) {
      stop("Expected one zero-based group code per feature", call. = FALSE)
    }
  }
  if (!is.numeric(seed) || is.complex(seed) || length(seed) != 1L ||
      !is.finite(seed) || seed != trunc(seed) || seed < 0 || seed > 2^53) {
    stop("Expected a nonnegative exact integer seed up to 2^53", call. = FALSE)
  }
  options <- list(
    match(match.arg(method), c("exact_shap", "permutation_shap", "kernel_shap")) - 1L,
    match(match.arg(baseline), c("background", "mean", "interpolate")) - 1L,
    n_outputs, preflight_count(n_permutations, 1L), preflight_count(n_coalitions),
    preflight_count(max_batch_rows, 1L), as.double(seed)
  )
  predict_matrix <- function(batch) {
    prediction <- predict_batch(batch)
    if (n_outputs == 1L && is.numeric(prediction) && is.null(dim(prediction))) {
      prediction <- matrix(prediction, ncol = 1L)
    }
    preflight_matrix(prediction)
  }
  result <- .Call(r_n4m_model_agnostic_shap, x, background, feature_group, options,
                  predict_matrix)
  result$attributions <- aperm(result$attributions, c(3, 2, 1))
  result$expected <- t(result$expected)
  result$predictions <- t(result$predictions)
  if (!is.null(result$std_error)) result$std_error <- aperm(result$std_error, c(3, 2, 1))
  result
}
