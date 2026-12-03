# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
library(n4m)
cat("N4M_DEDICATED_RUNTIME r\n")
x <- rbind(c(2, 3, 4), c(-1, 2, -3))
background <- rbind(c(0, 0, 0), c(1, 1, 1))
groups <- c(0, 0, 1)
bias <- 7
predict <- function(z) cbind(z[, 1] * z[, 3] + 2 * z[, 2] + bias, 3 * z[, 3] - 2 * z[, 1])
for (name in c("exact", "permutation", "kernel")) {
  batches <- 0L
  result <- model_agnostic_shap(x, background, function(z) {
    stopifnot(nrow(z) <= 3L)
    batches <<- batches + 1L
    predict(z)
  }, method = paste0(name, "_shap"), feature_group = groups, n_outputs = 2L,
  n_permutations = 4L, max_batch_rows = 3L, seed = 19)
  attribution <- as.double(aperm(result$attributions, c(3, 2, 1)))
  stopifnot(
    batches > 1L,
    max(abs(attribution - c(8.25, -3, 4.25, 10.5, 4.75, 3, 0.75, -10.5))) < 1e-12,
    identical(as.double(t(result$expected)), c(8.5, 0.5, 8.5, 0.5)),
    identical(as.double(t(result$predictions)), c(21, 8, 14, -7)),
    identical(!is.null(result$std_error), name == "permutation")
  )
  errors <- if (is.null(result$std_error)) NULL else aperm(result$std_error, c(3, 2, 1))
  values <- c(attribution, t(result$expected), t(result$predictions), errors)
  bits <- writeBin(values, raw(), size = 8L, endian = "big")
  hex <- apply(matrix(format(bits), nrow = 8L), 2L, paste0, collapse = "")
  cat(paste("MODELSHAP", name, paste(hex, collapse = " ")), "\n", sep = "")
}
shap <- function(f) model_agnostic_shap(x, background, f, "exact_shap", n_outputs = 2L)
failure <- structure(list(message = "callback aborted", call = NULL, code = 123L),
                     class = c("shap_test_error", "error", "condition"))
observed <- tryCatch(shap(function(z) stop(failure)), error = identity)
stopifnot(identical(observed, failure))
refuses <- function(expr, text) {
  observed <- tryCatch(expr, error = identity)
  stopifnot(inherits(observed, "error"), grepl(text, conditionMessage(observed), fixed = TRUE))
}
refuses(shap(function(z) matrix(NaN, nrow(z), 2)), "nonfinite")
refuses(shap(function(z) cbind(1, 2)), "prediction shape")
wide <- matrix(0, 1, 17)
refuses(model_agnostic_shap(wide, wide, function(z) stop("unexpected callback"), "exact_shap"),
        "limited to n_groups <= 16")
stopifnot(all(is.finite(model_agnostic_shap(x, NULL, predict, baseline = "interpolate",
  feature_group = groups, n_outputs = 2L)$attributions)))
refuses(model_agnostic_shap(x, NULL, function(z) stop("unexpected callback"),
  baseline = "interpolate", feature_group = c(0, 1, 0)), "contiguous")
