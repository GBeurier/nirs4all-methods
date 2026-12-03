library(n4m)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
fixture <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = FALSE)

ari_errors <- vapply(fixture$partitions, function(partition) {
  actual <- adjusted_rand_index(partition$a, partition$b)
  expected <- as.double(partition$adjusted_rand)
  stopifnot(identical(actual, expected))
  abs(actual - expected)
}, numeric(1L))
cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.adjusted_rand_index %.17g\n", max(ari_errors)))
stopifnot(is.nan(adjusted_rand_index(numeric(), numeric())),
          is.nan(adjusted_rand_index(c(1L, 1L), c(-1L, -1L))),
          inherits(try(adjusted_rand_index(c(1, 2.5), 1:2), silent = TRUE), "try-error"),
          inherits(try(adjusted_rand_index(c(1, NA_real_), 1:2), silent = TRUE), "try-error"))
cat("N4M_DIAGNOSTIC_PASS diagnostics.adjusted_rand_index\n")

minimum <- .Machine$double.xmin
expected <- list(bh_adjust = fixture$bh_adjusted, holm_adjust = fixture$holm_adjusted)
methods <- list(bh_adjust = "BH", holm_adjust = "holm")
for (name in names(methods)) {
  adjust <- getExportedValue("n4m", name)
  p <- fixture$p_values
  actual <- adjust(p)
  max_error <- max(abs(actual - expected[[name]]))
  stopifnot(max_error <= 1e-14,
            max(abs(actual - stats::p.adjust(p, method = methods[[name]]))) <= 1e-14,
            identical(adjust(c(minimum, 1)), c(2 * minimum, 1)),
            inherits(try(adjust(c(0, minimum / 2)), silent = TRUE), "try-error"),
            inherits(try(adjust(c(0, 1.1)), silent = TRUE), "try-error"))
  cat(sprintf("N4M_DIAGNOSTIC_DELTA diagnostics.%s %.17g\n", name, max_error))
  cat("N4M_DIAGNOSTIC_PASS diagnostics.", name, "\n", sep = "")
}
