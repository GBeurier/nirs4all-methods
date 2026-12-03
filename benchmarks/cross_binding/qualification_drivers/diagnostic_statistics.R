library(n4m)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
fixture <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = FALSE)

for (partition in fixture$partitions) {
  stopifnot(identical(adjusted_rand_index(partition$a, partition$b),
                      as.double(partition$adjusted_rand)))
}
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
  stopifnot(max(abs(actual - expected[[name]])) <= 1e-14,
            max(abs(actual - stats::p.adjust(p, method = methods[[name]]))) <= 1e-14,
            identical(adjust(c(minimum, 1)), c(2 * minimum, 1)),
            inherits(try(adjust(c(0, minimum / 2)), silent = TRUE), "try-error"),
            inherits(try(adjust(c(0, 1.1)), silent = TRUE), "try-error"))
  cat("N4M_DIAGNOSTIC_PASS diagnostics.", name, "\n", sep = "")
}
