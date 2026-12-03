library(n4m)

emit <- function(id, values) {
  hex <- vapply(as.double(values), function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), endian = "big"))), collapse = "")
  }, character(1))
  cat("PREFLIGHT", id, hex, "\n", sep = " ")
}
cat("N4M_DEDICATED_RUNTIME r\n")
for (rows in c(4, 2)) {
  x <- matrix(c(1, 2, 0, 3, 5, 6, 9, 12), nrow = rows, byrow = TRUE)
  p <- preflight_pca(x, 2)
  emit(if (rows == 4) "pca_tall" else "pca_wide",
       c(t(p$scores), t(p$loadings), p$eigenvalues, p$full_moments, p$resolution, p$unresolved))
}
emit("summary", preflight_summary(c(-4, NaN, 6, 9, 0), c(TRUE, FALSE, TRUE, FALSE, TRUE)))
stopifnot(is.nan(preflight_summary(numeric())[["mean"]]))
stopifnot(inherits(try(preflight_summary(1:3, TRUE), silent = TRUE), "try-error"))
