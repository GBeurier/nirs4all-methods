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
x <- rbind(c(1, 2, 4, 6, 9), c(2, 3, 5, 7, 11), c(11, 12, 14, 17, 18), c(12, 13, 16, 20, 21))
groups <- c(0, 0, 1, 1)
valid <- matrix(TRUE, 4, 5)
valid[4, 3] <- FALSE
rep <- preflight_repeatability(x, groups, valid)
emit("repeatability", unlist(rep, use.names = FALSE))
noise <- preflight_noise_proxy(x, 3, 1, valid)
emit("noise_proxy", unlist(noise, use.names = FALSE))
snv <- preflight_snv(x, groups, 2)
emit("grouped_snv", c(t(snv$matrix), snv$error_bounds))
near <- preflight_nearest_neighbors(x, x, 3, groups, groups)
emit("nearest_neighbors", c(t(near$indices), t(near$distances)))
emit("contrast_continuous", preflight_local_contrast(c(1, 4, 9, 15), near$indices, groups))
emit("contrast_categorical", preflight_local_contrast(c(0, 1, 1, 0), near$indices, groups, TRUE))
emit_pairs <- function(id, pairs) {
  emit(id, c(t(pairs$pairs), pairs$distances, pairs$query_flags,
             pairs$reference_flags, pairs$total_pairs, pairs$candidate_pairs))
}
emit_pairs("pairs_within", preflight_tolerance_pairs(x, 18, max_pairs = 2L, query_groups = groups))
emit_pairs("pairs_across", preflight_tolerance_pairs(x, 18, x, 2L, groups, groups))
stopifnot(nrow(preflight_tolerance_pairs(x, 18, x)$pairs) == 0L)
factors <- c(-4, -4, 2, 2, 7, 7, 7, -4)
emit("factor_continuous", unlist(preflight_factor_association(
  factors, c(1, 4, 9, 15, 20, 25, 30, 2), FALSE, 31L, "9007199254740993")))
emit("factor_categorical", unlist(preflight_factor_association(
  factors, c(1, 0, 1, 1, 0, 0, 0, 1), TRUE, 31L, "9007199254740993")))
