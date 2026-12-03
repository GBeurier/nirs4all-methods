library(n4m)

emit <- function(id, values) {
  hex <- vapply(as.double(values), function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), endian = "big"))), collapse = "")
  }, character(1))
  cat("TREESHAP", id, hex, "\n", sep = " ")
}
cat("N4M_DEDICATED_RUNTIME r\n")
x <- rbind(c(-1, 1), c(0, 2), c(1, 3), c(NaN, NaN))
ensemble <- list(tree_offsets = c(0, 3, 6), feature = c(0, -1, -1, 1, -1, -1),
                 left = c(1, -1, -1, 1, -1, -1), right = c(2, -1, -1, 2, -1, -1),
                 default_left = c(TRUE, rep(FALSE, 5)), threshold = c(0, 0, 0, 2, 0, 0),
                 cover = c(8, 2, 6, 8, 4, 4), base_offset = c(.25, -.5), tree_scale = .5,
                 value = rbind(c(0, 0), c(1, -2), c(3, 4), c(0, 0), c(-1, 2), c(7, 6)))
for (decision in 0:1) {
  ensemble$decision_type <- decision
  result <- tree_shap(x, ensemble, if (decision) c(0, 0))
  stopifnot(max(abs(apply(result$attributions, c(1L, 3L), sum) +
                    result$expected - result$predictions)) < 1e-14)
  emit(c("features_le", "grouped_lt")[decision + 1L],
       c(aperm(result$attributions, c(3, 2, 1)), t(result$expected), t(result$predictions)))
}
ensemble$tree_offsets <- c(0, 3, 7)
stopifnot(inherits(try(tree_shap(x, ensemble), silent = TRUE), "try-error"))
