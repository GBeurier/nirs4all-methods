library(n4m)

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
fixture <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = FALSE)
leverage <- list(kind = "leverage", absolute_threshold = fixture$absolute_threshold)
quality <- list(kind = "quality", max_zero_ratio = fixture$max_zero_ratio)
specs <- list(
  list("any", list(leverage, quality), fixture$any_keep),
  list("all", list(leverage, quality), fixture$all_keep),
  list("any", list(leverage), fixture$leverage_keep),
  list("any", list(quality), fixture$quality_keep),
  list("all", list(), rep(TRUE, nrow(fixture$probe)))
)
max_error <- 0
for (case in specs) {
  result <- composite_filter(fixture$train, fixture$probe, case[[2L]], case[[1L]])
  expected <- case[[3L]]
  size <- length(expected)
  kept <- sum(expected)
  stopifnot(identical(result$keep, expected),
            result$n_samples == size, result$n_kept == kept, result$n_excluded == size - kept)
  max_error <- max(max_error, abs(result$exclusion_rate - (size - kept) / size))
}
stopifnot(max_error <= 1e-14)
cat(sprintf("N4M_DIAGNOSTIC_DELTA filters.composite %.17g\n", max_error))
