args <- commandArgs(trailingOnly = TRUE)
fixture <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)
hex_double <- function(text) {
  bytes <- as.raw(strtoi(substring(text, seq(1L, 15L, 2L), seq(2L, 16L, 2L)), 16L))
  readBin(bytes, "double", n = 1L, size = 8L, endian = "big")
}
bits <- function(values) {
  lapply(values, function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), size = 8L, endian = "big"))),
          collapse = "")
  })
}
cat("N4M_DEDICATED_RUNTIME r\n")
for (case in fixture$cases) {
  x <- matrix(vapply(case$input_hex, hex_double, numeric(1L)), case$rows, case$cols, byrow = TRUE)
  params <- case$params
  result <- n4m::hdbscan(x, params$min_cluster_size, params$min_samples,
                         c("eom", "leaf")[[params$selection_method + 1L]],
                         as.logical(params$allow_single_cluster))
  sizes <- tabulate(result$labels[result$labels >= 0] + 1L, length(result$persistence))
  row <- list(id = case$name, labels = as.list(result$labels), cluster_sizes = as.list(sizes),
              membership = bits(result$membership), outlier_scores = bits(result$outlier_scores),
              persistence = bits(result$persistence), tree_parent = as.list(result$tree$parent),
              tree_size = as.list(result$tree$size), tree_label = as.list(result$tree$label),
              tree_lambda_birth = bits(result$tree$lambda_birth),
              tree_lambda_death = bits(result$tree$lambda_death), tree_stability = bits(result$tree$stability))
  cat("N4M_HDBSCAN_ROUTE_ROW ", jsonlite::toJSON(row, auto_unbox = TRUE), "\n", sep = "")
}
stopifnot(inherits(try(n4m::hdbscan(matrix(c(1, NaN), ncol = 1L), 2, 1), silent = TRUE), "try-error"))
