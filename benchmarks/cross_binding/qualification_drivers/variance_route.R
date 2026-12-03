args <- commandArgs(trailingOnly = TRUE)
inputs <- readLines(args[[1L]])
bits <- function(values) {
  vapply(values, function(value) {
    paste(sprintf("%02x", as.integer(writeBin(value, raw(), size = 8L, endian = "big"))),
          collapse = "")
  }, character(1L))
}
cat("N4M_DEDICATED_RUNTIME r\n")
cursor <- 1L
while (cursor <= length(inputs)) {
  header <- strsplit(inputs[cursor], " ", fixed = TRUE)[[1L]]
  shape <- as.integer(header[2:3])
  rows <- seq_len(shape[1L])
  data <- do.call(rbind, strsplit(inputs[cursor + rows], " ", fixed = TRUE))
  columns <- seq_len(shape[2L]) * 2L + 2L
  x <- matrix(as.double(data[, columns]), shape[1L], shape[2L])
  mask <- if (header[4L] == "1") matrix(data[, columns - 1L] != "0", shape[1L], shape[2L])
  groups <- as.double(data[, 1L])
  clusters <- if (header[5L] == "1") as.double(data[, 2L])
  result <- n4m::variance_components(x, groups, clusters, mask, 0.95,
                                      as.integer(header[6L]), "9007199254740993")
  cat("VARIANCE", header[1L], result$band_status, result$valid_replicates,
      bits(t(result$estimates)), bits(t(result$bounds)))
  cat("\n")
  stopifnot(inherits(try(n4m::variance_components(x, groups, valid_mask = matrix(TRUE)),
                           silent = TRUE), "try-error"))
  cursor <- cursor + length(rows) + 1L
}
