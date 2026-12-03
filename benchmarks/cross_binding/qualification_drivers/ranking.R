library(n4m)

fixture <- commandArgs(trailingOnly = TRUE)
stopifnot(length(fixture) == 1L)
fields <- scan(fixture, character(), quiet = TRUE)
cursor <- 1L
take <- function(n) {
  stopifnot(cursor + n - 1L <= length(fields))
  result <- fields[seq.int(cursor, length.out = n)]
  cursor <<- cursor + n
  result
}
values_json <- function(values) {
  paste0("[", paste(ifelse(is.finite(values), sprintf("%.17g", values), "null"), collapse = ","), "]")
}
cat("N4M_DEDICATED_RUNTIME r\n")
while (cursor <= length(fields)) {
  id <- take(1L)
  setup <- as.integer(take(4L))
  rows <- setup[3L]
  cols <- setup[4L]
  scores <- matrix(as.double(take(rows * cols)), nrow = rows, byrow = TRUE)
  present <- matrix(as.integer(take(rows * cols)) == 1L, nrow = rows, byrow = TRUE)
  scores[!present] <- NaN
  result <- rank_scores(scores, present, setup[1L], setup[2L] == 1L)
  cat('N4M_RANKING_ROUTE_ROW {"id":"', id,
      '","candidates":', values_json(as.double(t(result$candidates))),
      ',"summary":', values_json(result$summary), '}\n', sep = "")
}
for (invalid in list(matrix(1L), matrix(c(1L, 2L), nrow = 1L))) {
  refusal <- try(rank_scores(matrix(c(1, 2), nrow = 1L), invalid), silent = TRUE)
  stopifnot(inherits(refusal, "try-error"))
}
