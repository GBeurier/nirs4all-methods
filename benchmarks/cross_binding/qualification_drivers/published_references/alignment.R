# Published alignment references: R dtw::dtw.
#
#   dtw_path    dtw::dtw(row, reference, step.pattern = symmetric1) per held-out row; the corrected row is the Methods
#               warp application: every reference index receives the mean of the row values the path maps to it
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])), "common.R"))

reference <- as.vector(read_input("reference"))
evaluate <- read_input("evaluate")
if (operation == "dtw_path") {
  step <- get(params$step_pattern, envir = asNamespace("dtw"))
  aligned <- t(vapply(seq_len(nrow(evaluate)), function(i) {
    row <- evaluate[i, ]
    path <- dtw::dtw(row, reference, step.pattern = step)
    as.vector(tapply(row[path$index1], factor(path$index2, levels = seq_along(reference)), mean))
  }, numeric(length(reference))))
  write_output("corrected", aligned)
  finish("dtw")
} else {
  stop("unknown operation ", operation)
}
