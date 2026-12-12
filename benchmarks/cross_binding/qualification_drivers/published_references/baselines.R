# Published baseline-correction references run on the held-out rows (each row is corrected independently).
#
#   asls_baseline        baseline::baseline(method = "als"): Eilers & Boelens 2005; its lambda is log10 of the penalty
#   modpoly_baseline     baseline::baseline(method = "modpolyfit"): Lieber & Mahadevan-Jansen 2003
#   airpls_authors       the authors' airPLS.R (Liang, Zhang & Chen; github.com/zmzhang/airPLS_R), sourced unchanged
#
# The baseline package has no arPLS, IAsLS, improved ModPoly or SNIP: those methods have no entry here.
source(file.path(dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[[1L]])), "common.R"))

evaluate <- read_input("evaluate")
if (operation == "asls_baseline") {
  fit <- baseline::baseline(evaluate, method = "als", lambda = log10(params$lam), p = params$p, maxit = params$max_iter)
  write_output("corrected", baseline::getCorrected(fit))
  finish("baseline")
} else if (operation == "modpoly_baseline") {
  fit <- baseline::baseline(evaluate, method = "modpolyfit", degree = params$degree, tol = params$tol, rep = params$rep)
  write_output("corrected", baseline::getCorrected(fit))
  finish("baseline")
} else if (operation == "airpls_authors") {
  suppressPackageStartupMessages(library(Matrix))
  source(file.path(workdir, "src", "airPLS.R"))
  failures <- character(0)
  fitted <- t(vapply(seq_len(nrow(evaluate)), function(i) tryCatch(
    airPLS(evaluate[i, ], lambda = params$lambda, differences = params$differences, itermax = params$itermax),
    error = function(e) { failures <<- c(failures, sprintf("row %d: %s", i - 1L, conditionMessage(e))); rep(NA_real_, ncol(evaluate)) }),
    numeric(ncol(evaluate))))
  write_output("baseline", fitted)
  write_output("corrected", evaluate - fitted)
  finish("Matrix", list(failures = as.list(failures)))
} else {
  stop("unknown operation ", operation)
}
