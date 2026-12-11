# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
suppressPackageStartupMessages({ library(n4m); library(nirs4all) })
args <- commandArgs(trailingOnly = TRUE)
dyn.load(args[[2L]])
loaded <- unique(sub("^.*? (/)", "/", grep("/libn4m[.]so", readLines("/proc/self/maps"), value = TRUE), perl = TRUE))
stopifnot(length(loaded) == 1L, digest::digest(file = loaded[[1L]], algo = "sha256") == Sys.getenv("N4M_EXPECTED_LIBRARY_SHA256"))
apply_role <- function(operation, recipe, x, y, query) {
    if (operation == 1L) {
        return(as.double(n4m_run(n4m_linear_ridge_grid(), x)$alphas))
    }
    method <- jsonlite::fromJSON(recipe, simplifyDataFrame = FALSE)
    model <- n4m_estimator_fit(n4m_role_pipeline(method), x, y)
    as.double(t(as.matrix(predict(model, query))))
}
recipe <- paste(readLines(args[[1L]], warn = FALSE), collapse = "\n")
if (args[[3L]] == "sdk") {
    result <- nirs4all_run_nested_stack_pipeline(recipe, apply_role)
    result$entry_point <- "nirs4all_run_nested_stack_pipeline"
} else {
    result <- jsonlite::fromJSON(.Call("n4a_r_execute_nested_stack", recipe, apply_role, FALSE), simplifyVector = FALSE)
    result$entry_point <- "Rscript / n4m"
}
if (!is.null(result$error)) stop(result$error)
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA))
