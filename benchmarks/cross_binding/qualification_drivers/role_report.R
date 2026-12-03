library(n4m)
operands_file <- tempfile()
Sys.setenv(N4M_ROLE_OPERANDS_R = operands_file)
results <- testthat::test_file("bindings/r/n4m/tests/testthat/test-estimator-roles.R",
                               stop_on_failure = FALSE, reporter = "silent")
data <- as.data.frame(results)
runtime <- list(language = R.version.string, package = "n4m",
                package_version = as.character(packageVersion("n4m")),
                native_version = n4m_version())
# Keep the raw operand JSON intact to preserve binary64 round trips.
operands <- if (file.exists(operands_file)) readLines(operands_file) else character()
metadata <- jsonlite::toJSON(list(runtime = runtime, tests = data[setdiff(names(data), "result")]),
                            auto_unbox = TRUE, na = "null")
cat(substr(metadata, 1, nchar(metadata) - 1), ',"operands":[',
    paste(operands, collapse = ","), ']}', sep = "")
quit(status = as.integer(any(data$failed > 0 | data$error)))
