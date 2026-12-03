library(n4m)
results <- testthat::test_file("bindings/r/n4m/tests/testthat/test-estimator-roles.R",
                               stop_on_failure = FALSE, reporter = "silent")
data <- as.data.frame(results)
runtime <- list(language = R.version.string, package = "n4m",
                package_version = as.character(packageVersion("n4m")),
                native_version = n4m_version())
cat(jsonlite::toJSON(list(runtime = runtime, tests = data[setdiff(names(data), "result")]),
                     auto_unbox = TRUE, na = "null"))
quit(status = as.integer(any(data$failed > 0 | data$error)))
