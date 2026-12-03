library(n4m)
results <- testthat::test_file("bindings/r/n4m/tests/testthat/test-estimator-roles.R",
                               stop_on_failure = FALSE, reporter = "silent")
data <- as.data.frame(results)
cat(jsonlite::toJSON(data[setdiff(names(data), "result")], na = "null"))
quit(status = as.integer(any(data$failed > 0 | data$error)))
