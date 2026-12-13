# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

# Run in a fresh R process. Traces observe the package calls and return values
# without changing any draws, fit, score or selection made by the package.
args <- commandArgs(trailingOnly = TRUE)
request <- jsonlite::fromJSON(args[[1]])
x <- matrix(request$x, nrow = length(request$y), byrow = TRUE)
y <- request$y
options <- request$options
recorded <- new.env()
recorded$draws <- list()

record_draw <- function(value) {
    recorded$draws[[length(recorded$draws) + 1L]] <- as.numeric(value)
}

record_sample <- function(convert) {
    record_sample_value <<- convert
    invisible(trace("sample", where = baseenv(), print = FALSE,
                    exit = quote(record_sample_value(x, returnValue()))))
}

record_runif <- function() {
    invisible(trace("runif", where = asNamespace("stats"), print = FALSE,
                    exit = quote(record_draw(returnValue()))))
}

write_reference <- function(package, result) {
    result$version <- as.character(packageVersion(package))
    result$pls_version <- as.character(packageVersion("pls"))
    result$draws <- recorded$draws
    jsonlite::write_json(result, args[[2]], digits = NA, auto_unbox = TRUE)
}

set.seed(request$seed)
