# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "record_selector_calls.R"))
ns <- asNamespace("enpls")
stopifnot(packageVersion("enpls") == "6.1.1")
recorded$components <- integer()
invisible(trace("enpls.fs.core", where = ns, print = FALSE, exit = quote({
    recorded$components <- c(recorded$components, cv.bestcomp)
})))
record_sample(function(population, values) record_draw(values - 1L))
fit <- do.call(enpls::enpls.fs, c(list(x = x, y = y, parallel = 1L), options))
write_reference("enpls", list(
    importance = unname(fit$variable.importance),
    order = order(-fit$variable.importance, method = "radix") - 1L,
    coefficients = fit$coefficient.matrix,
    components = recorded$components
))
