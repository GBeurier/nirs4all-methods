# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "record_selector_calls.R"))
ns <- asNamespace("plsVarSel")
stopifnot(packageVersion("plsVarSel") == "0.10.0")
record_sample(function(population, values) record_draw(values - 1L))
record_runif()
invisible(trace("mcuve_pls", where = ns, print = FALSE, exit = quote({
    recorded$reliability <- abs(RI)
    recorded$threshold <- MCUVE.threshold
})))
fit <- do.call(plsVarSel::mcuve_pls, c(list(y = y, X = x), options))
write_reference("plsVarSel", list(selected = I(fit$mcuve.selection - 1L),
    reliability = recorded$reliability, threshold = recorded$threshold))
