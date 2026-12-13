# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "record_selector_calls.R"))
ns <- asNamespace("plsVarSel")
stopifnot(packageVersion("plsVarSel") == "0.10.0")
record_sample(function(population, values) record_draw(values - 1L))
recorded$components <- integer()
invisible(trace("plsr", where = asNamespace("pls"), print = FALSE, exit = quote({
    if (identical(eval.parent(match.call()[["validation"]]), "LOO")) {
        recorded$components <- c(recorded$components,
                                 which.min(returnValue()$validation$PRESS[1, ]))
    }
})))
invisible(trace("spa_pls", where = ns, print = FALSE, exit = quote({
    recorded$p <- as.numeric(p)
    recorded$baseline <- error0
    recorded$membership <- 1L * !is.na(error1)
    error1[is.na(error1)] <- 0
    recorded$permuted <- error1
})))
fit <- suppressWarnings(do.call(plsVarSel::spa_pls, c(list(y = y, X = x), options)))
write_reference("plsVarSel", list(
    selected = I(fit$spa.selection - 1L), p_values = recorded$p,
    baseline = recorded$baseline, permuted = recorded$permuted,
    membership = recorded$membership, components = recorded$components
))
