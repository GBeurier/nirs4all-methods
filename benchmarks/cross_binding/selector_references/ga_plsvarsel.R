# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
source(file.path(dirname(script), "record_selector_calls.R"))
ns <- asNamespace("plsVarSel")
stopifnot(packageVersion("plsVarSel") == "0.10.0", packageVersion("genalg") == "0.2.1")
record_sample(function(population, values) {
    # Genalg samples binary alleles and the crossover point from a vector
    # containing zero. Its ranked parent indices and CV row indices start at one.
    record_draw(if (any(population == 0)) values else values - 1L)
})
record_runif()
recorded$population <- list()
recorded$fitness <- list()
invisible(trace("monitor", where = ns, print = FALSE, tracer = quote({
    recorded$population[[obj$iter]] <- obj$population
    recorded$fitness[[obj$iter]] <- obj$evaluations
})))
fit <- do.call(plsVarSel::ga_pls, c(list(y = y, X = x), options))
last <- length(recorded$population)
best <- which.min(recorded$fitness[[last]])
write_reference("plsVarSel", list(
    genalg_version = as.character(packageVersion("genalg")),
    returned_support = I(fit$ga.selection - 1L),
    best_fitness_support = I(which(recorded$population[[last]][best, ] == 1) - 1L),
    population = do.call(rbind, recorded$population), fitness = do.call(rbind, recorded$fitness)
))
