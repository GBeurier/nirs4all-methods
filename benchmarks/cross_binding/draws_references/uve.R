# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
x <- matrix(input$x, nrow = length(input$y), byrow = TRUE)
stopifnot(requireNamespace("plsVarSel", quietly = TRUE))
recorded <- new.env()
recorded$permutations <- list()
invisible(trace("sample", where = baseenv(), print = FALSE, exit = quote({
    if (is.numeric(x) && identical(length(x), 1L) &&
        identical(as.integer(x), length(input$y))) {
        recorded$permutations <- append(recorded$permutations, list(returnValue() - 1L))
    }
})))
invisible(trace("mcuve_pls", where = asNamespace("plsVarSel"), print = FALSE, exit = quote({
    recorded$noise <- as.numeric(W)
    recorded$stability <- abs(RI)
    recorded$threshold <- MCUVE.threshold
    recorded$raw <- which(abs(RI[seq_len(Nx)]) > MCUVE.threshold) - 1L
})))
set.seed(input$seed)
model <- plsVarSel::mcuve_pls(input$y, x, ncomp = input$n_components)
stopifnot(length(recorded$permutations) == 3L)
p <- ncol(x)
jsonlite::write_json(
    list(records = c(list(recorded$noise), recorded$permutations),
         version = as.character(packageVersion("plsVarSel")),
         result = list(raw_selected_indices = I(recorded$raw),
                       selected_indices = I(model$mcuve.selection - 1L),
                       real_stability_scores = recorded$stability[seq_len(p)],
                       noise_stability_scores = recorded$stability[p + seq_len(p)],
                       noise_threshold = recorded$threshold)),
    args[[2]], digits = NA, auto_unbox = TRUE
)
