# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later

args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
n <- length(input$y)
x <- matrix(input$x, nrow = n, byrow = TRUE)
ns <- asNamespace("plsVarSel")
observed <- new.env()
invisible(trace("mcuve_pls", where = ns, print = FALSE, exit = quote({
    observed$reliability <- RI
    observed$threshold <- MCUVE.threshold
})))

# Supply the recorded random inputs to the published function through a local
# enclosing environment. Its calibration, PLS, cutoff and fallback code run
# unchanged. Appending the held-out row turns each subset into a permutation.
draws <- new.env(parent = ns)
draws$runif <- function(n, min, max) {
    stopifnot(n == length(input$noise), min == 0, max == 1)
    input$noise
}
draws$sample <- local({
    i <- 0L
    function(size) {
        stopifnot(size == n)
        i <<- i + 1L
        permutation <- input$permutations[i, ]
        stopifnot(identical(sort(as.integer(permutation)), seq_len(n)))
        permutation
    }
})
mcuve <- plsVarSel::mcuve_pls
environment(mcuve) <- draws
result <- mcuve(input$y, x, ncomp = 1L, N = n, ratio = (n - 1L) / n)
jsonlite::write_json(
    list(version = as.character(packageVersion("plsVarSel")),
         reliability = observed$reliability,
         threshold = observed$threshold,
         selected_indices = I(result$mcuve.selection - 1L)),
    args[[2]], digits = NA, auto_unbox = TRUE
)
