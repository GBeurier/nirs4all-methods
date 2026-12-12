# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
x <- matrix(input$x, nrow = input$n, byrow = TRUE)
recorded <- new.env()
recorded$start <- integer()
invisible(trace("sample", where = baseenv(), print = FALSE, exit = quote({
    recorded$start <- c(recorded$start, returnValue())
})))
set.seed(input$seed)
test <- twinning::twin(x, r = input$ratio)
stopifnot(length(recorded$start) == 1L)
jsonlite::write_json(
    list(version = as.character(packageVersion("twinning")), records = list(list(recorded$start - 1L)),
         result = list(train = setdiff(seq_len(nrow(x)), test) - 1L, test = test - 1L)),
    args[[2]], auto_unbox = TRUE
)
