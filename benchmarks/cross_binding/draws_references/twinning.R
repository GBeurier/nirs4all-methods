# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::fromJSON(args[[1]])
x <- matrix(input$x, nrow = input$n, byrow = TRUE)
set.seed(input$seed)
u1 <- sample.int(nrow(x), 1L)
test <- twinning::twin(x, r = input$ratio, u1 = u1)
jsonlite::write_json(
    list(version = as.character(packageVersion("twinning")), records = list(list(u1 - 1L)),
         result = list(train = setdiff(seq_len(nrow(x)), test) - 1L, test = test - 1L)),
    args[[2]], auto_unbox = TRUE
)
